#include "kws_runtime.h"

#include "../../cpu/ort_model.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <stdexcept>

namespace kws {
namespace {

constexpr int kInputRate = 48000;
constexpr int kRate = 16000;
constexpr int kInputHop = 480;
constexpr int kHop = 160;
constexpr int kWindow = 480;
constexpr int kFft = 512;
constexpr int kMagnitudeBins = 224;
constexpr int kMelBins = 80;
constexpr int kMfccBins = 40;
constexpr int kClasses = 8;
constexpr int kStateCount = 6;
constexpr int kWarmupFrames = 100;
constexpr std::size_t kFrontendFloats =
    kWindow + kMagnitudeBins * kMelBins + kMelBins * kMfccBins + kMfccBins;
constexpr const char* kStateInputs[kStateCount] = {
    "state_in_0", "state_in_1", "state_in_2",
    "state_in_3", "state_in_4", "state_in_5"};
constexpr const char* kStateOutputs[kStateCount] = {
    "state_out_0", "state_out_1", "state_out_2",
    "state_out_3", "state_out_4", "state_out_5"};

class Engine {
 public:
  explicit Engine(const std::string& path) : model_(path) {
    if (model_.InputSize("features") != kMfccBins || model_.OutputSize("logits") != kClasses)
      throw std::runtime_error("KWS model feature/logit ABI mismatch");
    for (int i = 0; i < kStateCount; ++i) {
      if (model_.InputSize(kStateInputs[i]) != model_.OutputSize(kStateOutputs[i]))
        throw std::runtime_error("KWS external state ABI mismatch");
    }
    std::cerr << "[kws] loaded CPU model " << path << "\n";
  }

  void ResetStates() { model_.ResetInputs(); }

  std::array<float, kClasses> Run(const float* feature) {
    model_.SetInput("features", feature, kMfccBins);
    model_.Run();
    for (int i = 0; i < kStateCount; ++i) {
      const auto& state = model_.Output(kStateOutputs[i]);
      model_.SetInput(kStateInputs[i], state.data(), state.size());
    }
    std::array<float, kClasses> logits{};
    std::copy_n(model_.Output("logits").data(), kClasses, logits.begin());
    return logits;
  }

 private:
  cpu_inference::FloatModel model_;
};

std::vector<float> ReadFrontend(const std::string& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error("cannot read KWS frontend: " + path);
  std::vector<float> values(kFrontendFloats);
  input.read(reinterpret_cast<char*>(values.data()),
             static_cast<std::streamsize>(values.size() * sizeof(float)));
  if (!input || input.peek() != std::ifstream::traits_type::eof())
    throw std::runtime_error("KWS frontend coefficient size mismatch");
  return values;
}

std::vector<std::string> ReadLabels(const std::string& path) {
  std::ifstream input(path);
  if (!input) throw std::runtime_error("cannot read KWS labels: " + path);
  std::vector<std::string> labels;
  std::string line;
  while (std::getline(input, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (!line.empty()) labels.push_back(line);
  }
  if (labels.size() != kClasses)
    throw std::runtime_error("KWS labels must contain 8 classes");
  if (labels[0] != "_silence_" || labels[1] != "_unknown_")
    throw std::runtime_error("KWS labels 0/1 must be silence/unknown");
  return labels;
}

void Fft(std::array<std::complex<float>, kFft>* values) {
  auto& a = *values;
  for (int i = 1, j = 0; i < kFft; ++i) {
    int bit = kFft >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) std::swap(a[i], a[j]);
  }
  constexpr float kPi = 3.14159265358979323846f;
  for (int length = 2; length <= kFft; length <<= 1) {
    const float angle = -2.0f * kPi / length;
    const std::complex<float> root(std::cos(angle), std::sin(angle));
    for (int i = 0; i < kFft; i += length) {
      std::complex<float> factor(1.0f, 0.0f);
      for (int j = 0; j < length / 2; ++j) {
        const auto even = a[i + j];
        const auto odd = a[i + j + length / 2] * factor;
        a[i + j] = even + odd;
        a[i + j + length / 2] = even - odd;
        factor *= root;
      }
    }
  }
}

}  // namespace

struct Runtime::Impl {
  explicit Impl(const apm_example::AppConfig::Kws& c)
      : config(c), engine(c.model_path), coefficients(ReadFrontend(c.frontend_path)),
        labels(ReadLabels(c.labels_path)), started(std::chrono::steady_clock::now()) {
    window = coefficients.data();
    mel = window + kWindow;
    dct = mel + kMagnitudeBins * kMelBins;
    normalization = dct + kMelBins * kMfccBins;
    BuildDecimator();
    Reset();
  }

  void BuildDecimator() {
    constexpr int taps = 63;
    constexpr double pi = 3.14159265358979323846;
    const double fc = 7200.0 / kInputRate;
    resample_coefficients.resize(taps);
    for (int i = 0; i < taps; ++i) {
      const double x = i - (taps - 1) / 2.0;
      const double sinc = x == 0 ? 2 * fc
          : std::sin(2 * pi * fc * x) / (pi * x);
      const double w = 0.42 - 0.5 * std::cos(2 * pi * i / (taps - 1)) +
                       0.08 * std::cos(4 * pi * i / (taps - 1));
      resample_coefficients[i] = sinc * w;
    }
    double gain = 0.0;
    for (double x : resample_coefficients) gain += x;
    for (double& x : resample_coefficients) x /= gain;
    resample_history.assign(taps - 1, 0.0f);
  }

  std::vector<std::int16_t> Resample(const std::vector<std::int16_t>& input) {
    std::vector<float> values = resample_history;
    values.reserve(values.size() + input.size());
    for (auto x : input) values.push_back(static_cast<float>(x));
    std::vector<std::int16_t> output;
    const std::size_t limit = values.size() - resample_history.size();
    for (std::size_t i = resample_phase; i < limit; i += 3) {
      double sum = 0.0;
      for (std::size_t j = 0; j < resample_coefficients.size(); ++j)
        sum += values[i + j] * resample_coefficients[j];
      output.push_back(static_cast<std::int16_t>(
          std::max(-32768.0, std::min(32767.0, std::round(sum)))));
    }
    resample_history.assign(values.end() - resample_history.size(), values.end());
    const std::size_t consumed = resample_phase < limit
        ? resample_phase + ((limit - resample_phase + 2) / 3) * 3
        : resample_phase;
    resample_phase = consumed >= limit ? consumed - limit : 0;
    return output;
  }

  std::array<float, kMfccBins> Feature(const std::array<float, kWindow>& audio) {
    std::array<std::complex<float>, kFft> spectrum{};
    for (int i = 0; i < kWindow; ++i)
      spectrum[i] = std::complex<float>(audio[i] * window[i], 0.0f);
    Fft(&spectrum);
    std::array<float, kMagnitudeBins> magnitude{};
    for (int i = 0; i < kMagnitudeBins; ++i)
      magnitude[i] = std::abs(spectrum[i]);
    std::array<float, kMelBins> log_mel{};
    for (int m = 0; m < kMelBins; ++m) {
      float value = 0.0f;
      for (int k = 0; k < kMagnitudeBins; ++k)
        value += magnitude[k] * mel[k * kMelBins + m];
      log_mel[m] = std::log(std::max(value, 1e-12f));
    }
    std::array<float, kMfccBins> feature{};
    for (int c = 0; c < kMfccBins; ++c) {
      float value = 0.0f;
      for (int m = 0; m < kMelBins; ++m)
        value += log_mel[m] * dct[m * kMfccBins + c];
      feature[c] = value * normalization[c];
    }
    return feature;
  }

  std::vector<Detection> Process(const std::vector<std::int16_t>& samples) {
    std::vector<Detection> detections;
    auto down = Resample(samples);
    pending.insert(pending.end(), down.begin(), down.end());
    while (pending.size() >= kHop) {
      std::array<float, kWindow> audio{};
      std::copy(history.begin(), history.end(), audio.begin());
      for (int i = 0; i < kHop; ++i)
        audio[history.size() + i] = pending[i] / 32768.0f;
      pending.erase(pending.begin(), pending.begin() + kHop);
      std::copy(audio.begin() + kHop, audio.end(), history.begin());
      const auto feature = Feature(audio);
      const auto begin = std::chrono::steady_clock::now();
      const auto logits = engine.Run(feature.data());
      const auto elapsed = std::chrono::steady_clock::now() - begin;
      total_ns += std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
      ++calls;
      ++frame;

      const int top = static_cast<int>(
          std::max_element(logits.begin(), logits.end()) - logits.begin());
      const float maximum = logits[top];
      float sum = 0.0f;
      for (float value : logits) sum += std::exp(value - maximum);
      const float probability = 1.0f / sum;
      if (processed < kWarmupFrames) ++processed;
      if (top >= 2 &&
          (probability < config.threshold ||
           frame < cooldown_until || top == last_reported)) {
        candidate = -1;
        stable = 0;
        continue;
      }
      if (candidate == top) {
        stable = std::min(stable + 1, config.stable_frames);
      } else {
        candidate = top;
        stable = 1;
      }
      if (processed >= kWarmupFrames && stable >= config.stable_frames &&
          candidate != last_reported) {
        last_reported = candidate;
        if (candidate >= 2) {
          Detection event{labels[candidate], probability, frame};
          detections.push_back(std::move(event));
          cooldown_until = frame +
              std::max<std::uint64_t>(1, (config.cooldown_ms + 9) / 10);
          candidate = -1;
          stable = 0;
        }
      }
    }
    return detections;
  }

  void Reset() {
    engine.ResetStates();
    pending.clear();
    history.fill(0.0f);
    resample_history.assign(resample_coefficients.size() - 1, 0.0f);
    resample_phase = 0;
    processed = stable = 0;
    candidate = -1;
  }

  apm_example::AppConfig::Kws config;
  Engine engine;
  std::vector<float> coefficients;
  std::vector<std::string> labels;
  const float* window = nullptr;
  const float* mel = nullptr;
  const float* dct = nullptr;
  const float* normalization = nullptr;
  std::vector<double> resample_coefficients;
  std::vector<float> resample_history;
  std::size_t resample_phase = 0;
  std::deque<std::int16_t> pending;
  std::array<float, kWindow - kHop> history{};
  std::uint64_t frame = 0;
  std::uint64_t cooldown_until = 0;
  std::uint64_t calls = 0;
  std::uint64_t total_ns = 0;
  int processed = 0;
  int candidate = -1;
  int last_reported = -1;
  int stable = 0;
  std::chrono::steady_clock::time_point started;
};

Runtime::Runtime(const apm_example::AppConfig::Kws& config) {
  if (config.enabled) impl_ = std::make_unique<Impl>(config);
}

Runtime::~Runtime() = default;
bool Runtime::enabled() const { return impl_ != nullptr; }

std::vector<Detection> Runtime::Process48k(
    const std::vector<std::int16_t>& samples) {
  return impl_ ? impl_->Process(samples) : std::vector<Detection>{};
}

void Runtime::Reset() {
  if (impl_) impl_->Reset();
}

void Runtime::Report() const {
  if (!impl_) return;
  const double total_ms = impl_->total_ns / 1e6;
  const double elapsed_ms = std::max(
      1.0, std::chrono::duration<double, std::milli>(
               std::chrono::steady_clock::now() - impl_->started).count());
  std::cerr << "[cpu] kws calls=" << impl_->calls
            << " avg=" << (impl_->calls ? total_ms / impl_->calls : 0.0)
            << "ms busy=" << total_ms << "ms util="
            << total_ms * 100.0 / elapsed_ms << "%\n";
}

}  // namespace kws
