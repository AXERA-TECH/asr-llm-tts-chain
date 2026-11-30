#include "configui/apm-config.h"
#include "fastenhance_c_api.h"
#include "ten_vad.h"
#include "ax_asr_api.h"
#include "campplus.h"
#include "hojo/text_chunks.h"
#include "playback_latency.h"
#include "../driver/tts/m5/stream_protocol.h"
#include "m5/text_normalization.h"
#ifdef KWS_AVAILABLE
#include "kws_runtime.h"
#endif
#include <future>

#include <array>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <ctime>
#include <cstring>
#include <deque>
#include <dlfcn.h>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iomanip>
#include <limits>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <mutex>
#include <optional>
#include <queue>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>
#include <sys/types.h>
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/wait.h>
#include <vector>


namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using WallClock = std::chrono::system_clock;
using ReplyTiming = std::shared_ptr<playback_latency::Timing>;
using TtsPlayback = std::function<void(std::vector<int16_t>, const ReplyTiming&)>;

// SenseVoice and optional CAMPPlus share this process. Keep their AX Engine
// mode compatible with the independent Qwen and M5 worker processes.
void* ResolveAxEngineSymbol(const char* name) {
  static void* engine = dlopen("libax_engine.so", RTLD_NOW | RTLD_LOCAL);
  return engine != nullptr ? dlsym(engine, name) : nullptr;
}

extern "C" int32_t AX_ENGINE_Init(void* attributes) {
  using InitFn = int32_t (*)(void*);
  static auto real_init = reinterpret_cast<InitFn>(
      ResolveAxEngineSymbol("AX_ENGINE_Init"));
  if (real_init == nullptr) return -1;
  constexpr int32_t kBigLittleMode = 2;
  if (attributes == nullptr) return real_init(attributes);
  *static_cast<int32_t*>(attributes) = kBigLittleMode;
  const int32_t status = real_init(attributes);
  if (status == 0)
    std::cerr << "[npu] AX Engine mode=BIG_LITTLE (2+1)\n";
  else
    std::cerr << "error: AX Engine BIG_LITTLE init failed: 0x" << std::hex
              << static_cast<uint32_t>(status) << std::dec
              << " (reboot may be required after using another VNPU mode)\n";
  return status;
}

extern "C" int32_t AX_ENGINE_CreateHandle(void** handle, const void* model,
                                            uint32_t size) {
  using CreateFn = int32_t (*)(void**, const void*, uint32_t);
  using SetAffinityFn = int32_t (*)(void*, uint32_t);
  using GetAffinityFn = int32_t (*)(void*, uint32_t*);
  using GetModelTypeFn = int32_t (*)(void*, int32_t*);
  using DestroyFn = int32_t (*)(void*);
  static auto real_create = reinterpret_cast<CreateFn>(
      ResolveAxEngineSymbol("AX_ENGINE_CreateHandle"));
  static auto set_affinity = reinterpret_cast<SetAffinityFn>(
      ResolveAxEngineSymbol("AX_ENGINE_SetAffinity"));
  static auto get_affinity = reinterpret_cast<GetAffinityFn>(
      ResolveAxEngineSymbol("AX_ENGINE_GetAffinity"));
  static auto get_model_type = reinterpret_cast<GetModelTypeFn>(
      ResolveAxEngineSymbol("AX_ENGINE_GetHandleModelType"));
  static auto destroy = reinterpret_cast<DestroyFn>(
      ResolveAxEngineSymbol("AX_ENGINE_DestroyHandle"));
  if (real_create == nullptr || set_affinity == nullptr ||
      get_affinity == nullptr || get_model_type == nullptr || destroy == nullptr)
    return -1;
  const int32_t status = real_create(handle, model, size);
  if (status != 0) return status;

  int32_t model_type = -1;
  // The SenseVoice DSO uses this legacy entry point to load its model.
  if (get_model_type(*handle, &model_type) != 0 || model_type != 1) {
    std::cerr << "[asr] SenseVoice requires an NPU2/BIG model, model_type="
              << model_type << "\n";
    destroy(*handle);
    *handle = nullptr;
    return -1;
  }
  constexpr uint32_t affinity = 0x1U;
  const int32_t affinity_status = set_affinity(*handle, affinity);
  uint32_t actual = 0;
  const int32_t query_status = get_affinity(*handle, &actual);
  if (affinity_status != 0 || query_status != 0 ||
      actual != affinity) {
    std::cerr << "error: cannot bind audio model to affinity=0x"
              << std::hex << affinity << ", set_status=0x"
              << affinity_status << ", query_status=0x" << query_status
              << ", actual=0x" << actual << std::dec;
    std::cerr << "\n";
    destroy(*handle);
    *handle = nullptr;
    return affinity_status != 0 ? affinity_status : -1;
  }
  std::cerr << "[npu] SenseVoice affinity=0x1 (NPU2/BIG)\n";
  return 0;
}

namespace {

constexpr int kRateIn = 48000;
constexpr int kRateOut = 16000;
constexpr size_t kEnhanceHop = 512;

std::string ShellQuote(const std::string& s);
std::string TimeStamp(WallClock::time_point t);

std::string ResolveLibrary(const std::string& path) {
  if (path.empty() || path.find('/') != std::string::npos) return path;
  return "./" + path;
}

std::string AbsolutePath(const std::string& path) {
  if (path.empty()) return path;
  std::error_code ec;
  const fs::path absolute = fs::absolute(fs::path(path), ec);
  return ec ? path : absolute.lexically_normal().string();
}

std::string FindExecutable(const std::string& name) {
  if (name.empty()) return {};
  if (name.find('/') != std::string::npos) {
    return access(name.c_str(), X_OK) == 0 ? name : std::string{};
  }
  const char* path_env = std::getenv("PATH");
  if (!path_env) return {};
  std::stringstream paths(path_env);
  std::string directory;
  while (std::getline(paths, directory, ':')) {
    if (directory.empty()) directory = ".";
    const fs::path candidate = fs::path(directory) / name;
    if (access(candidate.c_str(), X_OK) == 0) return candidate.string();
  }
  return {};
}

bool FfmpegHasMp3Lame(const std::string& ffmpeg) {
  const std::string command = ShellQuote(ffmpeg) +
      " -hide_banner -encoders 2>/dev/null | grep -q libmp3lame";
  return std::system(command.c_str()) == 0;
}

std::atomic<bool> g_stop{false};

void HandleSignal(int) { g_stop.store(true); }

template <typename T>
class BlockingQueue {
 public:
  explicit BlockingQueue(size_t capacity = 0) : capacity_(capacity) {}
  bool Push(T value) {
    std::unique_lock<std::mutex> lock(mutex_);
    not_full_.wait(lock, [&] { return closed_ || capacity_ == 0 || q_.size() < capacity_; });
    if (closed_) return false;
    q_.push_back(std::move(value));
    not_empty_.notify_one();
    return true;
  }
  bool TryPush(T value) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (closed_ || (capacity_ != 0 && q_.size() >= capacity_)) return false;
    q_.push_back(std::move(value));
    not_empty_.notify_one();
    return true;
  }
  bool Pop(T* value) {
    std::unique_lock<std::mutex> lock(mutex_);
    not_empty_.wait(lock, [&] { return closed_ || !q_.empty(); });
    if (q_.empty()) return false;
    *value = std::move(q_.front());
    q_.pop_front();
    not_full_.notify_one();
    return true;
  }
  bool TryPop(T* value, bool* drained) {
    std::lock_guard<std::mutex> lock(mutex_);
    *drained = closed_ && q_.empty();
    if (q_.empty()) return false;
    *value = std::move(q_.front());
    q_.pop_front();
    not_full_.notify_one();
    return true;
  }
  bool TryDropOldest() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (q_.empty()) return false;
    q_.pop_front();
    not_full_.notify_one();
    return true;
  }
  void Clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    q_.clear();
    not_full_.notify_all();
  }
  void Close() {
    std::lock_guard<std::mutex> lock(mutex_);
    closed_ = true;
    not_empty_.notify_all();
    not_full_.notify_all();
  }
  size_t Size() const { std::lock_guard<std::mutex> lock(mutex_); return q_.size(); }
 private:
  size_t capacity_;
  mutable std::mutex mutex_;
  std::condition_variable not_empty_, not_full_;
  std::deque<T> q_;
  bool closed_ = false;
};

// ASR and Qwen lease BIG for inference. The selected TTS shares LITTLE with CAMPPlus.
class NpuPartitionLock {
 public:
  class Lease {
   public:
    explicit Lease(NpuPartitionLock* owner) : owner_(owner) { if (owner_) owner_->Lock(); }
    Lease(const Lease&) = delete;
    Lease& operator=(const Lease&) = delete;
    ~Lease() { if (owner_) owner_->Unlock(); }
   private:
    NpuPartitionLock* owner_;
  };
  explicit NpuPartitionLock(const std::string& lock_file) {
    lock_fd_ = open(lock_file.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
    if (lock_fd_ < 0) throw std::runtime_error("cannot open NPU lock: " + lock_file);
  }
  ~NpuPartitionLock() { close(lock_fd_); }
  Lease Acquire() { return Lease(this); }
  void Lock() {
    std::unique_lock<std::mutex> guard(mutex_);
    while (flock(lock_fd_, LOCK_EX) != 0) {
      if (errno != EINTR) throw std::runtime_error("cannot acquire NPU lock");
    }
    guard.release();
  }
  void Unlock() {
    flock(lock_fd_, LOCK_UN);
    mutex_.unlock();
  }
 private:
  int lock_fd_ = -1;
  std::mutex mutex_;
};

class Timing {
 public:
  explicit Timing(std::string name) : name_(std::move(name)), start_(Clock::now()) {}
  void Add(uint64_t ns) { std::lock_guard<std::mutex> lock(mutex_); ++calls_; total_ns_ += ns; max_ns_ = std::max(max_ns_, ns); last_ns_ = ns; }
  void Report() const {
    std::lock_guard<std::mutex> lock(mutex_);
    const double total = static_cast<double>(total_ns_) / 1e6;
    const double elapsed = std::max(1.0, static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - start_).count()) / 1e6);
    std::cerr << "[cpu] " << name_ << " calls=" << calls_
              << " last=" << last_ns_ / 1e6 << "ms avg=" << (calls_ ? total / calls_ : 0)
              << "ms max=" << max_ns_ / 1e6 << "ms busy=" << total << "ms util=" << total * 100 / elapsed << "%\n";
  }
 private:
  std::string name_;
  mutable std::mutex mutex_;
  Clock::time_point start_;
  uint64_t calls_ = 0, total_ns_ = 0, max_ns_ = 0, last_ns_ = 0;
};

class FastEnhance {
 public:
  explicit FastEnhance(const apm_example::AppConfig& config)
      : enabled(config.fastenhance.enabled), timing_("fastenhance") {
    if (!enabled) return;
    const std::string library = ResolveLibrary(config.fastenhance.library);
    library_ = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!library_) throw std::runtime_error("cannot load FastEnhance: " + std::string(dlerror()));
    create_ = reinterpret_cast<Create>(dlsym(library_, "fastenhance_create"));
    create_error_ = reinterpret_cast<CreateError>(
        dlsym(library_, "fastenhance_create_last_error"));
    process_ = reinterpret_cast<ProcessFn>(dlsym(library_, "fastenhance_process"));
    destroy_ = reinterpret_cast<Destroy>(dlsym(library_, "fastenhance_destroy"));
    if (!create_ || !process_ || !destroy_) throw std::runtime_error("invalid FastEnhance ABI");
    handle_ = create_(config.fastenhance.model_path.c_str(), config.fastenhance.npu_core);
    if (!handle_) {
      const char* detail = create_error_ ? create_error_() : nullptr;
      throw std::runtime_error(std::string("fastenhance_create failed") +
                               (detail && *detail ? ": " + std::string(detail)
                                                  : std::string{}));
    }
  }
  ~FastEnhance() { Close(); }
  std::array<int16_t, kEnhanceHop> Process(const std::array<int16_t, kEnhanceHop>& in) {
    std::array<int16_t, kEnhanceHop> out = in;
    if (!enabled) return out;
    std::array<float, kEnhanceHop> source{}, target{};
    for (size_t i = 0; i < kEnhanceHop; ++i) source[i] = in[i] / 32768.0f;
    const auto begin = Clock::now();
    const int status = process_(handle_, source.data(), target.data());
    timing_.Add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
    if (status != 0) throw std::runtime_error("fastenhance_process failed: " + std::to_string(status));
    for (size_t i = 0; i < kEnhanceHop; ++i) {
      const float x = std::isfinite(target[i]) ? target[i] : 0.0f;
      out[i] = static_cast<int16_t>(std::max(-32768.0f, std::min(32767.0f, std::round(x * 32768.0f))));
    }
    return out;
  }
  void Close() { if (handle_ && destroy_) destroy_(handle_); handle_ = nullptr; if (library_) dlclose(library_); library_ = nullptr; }
  void Report() const { timing_.Report(); }
 private:
  using Create = void* (*)(const char*, int);
  using CreateError = const char* (*)();
  using ProcessFn = int (*)(void*, const float*, float*);
  using Destroy = void (*)(void*);
  bool enabled;
  Timing timing_;
  void* library_ = nullptr;
  void* handle_ = nullptr;
  Create create_ = nullptr;
  CreateError create_error_ = nullptr;
  ProcessFn process_ = nullptr;
  Destroy destroy_ = nullptr;
};

class TenVad {
 public:
  explicit TenVad(const apm_example::AppConfig& config)
      : enabled_(config.vad.enabled), hop_(std::max(1, static_cast<int>(std::lround(kRateOut * config.vad.hop_ms / 1000.0)))), threshold_(config.vad.threshold), timing_("ten-vad") {
    if (!enabled_) return;
    const std::string library = ResolveLibrary(config.vad.library);
    library_ = dlopen(library.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!library_) throw std::runtime_error("cannot load TEN-VAD: " + std::string(dlerror()));
    create_ = reinterpret_cast<Create>(dlsym(library_, "ten_vad_create_from_model"));
    process_ = reinterpret_cast<ProcessFn>(dlsym(library_, "ten_vad_process"));
    destroy_ = reinterpret_cast<Destroy>(dlsym(library_, "ten_vad_destroy"));
    if (!create_ || !process_ || !destroy_) throw std::runtime_error("invalid TEN-VAD ABI");
    if (create_(&handle_, hop_, threshold_, config.vad.model_path.c_str()) != 0)
      throw std::runtime_error("TEN-VAD CPU could not open model: " + config.vad.model_path);
  }
  ~TenVad() { Close(); }
  bool Process(const std::vector<int16_t>& samples) {
    if (!enabled_) return true;
    float probability = 0.0f; int flag = 0;
    const auto begin = Clock::now();
    const int status = process_(handle_, samples.data(), samples.size(), &probability, &flag);
    timing_.Add(std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - begin).count());
    if (status != 0) throw std::runtime_error("ten_vad_process failed: " + std::to_string(status));
    return flag != 0;
  }
  int Hop() const { return hop_; }
  void Close() { if (handle_ && destroy_) destroy_(&handle_); handle_ = nullptr; if (library_) dlclose(library_); library_ = nullptr; }
  void Report() const { timing_.Report(); }
 private:
  using Create = int (*)(ten_vad_handle_t*, size_t, float, const char*);
  using ProcessFn = int (*)(ten_vad_handle_t, const int16_t*, size_t, float*, int*);
  using Destroy = int (*)(ten_vad_handle_t*);
  bool enabled_;
  int hop_;
  float threshold_;
  Timing timing_;
  void* library_ = nullptr;
  ten_vad_handle_t handle_ = nullptr;
  Create create_ = nullptr;
  ProcessFn process_ = nullptr;
  Destroy destroy_ = nullptr;
};

class Decimator {
 public:
  Decimator() {
    constexpr int taps = 63;
    coeff_.resize(taps);
    const double fc = 7200.0 / kRateIn, mid = (taps - 1) / 2.0;
    for (int i = 0; i < taps; ++i) {
      const double x = i - mid;
      constexpr double pi = 3.14159265358979323846;
      const double sinc = x == 0 ? 2 * fc : std::sin(2 * pi * fc * x) / (pi * x);
      const double w = 0.42 - 0.5 * std::cos(2 * pi * i / (taps - 1)) + 0.08 * std::cos(4 * pi * i / (taps - 1));
      coeff_[i] = sinc * w;
    }
    double gain = 0; for (double x : coeff_) gain += x; for (double& x : coeff_) x /= gain;
    history_.assign(taps - 1, 0.0f);
  }
  std::vector<int16_t> Process(const std::vector<int16_t>& input) {
    std::vector<float> values = history_; for (int16_t x : input) values.push_back(x);
    std::vector<int16_t> out;
    const size_t limit = values.size() - history_.size();
    for (size_t i = phase_; i < limit; i += 3) {
      double sum = 0; for (size_t j = 0; j < coeff_.size(); ++j) sum += values[i + j] * coeff_[j];
      out.push_back(static_cast<int16_t>(std::max(-32768.0, std::min(32767.0, std::round(sum)))));
    }
    history_.assign(values.end() - history_.size(), values.end());
    const size_t consumed = phase_ < limit ? phase_ + ((limit - phase_ + 2) / 3) * 3 : phase_;
    phase_ = consumed >= limit ? consumed - limit : 0;
    return out;
  }
 private:
  std::vector<double> coeff_;
  std::vector<float> history_;
  size_t phase_ = 0;
};

struct Segment {
  struct Part { std::size_t begin = 0, end = 0; std::string speaker_id; };
  size_t start = 0, end = 0;
  std::vector<int16_t> samples;
  std::vector<std::size_t> join_points;
  std::vector<Part> parts;
  WallClock::time_point wall_start, wall_end;
  playback_latency::Timing timing;
};

class Accumulator {
 public:
  Accumulator(const apm_example::AppConfig& c, NpuPartitionLock* arbiter,
              std::function<void(Segment)> submit)
      : min_burst_(c.vad.min_speech_ms * kRateOut / 1000),
        min_segment_(std::max(1, static_cast<int>(std::lround(c.vad.min_segment_seconds * kRateOut)))),
        max_(std::max(1, static_cast<int>(std::lround(c.vad.max_segment_seconds * kRateOut)))),
        trailing_(std::max(1, static_cast<int>(std::lround(c.vad.trailing_silence_seconds * kRateOut)))),
        submit_(std::move(submit)),
        campplus_(c.campplus,
                  arbiter ? [arbiter] { arbiter->Lock(); } : std::function<void()>{},
                  arbiter ? [arbiter] { arbiter->Unlock(); } : std::function<void()>{}),
        start_wall_(WallClock::now()) {
    std::cerr << "[vad] accumulator min=" << min_segment_ / static_cast<double>(kRateOut)
              << "s max=" << max_ / static_cast<double>(kRateOut)
              << "s trailing=" << trailing_ / static_cast<double>(kRateOut) << "s\n";
  }
  void Push(const std::vector<int16_t>& hop, bool voiced) {
    if (voiced) {
      if (!in_voice_) {
        burst_start_ = cursor_;
        if (!burst_.empty()) {
          if (campplus_sent_in_burst_ > 0)
            MarkCampplusJoin(campplus_sample_count_);
          else
            pending_burst_joins_.push_back(burst_.size());
        }
      }
      burst_.insert(burst_.end(), hop.begin(), hop.end());
      if (burst_.size() >= static_cast<std::size_t>(min_burst_)) {
        if (campplus_sent_in_burst_ == 0) {
          for (std::size_t point : pending_burst_joins_)
            MarkCampplusJoin(campplus_sample_count_ + point);
          pending_burst_joins_.clear();
        }
        std::vector<int16_t> unsent(
            burst_.begin() + campplus_sent_in_burst_, burst_.end());
        campplus_.Push(unsent);
        campplus_sample_count_ += unsent.size();
        campplus_sent_in_burst_ = burst_.size();
      }
      last_voice_ = cursor_ + hop.size();
      have_voice_ = true;
      in_voice_ = true;
      const size_t total = buffer_.size() + burst_.size();
      if (total >= static_cast<size_t>(max_)) {
        if (buffer_.empty()) start_ = burst_start_;
        buffer_.insert(buffer_.end(), burst_.begin(), burst_.end());
        burst_.clear();
        Emit();
      }
    } else {
      in_voice_ = false;
      const size_t total = buffer_.size() + burst_.size();
      // Do not start the silence timer until the accumulated speech has
      // reached the configured minimum.  Once it has, a trailing-silence hop
      // closes and submits the utterance immediately.
      if (!burst_.empty() && total >= static_cast<size_t>(min_segment_) &&
          cursor_ + hop.size() - last_voice_ >= static_cast<size_t>(trailing_)) {
        if (burst_.size() >= static_cast<size_t>(min_burst_)) {
          if (buffer_.empty()) start_ = burst_start_;
          buffer_.insert(buffer_.end(), burst_.begin(), burst_.end());
        } else {
          std::cerr << "[vad] discarded short burst=" << burst_.size() / static_cast<double>(kRateOut) << "s\n";
        }
        burst_.clear();
        // A trailing-silence boundary completes the current utterance.  The
        // previous implementation only emitted here after max_ samples had
        // accumulated, so normal utterances shorter than max_segment_seconds
        // stayed queued indefinitely and never reached the MP3 worker.
        if (!buffer_.empty()) Emit();
      }
    }
    cursor_ += hop.size();
  }
  void Flush() { if (burst_.size() >= static_cast<size_t>(min_burst_)) { if (campplus_sent_in_burst_ < burst_.size()) { for (std::size_t point : pending_burst_joins_) MarkCampplusJoin(campplus_sample_count_ + point); pending_burst_joins_.clear(); std::vector<int16_t> unsent(burst_.begin() + campplus_sent_in_burst_, burst_.end()); campplus_.Push(unsent); campplus_sample_count_ += unsent.size(); campplus_sent_in_burst_ = burst_.size(); } if (buffer_.empty()) start_ = burst_start_; buffer_.insert(buffer_.end(), burst_.begin(), burst_.end()); } if (!buffer_.empty()) Emit(); burst_.clear(); }
 private:
  void MarkCampplusJoin(std::size_t point) {
    if (point == 0) return;
    if (join_points_.empty() || join_points_.back() != point)
      join_points_.push_back(point);
    campplus_.MarkJoinPoint(point);
  }
  void Emit() {
    if (buffer_.empty()) return;
    Segment s;
    s.start = start_;
    s.end = have_voice_ ? last_voice_ : cursor_;
    s.samples = std::move(buffer_);
    s.join_points = join_points_;
    s.wall_start = start_wall_ + std::chrono::milliseconds(static_cast<int64_t>(s.start) * 1000 / kRateOut);
    s.wall_end = start_wall_ + std::chrono::milliseconds(static_cast<int64_t>(s.end) * 1000 / kRateOut);
    const std::string segment_name = TimeStamp(s.wall_start) + "_" +
                                     TimeStamp(s.wall_end) + ".wav";
    for (const auto& p : campplus_.Finalize(
             s.samples.size(), segment_name, s.join_points))
      s.parts.push_back({p.begin, p.end, p.speaker_id});
    std::cerr << "[vad] segment submitted duration="
              << s.samples.size() / static_cast<double>(kRateOut) << "s\n";
    submit_(std::move(s));
    buffer_.clear();
    join_points_.clear();
    pending_burst_joins_.clear();
    campplus_sample_count_ = 0;
    campplus_sent_in_burst_ = 0;
    // A max-length split also ends the current burst logically.  This makes
    // the next voiced hop establish a fresh start offset and end timestamp.
    in_voice_ = false;
    have_voice_ = false;
  }
  int min_burst_, min_segment_, max_, trailing_; std::function<void(Segment)> submit_; campplus::Session campplus_; WallClock::time_point start_wall_; std::vector<int16_t> buffer_, burst_; std::vector<std::size_t> join_points_, pending_burst_joins_; size_t start_ = 0, burst_start_ = 0, cursor_ = 0, last_voice_ = 0, campplus_sample_count_ = 0, campplus_sent_in_burst_ = 0; bool in_voice_ = false, have_voice_ = false;
};

bool WriteWav(const fs::path& path, const std::vector<int16_t>& samples, int rate) {
  std::ofstream out(path, std::ios::binary); if (!out) return false;
  const uint32_t bytes = samples.size() * sizeof(int16_t), riff = 36 + bytes;
  out.write("RIFF", 4); out.write(reinterpret_cast<const char*>(&riff), 4); out.write("WAVEfmt ", 8);
  const uint32_t fmt_size = 16; const uint16_t format = 1, channels = 1; const uint32_t byte_rate = rate * 2; const uint16_t block = 2, bits = 16;
  out.write(reinterpret_cast<const char*>(&fmt_size),4); out.write(reinterpret_cast<const char*>(&format),2); out.write(reinterpret_cast<const char*>(&channels),2); out.write(reinterpret_cast<const char*>(&rate),4); out.write(reinterpret_cast<const char*>(&byte_rate),4); out.write(reinterpret_cast<const char*>(&block),2); out.write(reinterpret_cast<const char*>(&bits),2); out.write("data",4); out.write(reinterpret_cast<const char*>(&bytes),4); out.write(reinterpret_cast<const char*>(samples.data()), bytes); return static_cast<bool>(out);
}

bool WriteJoinPoints(const fs::path& wav,
                     const std::vector<std::size_t>& join_points, int rate) {
  const fs::path path = wav.string() + ".joins.txt";
  std::ofstream out(path);
  if (!out) return false;
  out << "# sample_index milliseconds\n";
  for (std::size_t point : join_points)
    out << point << ' ' << point * 1000 / static_cast<std::size_t>(rate) << '\n';
  return static_cast<bool>(out);
}

std::string ShellQuote(const std::string& s) { std::string out = "'"; for (char c : s) { if (c == '\'') out += "'\\''"; else out += c; } return out + "'"; }

std::string TimeStamp(WallClock::time_point t) { const auto tt = WallClock::to_time_t(t); std::tm tm{}; localtime_r(&tt, &tm); const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch()) % 1000; std::ostringstream out; out << std::put_time(&tm, "%Y%m%d-%H-%M-%S-") << std::setfill('0') << std::setw(3) << ms.count(); return out.str(); }

std::string SpeakerTimeStamp(WallClock::time_point t) {
  const auto tt = WallClock::to_time_t(t); std::tm tm{}; localtime_r(&tt, &tm);
  const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(t.time_since_epoch()) % 1000;
  std::ostringstream out; out << std::put_time(&tm, "%y%m%d_%H-%M-%S-")
      << std::setfill('0') << std::setw(3) << ms.count(); return out.str();
}

class SenseVoiceRunner {
 public:
  explicit SenseVoiceRunner(const apm_example::AppConfig& c)
      : enabled_(c.asr.enabled),
        c_library_(AbsolutePath(c.asr.library)),
        model_(AbsolutePath(c.asr.model_path)),
        language_(c.asr.language) {}
  ~SenseVoiceRunner() { Close(); }
  bool Start() {
    if (!enabled_) return true;
    library_ = dlopen(c_library_.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!library_) { std::cerr << "[asr] load SenseVoice library failed: " << dlerror() << "\n"; return false; }
    init_ = reinterpret_cast<Init>(dlsym(library_, "AX_ASR_Init"));
    uninit_ = reinterpret_cast<Uninit>(dlsym(library_, "AX_ASR_Uninit"));
    run_ = reinterpret_cast<Run>(dlsym(library_, "AX_ASR_RunFile"));
    if (!init_ || !uninit_ || !run_) return false;
    handle_ = init_(AX_SENSEVOICE, model_.c_str());
    if (!handle_) { std::cerr << "[asr] AX_ASR_Init(SenseVoice) failed\n"; return false; }
    return true;
  }
  std::string Transcribe(const fs::path& wav) {
    if (!enabled_) return "";
    if (!handle_) return "[ASR_ERROR] sensevoice unavailable";
    char* result = nullptr;
    int status = -1;
    try {
      status = run_(handle_, wav.c_str(), language_.c_str(), &result);
    } catch (const std::exception& error) {
      return "[ASR_ERROR] " + std::string(error.what());
    }
    if (status != 0 || !result) return "[ASR_ERROR] sensevoice status=" + std::to_string(status);
    std::string text(result); std::free(result); return text;
  }
  void Close() {
    if (handle_ && uninit_) uninit_(handle_);
    if (library_) dlclose(library_);
    handle_ = nullptr;
    library_ = nullptr;
  }
 private:
  static bool WriteAll(int fd, const void* data, size_t n) { const char* p = static_cast<const char*>(data); while (n) { const ssize_t w = write(fd, p, n); if (w <= 0) return false; p += w; n -= w; } return true; }
  bool enabled_;
  using Init = AX_ASR_HANDLE (*)(AX_ASR_TYPE_E, const char*);
  using Uninit = void (*)(AX_ASR_HANDLE);
  using Run = int (*)(AX_ASR_HANDLE, const char*, const char*, char**);
  std::string c_library_;
  void* library_ = nullptr; AX_ASR_HANDLE handle_ = nullptr; Init init_ = nullptr; Uninit uninit_ = nullptr; Run run_ = nullptr;
  std::string model_, language_;
  pid_t pid_ = -1;
  int in_fd_ = -1, out_fd_ = -1;
};

struct LlmJob {
  std::string raw_text;
  std::string prompt;
  std::string output_prefix;
};

constexpr const char* kChineseTranslationRules =
    "你是翻译引擎，不是助手。必须只输出译文本身。禁止输出任何解释、分析、前缀、引号或思考过程。不确定时也必须直接给出最短的译文。";
constexpr const char* kEnglishTranslationRules =
    "You are a translation engine, not an assistant. You must output only the translation itself. Do not output any explanation, analysis, prefix, quotation marks, or thought process. When uncertain, you must also directly provide the shortest translation.";

class LlmWorker {
 public:
  LlmWorker(const apm_example::AppConfig& c,
            std::function<void(const std::string&, const ReplyTiming&)> on_begin,
            std::function<void(const std::string&)> on_token,
            std::function<void(const std::string&, bool, Clock::time_point)> on_end,
            NpuPartitionLock* npu2 = nullptr)
      : config_(c.llm),
        on_begin_(std::move(on_begin)), on_token_(std::move(on_token)),
        on_end_(std::move(on_end)), tts_enabled_(c.EnabledTtsCount() != 0),
        npu2_(npu2) {
    if (!config_.enabled) return;
    if (!Start()) {
      std::cerr << "[llm] Qwen3 worker disabled after startup failure\n";
      return;
    }
    active_ = true;
  }

  ~LlmWorker() { Close(); }

  bool active() const { return active_; }

  void ProcessAsrResult(const std::string& result, const playback_latency::Timing& asr_timing = {}) {
    if (!active_) return;
    std::stringstream lines(result);
    std::string line;
    while (std::getline(lines, line)) {
      // A worker error is not transcript metadata and must never be translated.
      if (line.rfind("[ASR_ERROR]", 0) == 0) continue;
      line = StripAsrMetadata(line);
      if (line.empty() || line.rfind("[ASR_ERROR]", 0) == 0) continue;
      const auto stats = text_utils::AnalyzeAsr(line);
      if (!stats.Accept(config_.min_asr_characters, config_.max_asr_punctuation_ratio)) {
        std::cerr << "[llm] ASR discarded: characters=" << stats.characters
                  << " punctuation_ratio=" << stats.Ratio() << "\n";
        continue;
      }
      LlmJob job;
      job.raw_text = std::move(line);
      job.prompt = job.raw_text;
      if (config_.translation_mode) {
        if (FirstTenCharactersContainChinese(job.raw_text)) {
          job.prompt = std::string(kEnglishTranslationRules) + "\n" +
              config_.zh_to_en_prompt + job.raw_text;
          job.output_prefix = "[en]";
        } else {
          job.prompt = std::string(kChineseTranslationRules) + "\n" +
              config_.en_to_zh_prompt + job.raw_text;
          job.output_prefix = "[zh]";
        }
      }
      ReplyTiming timing;
      if (tts_enabled_ && asr_timing.vad_submit) {
        timing = std::make_shared<playback_latency::Timing>(asr_timing);
        timing->reply_id = ++reply_id_;
      }
      Process(job, timing);
    }
  }

  void Close() {
    if (closed_) return;
    closed_ = true;
    if (input_fd_ >= 0) close(input_fd_);
    if (response_fd_ >= 0) close(response_fd_);
    input_fd_ = response_fd_ = -1;
    if (pid_ > 0) {
      int status = 0;
      while (waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
      pid_ = -1;
    }
    active_ = false;
  }

 private:
  static bool WriteAllFd(int fd, const void* data, std::size_t size) {
    const auto* input = static_cast<const unsigned char*>(data);
    while (size > 0) {
      const ssize_t count = write(fd, input, size);
      if (count <= 0) {
        if (count < 0 && errno == EINTR) continue;
        return false;
      }
      input += count;
      size -= static_cast<std::size_t>(count);
    }
    return true;
  }

  static bool ReadAllFd(int fd, void* data, std::size_t size) {
    auto* output = static_cast<unsigned char*>(data);
    while (size > 0) {
      const ssize_t count = read(fd, output, size);
      if (count == 0) return false;
      if (count < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      output += count;
      size -= static_cast<std::size_t>(count);
    }
    return true;
  }

  static bool ReadFrame(int fd, char* type, std::string* payload) {
    uint32_t size = 0;
    if (!ReadAllFd(fd, type, sizeof(*type)) ||
        !ReadAllFd(fd, &size, sizeof(size)) || size > 64U * 1024U * 1024U)
      return false;
    payload->assign(size, '\0');
    return ReadAllFd(fd, payload->data(), payload->size());
  }

  static std::string StripAsrMetadata(std::string text) {
    text.erase(std::remove(text.begin(), text.end(), '\r'), text.end());
    std::replace(text.begin(), text.end(), '\n', ' ');
    const auto trim = [](std::string* value) {
      const std::size_t begin = value->find_first_not_of(" \t");
      if (begin == std::string::npos) { value->clear(); return; }
      const std::size_t end = value->find_last_not_of(" \t");
      *value = value->substr(begin, end - begin + 1);
    };
    trim(&text);
    if (!text.empty() && text.front() == '[') {
      const std::size_t close = text.find("] ");
      if (close != std::string::npos) text.erase(0, close + 2);
    }
    const std::size_t first_space = text.find(' ');
    if (first_space != std::string::npos &&
        text.substr(0, first_space).find('@') != std::string::npos)
      text.erase(0, first_space + 1);
    trim(&text);
    return text;
  }

  static bool FirstTenCharactersContainChinese(const std::string& text) {
    std::size_t offset = 0;
    int characters = 0;
    while (offset < text.size() && characters < 10) {
      const unsigned char lead = static_cast<unsigned char>(text[offset]);
      uint32_t codepoint = lead;
      std::size_t width = 1;
      if ((lead & 0xE0U) == 0xC0U && offset + 1 < text.size()) {
        codepoint = (lead & 0x1FU) << 6;
        codepoint |= static_cast<unsigned char>(text[offset + 1]) & 0x3FU;
        width = 2;
      } else if ((lead & 0xF0U) == 0xE0U && offset + 2 < text.size()) {
        codepoint = (lead & 0x0FU) << 12;
        codepoint |= (static_cast<unsigned char>(text[offset + 1]) & 0x3FU) << 6;
        codepoint |= static_cast<unsigned char>(text[offset + 2]) & 0x3FU;
        width = 3;
      } else if ((lead & 0xF8U) == 0xF0U && offset + 3 < text.size()) {
        codepoint = (lead & 0x07U) << 18;
        codepoint |= (static_cast<unsigned char>(text[offset + 1]) & 0x3FU) << 12;
        codepoint |= (static_cast<unsigned char>(text[offset + 2]) & 0x3FU) << 6;
        codepoint |= static_cast<unsigned char>(text[offset + 3]) & 0x3FU;
        width = 4;
      }
      if ((codepoint >= 0x3400U && codepoint <= 0x4DBFU) ||
          (codepoint >= 0x4E00U && codepoint <= 0x9FFFU) ||
          (codepoint >= 0xF900U && codepoint <= 0xFAFFU) ||
          (codepoint >= 0x20000U && codepoint <= 0x2FA1FU))
        return true;
      offset += width;
      ++characters;
    }
    return false;
  }

  static void AddArg(std::vector<std::string>* args,
                     const std::string& name, const std::string& value) {
    args->push_back(name);
    args->push_back(value);
  }

  bool Start() {
    const std::string executable = FindExecutable(config_.runner);
    if (executable.empty()) {
      std::cerr << "[llm] runner is not executable: " << config_.runner << "\n";
      return false;
    }
    int input_pipe[2] = {-1, -1};
    int response_pipe[2] = {-1, -1};
    if (pipe2(input_pipe, O_CLOEXEC) != 0 ||
        pipe2(response_pipe, O_CLOEXEC) != 0) {
      std::cerr << "[llm] cannot create worker pipes\n";
      for (int fd : input_pipe) if (fd >= 0) close(fd);
      for (int fd : response_pipe) if (fd >= 0) close(fd);
      return false;
    }

    std::vector<std::string> args{executable};
    AddArg(&args, "--model", AbsolutePath(config_.model_path));
    AddArg(&args, "--system", config_.translation_mode ?
        std::string(kChineseTranslationRules) + "\n" + kEnglishTranslationRules :
        config_.system_prompt);
    if (config_.dynamic_load) args.emplace_back("--dynamic-load");
    AddArg(&args, "--dynamic-pool", std::to_string(config_.dynamic_load_pool_size));
    if (!config_.memory_guard) args.emplace_back("--no-memory-guard");
    AddArg(&args, "--memory-floor-mb", std::to_string(config_.memory_guard_floor_mb));
    AddArg(&args, "--max-tokens", std::to_string(config_.max_tokens));
    AddArg(&args, "--temperature", std::to_string(config_.temperature));
    AddArg(&args, "--top-p", std::to_string(config_.top_p));
    AddArg(&args, "--top-k", std::to_string(config_.top_k));
    AddArg(&args, "--repetition-penalty", std::to_string(config_.repetition_penalty));
    AddArg(&args, "--frequency-penalty", std::to_string(config_.frequency_penalty));
    AddArg(&args, "--presence-penalty", std::to_string(config_.presence_penalty));
    AddArg(&args, "--thinking", config_.thinking_mode);
    AddArg(&args, "--lock-file", config_.npu_lock_file);
    args.emplace_back("--no-lock");
    AddArg(&args, "--response-fd", "3");
    if (!config_.reset_context) args.emplace_back("--keep-context");
    if (config_.stream_tokens || tts_enabled_) args.emplace_back("--stream-tokens");

    pid_ = fork();
    if (pid_ < 0) {
      std::cerr << "[llm] fork failed\n";
      for (int fd : input_pipe) close(fd);
      for (int fd : response_pipe) close(fd);
      return false;
    }
    if (pid_ == 0) {
      dup2(input_pipe[0], STDIN_FILENO);
      dup2(response_pipe[1], 3);
      for (int fd : input_pipe)
        if (fd != STDIN_FILENO && fd != 3) close(fd);
      for (int fd : response_pipe)
        if (fd != STDIN_FILENO && fd != 3) close(fd);
      std::vector<char*> argv;
      argv.reserve(args.size() + 1);
      for (std::string& arg : args) argv.push_back(arg.data());
      argv.push_back(nullptr);
      execv(executable.c_str(), argv.data());
      const std::string message = "exec failed: " + std::string(std::strerror(errno));
      const char type = 'E';
      const uint32_t size = static_cast<uint32_t>(message.size());
      WriteAllFd(3, &type, sizeof(type));
      WriteAllFd(3, &size, sizeof(size));
      WriteAllFd(3, message.data(), message.size());
      _exit(127);
    }
    close(input_pipe[0]);
    close(response_pipe[1]);
    input_fd_ = input_pipe[1];
    response_fd_ = response_pipe[0];

    char type = 0;
    std::string message;
    if (!ReadFrame(response_fd_, &type, &message) || type != 'R') {
      std::cerr << "[llm] startup failed: "
                << (message.empty() ? "worker exited" : message) << "\n";
      close(input_fd_);
      close(response_fd_);
      input_fd_ = response_fd_ = -1;
      int status = 0;
      while (waitpid(pid_, &status, 0) < 0 && errno == EINTR) {}
      pid_ = -1;
      return false;
    }
    std::cerr << "[llm] Qwen3 loaded; synchronous Cell processing is ready\n";
    return true;
  }

  void Process(const LlmJob& job, const ReplyTiming& timing) {
    bool success = false;
    std::string final_text;
    Clock::time_point finished;
    if (on_begin_) on_begin_(job.output_prefix, timing);
    try {
      NpuPartitionLock::Lease lease(npu2_);
      const uint32_t size = static_cast<uint32_t>(job.prompt.size());
      if (timing) timing->qwen_begin = playback_latency::NowNs();
      if (!WriteAllFd(input_fd_, &size, sizeof(size)) ||
          !WriteAllFd(input_fd_, job.prompt.data(), job.prompt.size()))
        throw std::runtime_error("worker input pipe closed");
      if (config_.stream_tokens) std::cerr << "[llm:stream] " << job.output_prefix;
      while (true) {
        char type = 0;
        std::string payload;
        if (!ReadFrame(response_fd_, &type, &payload))
          throw std::runtime_error("worker response pipe closed");
        if (type == 'T') {
          if (timing && !timing->qwen_first_token && !payload.empty())
            timing->qwen_first_token = playback_latency::NowNs();
          if (config_.stream_tokens) std::cerr << payload << std::flush;
          if (on_token_) on_token_(payload);
        } else if (type == 'D') {
          finished = Clock::now();
          final_text = std::move(payload);
          SaveResult(job, job.output_prefix + final_text);
          success = true;
          break;
        } else if (type == 'E') {
          std::cerr << "[llm] inference failed: " << payload << "\n";
          break;
        }
      }
    } catch (const std::exception& error) {
      std::cerr << "[llm] " << error.what() << "\n";
    }
    if (config_.stream_tokens) std::cerr << '\n';
    if (on_end_) on_end_(final_text, success, finished);
  }

  void SaveResult(const LlmJob& job, const std::string& response) const {
    const fs::path output(config_.output_file);
    std::error_code ec;
    if (!output.parent_path().empty())
      fs::create_directories(output.parent_path(), ec);
    std::ofstream stream(output, std::ios::app);
    if (!stream) {
      std::cerr << "[llm] cannot append output: " << output << "\n";
      return;
    }
    stream << "[" << TimeStamp(WallClock::now()) << "] ASR: " << job.raw_text << "\n"
           << "[" << TimeStamp(WallClock::now()) << "] Qwen3: " << response << "\n";
    std::cerr << "[llm] response saved: " << output << "\n";
  }

  apm_example::AppConfig::Llm config_;
  std::function<void(const std::string&, const ReplyTiming&)> on_begin_;
  std::function<void(const std::string&)> on_token_;
  std::function<void(const std::string&, bool, Clock::time_point)> on_end_;
  bool tts_enabled_ = false;
  NpuPartitionLock* npu2_;
  pid_t pid_ = -1;
  int input_fd_ = -1;
  int response_fd_ = -1;
  bool active_ = false;
  bool closed_ = false;
  uint64_t reply_id_ = 0;
};

class PlaybackMixer {
 public:
  void AppendTts(std::vector<int16_t> samples, const ReplyTiming& timing = {}) {
    if (samples.empty()) return;
    std::lock_guard<std::mutex> lock(mutex_);
    std::optional<playback_latency::Marker> mark;
    if (timing && timing->reply_id != marked_reply_) {
      // First TTS sample at or above -45 dBFS peak, before monitor mixing.
      const auto onset = std::find_if(samples.begin(), samples.end(),
                                     [](int16_t value) { return std::abs(value) >= 185; });
      if (onset != samples.end()) {
        mark = playback_latency::Marker{static_cast<uint64_t>(onset - samples.begin()), *timing};
        marked_reply_ = timing->reply_id;
      }
    }
    tts_.push_back({std::move(samples), std::move(mark)});
  }

  void ClearTts() {
    std::lock_guard<std::mutex> lock(mutex_);
    tts_.clear();
    offset_ = 0;
  }

  std::size_t PendingFrames() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return tts_.size();
  }

  void Mix(std::vector<int16_t>* monitor, bool monitor_enabled,
           std::vector<playback_latency::Marker>* marks = nullptr) {
    std::lock_guard<std::mutex> lock(mutex_);
    for (size_t i = 0; i < monitor->size(); ++i) {
      auto& sample = (*monitor)[i];
      const int base = monitor_enabled ? sample : 0;
      int tts = 0;
      if (!tts_.empty()) {
        const auto& block = tts_.front();
        if (marks && block.mark && block.mark->offset == offset_)
          marks->push_back({i, block.mark->timing});
        tts = block.samples[offset_++];
        if (offset_ == block.samples.size()) {
          tts_.pop_front();
          offset_ = 0;
        }
      }
      sample = static_cast<int16_t>(
          std::max(-32768, std::min(32767, base + tts)));
    }
  }

 private:
  struct Block {
    std::vector<int16_t> samples;
    std::optional<playback_latency::Marker> mark;
  };
  mutable std::mutex mutex_;
  std::deque<Block> tts_;
  std::size_t offset_ = 0;
  uint64_t marked_reply_ = 0;
};

uint16_t ReadLe16(const unsigned char* input) {
  return static_cast<uint16_t>(input[0]) |
         (static_cast<uint16_t>(input[1]) << 8);
}

uint32_t ReadLe32(const unsigned char* input) {
  return static_cast<uint32_t>(input[0]) |
         (static_cast<uint32_t>(input[1]) << 8) |
         (static_cast<uint32_t>(input[2]) << 16) |
         (static_cast<uint32_t>(input[3]) << 24);
}

bool LoadWavForPlayback(const fs::path& path, float gain,
                        std::vector<int16_t>* output, std::string* error) {
  std::ifstream stream(path, std::ios::binary | std::ios::ate);
  if (!stream) { *error = "cannot open WAV"; return false; }
  const std::streamoff length = stream.tellg();
  if (length < 12) { *error = "WAV is too small"; return false; }
  std::vector<unsigned char> bytes(static_cast<std::size_t>(length));
  stream.seekg(0);
  if (!stream.read(reinterpret_cast<char*>(bytes.data()), length)) {
    *error = "cannot read WAV";
    return false;
  }
  if (std::memcmp(bytes.data(), "RIFF", 4) != 0 ||
      std::memcmp(bytes.data() + 8, "WAVE", 4) != 0) {
    *error = "unsupported WAV container";
    return false;
  }

  uint16_t format = 0, channels = 0, bits = 0;
  uint32_t rate = 0;
  const unsigned char* pcm = nullptr;
  std::size_t pcm_bytes = 0;
  for (std::size_t offset = 12; offset + 8 <= bytes.size();) {
    const unsigned char* header = bytes.data() + offset;
    const uint32_t chunk_size = ReadLe32(header + 4);
    const std::size_t payload = offset + 8;
    if (payload + chunk_size > bytes.size()) {
      *error = "truncated WAV chunk";
      return false;
    }
    if (std::memcmp(header, "fmt ", 4) == 0 && chunk_size >= 16) {
      format = ReadLe16(bytes.data() + payload);
      channels = ReadLe16(bytes.data() + payload + 2);
      rate = ReadLe32(bytes.data() + payload + 4);
      bits = ReadLe16(bytes.data() + payload + 14);
    } else if (std::memcmp(header, "data", 4) == 0) {
      pcm = bytes.data() + payload;
      pcm_bytes = chunk_size;
    }
    offset = payload + chunk_size + (chunk_size & 1U);
  }
  if (format != 1 || channels == 0 || rate == 0 || bits != 16 || !pcm) {
    *error = "Hojo WAV must be PCM S16";
    return false;
  }
  const std::size_t frames = pcm_bytes / (sizeof(int16_t) * channels);
  if (frames == 0) { *error = "Hojo WAV has no samples"; return false; }

  auto mono_at = [&](std::size_t frame) {
    int sum = 0;
    for (std::size_t channel = 0; channel < channels; ++channel) {
      const std::size_t index = (frame * channels + channel) * 2;
      sum += static_cast<int16_t>(ReadLe16(pcm + index));
    }
    return static_cast<float>(sum) / channels;
  };
  const std::size_t target_frames =
      (frames * static_cast<std::size_t>(kRateIn) + rate - 1) / rate;
  output->resize(target_frames);
  for (std::size_t i = 0; i < target_frames; ++i) {
    const double position = static_cast<double>(i) * rate / kRateIn;
    const std::size_t first = std::min(
        static_cast<std::size_t>(position), frames - 1);
    const std::size_t second = std::min(first + 1, frames - 1);
    const double fraction = position - first;
    const double sample =
        (mono_at(first) * (1.0 - fraction) + mono_at(second) * fraction) * gain;
    (*output)[i] = static_cast<int16_t>(std::max(
        -32768.0, std::min(32767.0, std::round(sample))));
  }
  return true;
}

class HojoTtsWorker {
 public:
  HojoTtsWorker(const apm_example::AppConfig& c,
                TtsPlayback playback,
                PlaybackMixer* mixer = nullptr, NpuPartitionLock* npu1 = nullptr)
      : config_(c.hojo_tts),
        playback_(std::move(playback)),
        mixer_(mixer),
        npu1_(npu1),
        jobs_(static_cast<std::size_t>(
            std::max(0, c.hojo_tts.queue_capacity))) {
    if (!config_.enabled) return;
    executable_ = FindExecutable(config_.runner);
    if (executable_.empty()) {
      std::cerr << "[hojo] runner is not executable: " << config_.runner << "\n";
      return;
    }
    std::error_code ec;
    fs::create_directories(config_.output_dir, ec);
    if (ec) {
      std::cerr << "[hojo] cannot create output directory: " << ec.message() << "\n";
      return;
    }
    if (!StartServer()) {
      std::cerr << "[hojo] resident runner failed to start\n";
      return;
    }
    active_ = true;
    thread_ = std::thread([this] { Loop(); });
    status_thread_ = std::thread([this] {
      std::unique_lock<std::mutex> lock(status_mutex_);
      while (!status_stopped_) {
        PublishStatus();
        status_cv_.wait_for(lock, std::chrono::milliseconds(200),
                            [this] { return status_stopped_; });
      }
      PublishStatus();
    });
    std::cerr << "[hojo] streaming synthesis queue is ready\n";
  }

  ~HojoTtsWorker() { Close(); }

  bool active() const { return active_; }

  void Begin(const std::string& prefix, const ReplyTiming& timing = {}) {
    if (!active_) return;
    reply_timing_ = timing;
    prefix_ = requested_prefix_ = prefix;
    raw_stream_.clear();
    head_.clear();
    head_done_ = false;
    overloaded_ = false;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      committed_.clear();
    }
    chunks_ = NewChunks();
  }

  void Token(const std::string& delta) {
    if (!active_) return;
    raw_stream_ += delta;
    if (overloaded_) return;
    Feed(delta, false);
  }

  void Finish(const std::string& final_text, bool success) {
    if (!active_) return;
    if (!overloaded_) {
      if (success && final_text.rfind(raw_stream_, 0) == 0) {
        Feed(final_text.substr(raw_stream_.size()), true);
      } else {
        std::vector<TextChunk> committed;
        {
          std::lock_guard<std::mutex> lock(state_mutex_);
          DiscardPending();
          committed = committed_;
        }
        if (success) {
          prefix_ = requested_prefix_;
          head_.clear();
          head_done_ = false;
          auto final_chunks = Split(final_text, true);
          if (final_chunks.size() >= committed.size() &&
              std::equal(committed.begin(), committed.end(), final_chunks.begin())) {
            for (auto it = final_chunks.begin() + committed.size(); it != final_chunks.end(); ++it) {
              if (!Enqueue(std::move(*it))) break;
            }
          } else {
            std::cerr << "[hojo] final Qwen text revised a segment already queued for playback; "
                         "discarded the rest of this reply\n";
          }
        }
      }
    }
    // Keep the original FIFO Cell boundary and leave the server protocol
    // entirely on the worker thread, including final cache cleanup.
    auto done = std::make_shared<std::promise<void>>();
    auto completion = done->get_future();
    if (!jobs_.Push([this, done] {
          Command("CLEAR");
          done->set_value();
        }))
      throw std::runtime_error("Hojo synthesis queue closed");
    completion.get();
  }

  void Close() {
    if (closed_) return;
    closed_ = true;
    jobs_.Close();
    if (thread_.joinable()) thread_.join();
    {
      std::lock_guard<std::mutex> lock(status_mutex_);
      status_stopped_ = true;
    }
    status_cv_.notify_all();
    if (status_thread_.joinable()) status_thread_.join();
    if (server_in_ >= 0) close(server_in_);
    if (server_out_ >= 0) close(server_out_);
    server_in_ = server_out_ = -1;
    if (server_pid_ > 0) {
      int status = 0;
      while (waitpid(server_pid_, &status, 0) < 0 && errno == EINTR) {}
      server_pid_ = -1;
    }
    active_ = false;
  }

 private:
  HojoTextChunks NewChunks() const {
    return HojoTextChunks(config_.min_chinese_characters,
                          config_.min_english_words, prefix_);
  }

  void PublishStatus() const {
    const fs::path path = fs::path(config_.output_dir) / "queue-status.json";
    const fs::path temporary = path.string() + ".tmp";
    std::size_t text, audio, overflows;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      text = pending_;
      audio = mixer_ ? mixer_->PendingFrames() : 0;
      overflows = overflows_;
    }
    {
      std::ofstream out(temporary);
      out << "{\"pending_frames\":" << text + audio
          << ",\"text_frames\":" << text << ",\"playback_frames\":" << audio
          << ",\"threshold\":" << config_.backlog_threshold
          << ",\"overflows\":" << overflows
          << ",\"running\":" << (status_stopped_ ? "false" : "true")
          << ",\"updated_unix_ms\":"
          << std::chrono::duration_cast<std::chrono::milliseconds>(
                 WallClock::now().time_since_epoch()).count() << "}\n";
      if (!out) return;
    }
    std::error_code ec;
    fs::rename(temporary, path, ec);
  }

  bool PlayNotice(const fs::path& wav) {
    std::vector<int16_t> samples;
    std::string error;
    if (!LoadWavForPlayback(wav, config_.playback_gain, &samples, &error)) return false;
    if (playback_) playback_(std::move(samples), {});
    PublishLatestWav(wav);
    std::cerr << "[hojo] slow-down notice queued: " << wav << "\n";
    return true;
  }

  // Caller holds state_mutex_. Serialize the invalidation with playback publication.
  void DiscardPending() {
    ++generation_;
    jobs_.Clear();
    pending_ = 0;
  }

  void QueueNotice(int voice) {
    const bool chinese = voice >= 13;
    const fs::path wav = fs::path(config_.notice_dir) /
        (std::string(chinese ? "zh-" : "en-") + std::to_string(voice) + ".wav");
    if (PlayNotice(wav)) return;
    const auto id = ++sequence_;
    jobs_.Push([this, id, voice, chinese, wav] {
      std::error_code ec;
      fs::create_directories(config_.notice_dir, ec);
      const std::string text = chinese ? "请慢点说，我跟不上了。" :
          "Please speak more slowly, I can’t keep up.";
      NpuPartitionLock::Lease lease(npu1_);
      if (!Prepare(id, voice, text) || !Command(SynthesisRequest(id, wav)) || !PlayNotice(wav))
        std::cerr << "[hojo] cannot play slow-down notice: " << wav << "\n";
    });
  }

  static bool ContainsChinese(const std::string& text) {
    std::size_t offset = 0;
    while (offset < text.size()) {
      const unsigned char lead = static_cast<unsigned char>(text[offset]);
      uint32_t codepoint = lead;
      std::size_t width = 1;
      if ((lead & 0xE0U) == 0xC0U && offset + 1 < text.size()) {
        codepoint = (lead & 0x1FU) << 6;
        codepoint |= static_cast<unsigned char>(text[offset + 1]) & 0x3FU;
        width = 2;
      } else if ((lead & 0xF0U) == 0xE0U && offset + 2 < text.size()) {
        codepoint = (lead & 0x0FU) << 12;
        codepoint |= (static_cast<unsigned char>(text[offset + 1]) & 0x3FU) << 6;
        codepoint |= static_cast<unsigned char>(text[offset + 2]) & 0x3FU;
        width = 3;
      } else if ((lead & 0xF8U) == 0xF0U && offset + 3 < text.size()) {
        codepoint = (lead & 0x07U) << 18;
        codepoint |= (static_cast<unsigned char>(text[offset + 1]) & 0x3FU) << 12;
        codepoint |= (static_cast<unsigned char>(text[offset + 2]) & 0x3FU) << 6;
        codepoint |= static_cast<unsigned char>(text[offset + 3]) & 0x3FU;
        width = 4;
      }
      if ((codepoint >= 0x3400U && codepoint <= 0x4DBFU) ||
          (codepoint >= 0x4E00U && codepoint <= 0x9FFFU) ||
          (codepoint >= 0xF900U && codepoint <= 0xFAFFU) ||
          (codepoint >= 0x20000U && codepoint <= 0x2FA1FU))
        return true;
      offset += width;
    }
    return false;
  }

  bool StartServer() {
    int input_pipe[2] = {-1, -1};
    int output_pipe[2] = {-1, -1};
    if (pipe2(input_pipe, O_CLOEXEC) != 0 || pipe2(output_pipe, O_CLOEXEC) != 0) {
      for (int fd : input_pipe) if (fd >= 0) close(fd);
      for (int fd : output_pipe) if (fd >= 0) close(fd);
      return false;
    }
    std::vector<std::string> args = {
        executable_, "--server", AbsolutePath(config_.model_path), "17659",
        AbsolutePath(config_.model_path + "/fine_local.axmodel"),
        AbsolutePath(config_.model_path + "/decoder_sq.axmodel"),
        AbsolutePath(config_.model_path + "/speaker_vecs.bin"),
        AbsolutePath(config_.model_path + "/id2code.bin")};
    std::vector<char*> argv;
    for (std::string& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    server_pid_ = fork();
    if (server_pid_ < 0) {
      for (int fd : input_pipe) close(fd);
      for (int fd : output_pipe) close(fd);
      return false;
    }
    if (server_pid_ == 0) {
      dup2(input_pipe[0], STDIN_FILENO);
      dup2(output_pipe[1], STDOUT_FILENO);
      close(input_pipe[0]); close(input_pipe[1]);
      close(output_pipe[0]); close(output_pipe[1]);
      execv(executable_.c_str(), argv.data());
      _exit(127);
    }
    close(input_pipe[0]); close(output_pipe[1]);
    server_in_ = input_pipe[1];
    server_out_ = output_pipe[0];
    std::string ready;
    while (ReadServerLine(&ready)) {
      if (ready.rfind("READY", 0) == 0) break;
    }
    if (ready != "READY PREPARE_V1") {
      std::cerr << "[hojo] runner requires PREPARE_V1; rebuild hojo-tts-resident\n";
      CloseServer();
      return false;
    }
    std::cerr << "[hojo] resident runner is ready\n";
    return true;
  }

  bool ReadServerLine(std::string* line) {
    line->clear();
    char c = 0;
    while (true) {
      const ssize_t n = read(server_out_, &c, 1);
      if (n < 0 && errno == EINTR) continue;
      if (n != 1) return false;
      if (c == '\n') return true;
      line->push_back(c);
    }
  }

  void CloseServer() {
    if (server_in_ >= 0) close(server_in_);
    if (server_out_ >= 0) close(server_out_);
    server_in_ = server_out_ = -1;
    if (server_pid_ > 0) {
      int status = 0;
      while (waitpid(server_pid_, &status, 0) < 0 && errno == EINTR) {}
      server_pid_ = -1;
    }
  }

  bool Command(const std::string& command) {
    const std::string request = command + "\n";
    if (server_in_ < 0 || !WriteAllFd(server_in_, request.data(), request.size()))
      return false;
    std::string response;
    while (ReadServerLine(&response)) {
      if (response == "OK") return true;
      if (response.rfind("ERR ", 0) == 0) {
        std::cerr << "[hojo] " << response << "\n";
        return false;
      }
    }
    return false;
  }

  struct TextChunk {
    std::string text;
    int voice;
    bool operator==(const TextChunk& other) const {
      return voice == other.voice && text == other.text;
    }
  };

  std::vector<TextChunk> Split(std::string delta, bool final) {
    if (!head_done_) {
      head_ += delta;
      if (!final && head_.size() < 4) return {};
      if (head_.rfind("[zh]", 0) == 0 || head_.rfind("[en]", 0) == 0) {
        if (prefix_.empty()) prefix_ = head_.substr(0, 4);
        head_.erase(0, 4);
      }
      chunks_ = NewChunks();
      delta = std::move(head_);
      head_done_ = true;
    }
    std::vector<TextChunk> result;
    for (auto& text : chunks_.Feed(delta, final)) {
      const bool chinese = prefix_ == "[zh]" ||
          (prefix_.empty() && ContainsChinese(text));
      std::replace(text.begin(), text.end(), '\r', ' ');
      std::replace(text.begin(), text.end(), '\n', ' ');
      result.push_back({std::move(text), chinese ? config_.chinese_voice : config_.english_voice});
    }
    return result;
  }

  void Feed(std::string delta, bool final) {
    for (auto& chunk : Split(std::move(delta), final)) {
      if (!Enqueue(std::move(chunk))) break;
    }
  }

  bool Enqueue(TextChunk chunk) {
    uint64_t generation;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      const auto backlog = ++pending_ + (mixer_ ? mixer_->PendingFrames() : 0);
      if (config_.backlog_threshold > 0 &&
          backlog > static_cast<std::size_t>(config_.backlog_threshold)) {
        overloaded_ = true;
        ++overflows_;
        DiscardPending();
        if (mixer_) mixer_->ClearTts();
        std::cerr << "[hojo] backlog exceeded " << config_.backlog_threshold
                  << "; discarded pending text/audio; notice voice=" << chunk.voice << "\n";
        QueueNotice(chunk.voice);
        return false;
      }
      generation = generation_;
    }
    return jobs_.Push([this, id = ++sequence_, chunk = std::move(chunk), generation, timing = reply_timing_] {
      SynthesizeChunk(id, chunk, generation, timing);
    });
  }

  bool Prepare(uint64_t id, int voice, const std::string& text) {
    return Command("PREPARE " + std::to_string(id) + " " + std::to_string(voice) + " " + text);
  }

  std::string SynthesisRequest(uint64_t id, const fs::path& wav) const {
    std::ostringstream request;
    request << "SYNTH " << id << ' ' << config_.max_new_tokens
            << ' ' << std::quoted(AbsolutePath(wav.string()));
    return request.str();
  }

  bool Current(uint64_t generation) const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return generation == generation_;
  }

  static bool WriteAllFd(int fd, const void* data, std::size_t size) {
    const auto* p = static_cast<const char*>(data);
    while (size) {
      const ssize_t n = write(fd, p, size);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) return false;
      p += n; size -= static_cast<std::size_t>(n);
    }
    return true;
  }

  void Loop() {
    std::function<void()> job;
    while (jobs_.Pop(&job)) {
      try { job(); }
      catch (const std::exception& error) {
        std::cerr << "[hojo] synthesis queue: " << error.what() << "\n";
      }
    }
  }

  void SynthesizeChunk(uint64_t id, const TextChunk& chunk, uint64_t generation, const ReplyTiming& timing) {
    if (!Current(generation)) return;
    const fs::path wav = fs::path(config_.output_dir) /
        (TimeStamp(WallClock::now()) + "-" + std::to_string(id) + ".wav");
    std::vector<int16_t> samples;
    bool ready = false;
    try {
      if (timing && !timing->tts_begin) timing->tts_begin = playback_latency::NowNs();
      if (!Prepare(id, chunk.voice, chunk.text)) {
        std::cerr << "[hojo] preparation failed: chunk=" << id << "\n";
      } else if (Synthesize(id, wav, generation)) {
        std::string error;
        ready = LoadWavForPlayback(wav, config_.playback_gain, &samples, &error);
        if (!ready) std::cerr << "[hojo] cannot load output WAV: " << error << "\n";
      } else if (Current(generation)) {
        std::cerr << "[hojo] synthesis failed: " << wav << "\n";
      }
    } catch (const std::exception& error) {
      std::cerr << "[hojo] " << error.what() << "\n";
    }
    bool keep = false;
    {
      std::lock_guard<std::mutex> lock(state_mutex_);
      if (generation == generation_) {
        --pending_;
        if (ready) {
          if (timing && !timing->first_pcm) timing->first_pcm = playback_latency::NowNs();
          if (playback_) playback_(std::move(samples), timing);
          committed_.push_back(chunk);
          PublishLatestWav(wav);
          keep = config_.keep_wav;
          std::cerr << "[hojo] chunk=" << id << " voice=" << chunk.voice
                    << " queued for playback: " << wav << "\n";
        }
      }
    }
    if (!keep) RemoveWav(wav);
  }

  bool Synthesize(uint64_t id, const fs::path& wav, uint64_t generation) {
    NpuPartitionLock::Lease lease(npu1_);
    if (!Current(generation)) return false;
    std::cerr << "[hojo] synthesis started: chunk=" << id << "\n";
    return Command(SynthesisRequest(id, wav));
  }

  void PublishLatestWav(const fs::path& wav) const {
    const std::string latest_name = "latest-" + wav.filename().string();
    const fs::path latest = fs::path(config_.output_dir) / latest_name;
    const fs::path temporary =
        fs::path(config_.output_dir) / ("." + latest_name + ".tmp");
    std::error_code ec;
    fs::remove(temporary, ec);
    ec.clear();
    fs::create_hard_link(wav, temporary, ec);
    if (ec) {
      ec.clear();
      fs::copy_file(wav, temporary, fs::copy_options::overwrite_existing, ec);
    }
    if (ec) {
      std::cerr << "[hojo] cannot stage latest WAV: " << ec.message() << "\n";
      return;
    }
    fs::rename(temporary, latest, ec);
    if (ec) {
      std::cerr << "[hojo] cannot publish latest WAV: " << ec.message() << "\n";
      fs::remove(temporary, ec);
      return;
    }
    for (const auto& entry : fs::directory_iterator(config_.output_dir, ec)) {
      if (ec) break;
      const std::string name = entry.path().filename().string();
      if ((name.rfind("latest-", 0) == 0 && entry.path() != latest) ||
          name == "latest.wav") {
        std::error_code remove_error;
        fs::remove(entry.path(), remove_error);
      }
    }
  }

  void RemoveWav(const fs::path& wav) const {
    std::error_code ec;
    fs::remove(wav, ec);
    if (ec) std::cerr << "[hojo] cannot remove temporary WAV: "
                      << ec.message() << "\n";
  }

  apm_example::AppConfig::HojoTts config_;
  TtsPlayback playback_;
  ReplyTiming reply_timing_;
  PlaybackMixer* mixer_ = nullptr;
  NpuPartitionLock* npu1_;
  mutable std::mutex state_mutex_;
  std::size_t pending_ = 0, overflows_ = 0;
  uint64_t generation_ = 0;
  BlockingQueue<std::function<void()>> jobs_;
  std::vector<TextChunk> committed_;
  HojoTextChunks chunks_;
  std::string prefix_, requested_prefix_, raw_stream_, head_;
  bool head_done_ = false;
  bool overloaded_ = false;
  std::thread thread_;
  std::thread status_thread_;
  std::mutex status_mutex_;
  std::condition_variable status_cv_;
  bool status_stopped_ = false;
  std::string executable_;
  pid_t server_pid_ = -1;
  int server_in_ = -1;
  int server_out_ = -1;
  uint64_t sequence_ = 0;
  bool active_ = false;
  bool closed_ = false;
};

#include "m5/tts_worker.h"

class ResultWorker {
 public:
  ResultWorker(const apm_example::AppConfig& c,
               NpuPartitionLock* npu2_arbiter,
               TtsPlayback playback,
               PlaybackMixer* mixer = nullptr, NpuPartitionLock* npu1_arbiter = nullptr)
      : c_(c), npu2_arbiter_(npu2_arbiter),
        hojo_(c, playback, mixer, npu1_arbiter),
        streaming_tts_(c.m5_tts, std::move(playback)),
        asr_(c),
        llm_(c,
             [this](const std::string& prefix, const ReplyTiming& timing) {
               streaming_tts_.Begin(prefix, timing);
               hojo_.Begin(prefix, timing);
             },
             [this](const std::string& token) {
               streaming_tts_.Token(token);
               hojo_.Token(token);
             },
             [this](const std::string& text, bool success, Clock::time_point finished) {
               streaming_tts_.Finish(text, success, finished);
               hojo_.Finish(text, success);
             }, npu2_arbiter),
        jobs_(static_cast<std::size_t>(std::max(0, c.llm.queue_capacity))) {
    fs::create_directories(c_.output.temp_dir);
    fs::create_directories(c_.output.mp3_dir);
    const std::string configured = FindExecutable(c_.output.mp3_encoder);
    if (!configured.empty() && fs::path(configured).filename() == "lame") {
      encoder_ = configured;
      encoder_kind_ = EncoderKind::kLame;
    } else {
      const std::string lame = FindExecutable("lame");
      if (!lame.empty()) {
        encoder_ = lame;
        encoder_kind_ = EncoderKind::kLame;
      } else if (!configured.empty() && FfmpegHasMp3Lame(configured)) {
        encoder_ = configured;
        encoder_kind_ = EncoderKind::kFfmpeg;
      } else {
        const std::string ffmpeg = FindExecutable("ffmpeg");
        if (!ffmpeg.empty() && FfmpegHasMp3Lame(ffmpeg)) {
          encoder_ = ffmpeg;
          encoder_kind_ = EncoderKind::kFfmpeg;
        }
      }
    }
    if (encoder_.empty()) {
      std::cerr << "[mp3] no usable encoder found; WAV files will be retained\n";
    } else {
      std::cerr << "[mp3] encoder=" << encoder_ << "\n";
    }
    if (c_.llm.enabled && !llm_.active())
      throw std::runtime_error("Qwen3 is enabled but its resident worker is unavailable");
    if (c_.hojo_tts.enabled && !hojo_.active())
      throw std::runtime_error("Hojo TTS is enabled but its resident worker is unavailable");
    if (!asr_.Start()) {
      std::cerr << "[asr] failed to start SenseVoice; transcription will be skipped\n";
    }
    if (c_.asr.enabled && c_.llm.enabled && c_.hojo_tts.enabled)
      std::cerr << "[pipeline] ASR -> Qwen3 -> Hojo TTS chain is ready (FIFO Cells, chunk playback)\n";
    if (c_.asr.enabled && c_.llm.enabled && c_.m5_tts.enabled)
      std::cerr << "[pipeline] ASR -> Qwen3 -> M5-TTS chain is ready (streaming PCM)\n";
    thread_ = std::thread([this] { Loop(); });
  }
  ~ResultWorker() { Close(); }
  void Submit(Segment s) {
    s.timing.segment_id = ++segment_id_;
    s.timing.vad_submit = playback_latency::NowNs();
    jobs_.Push(std::move(s));
  }
  void Close(bool /*abort*/ = false) {
    if (closed_) return;
    closed_ = true;
    jobs_.Close();
    if (thread_.joinable()) thread_.join();
    // Models are loaded Hojo -> Qwen -> SenseVoice. Release them in reverse
    // order so Qwen's process-wide CMM sentry does not count the later-loaded
    // SenseVoice allocation as a Qwen leak during teardown.
    asr_.Close();
    llm_.Close();
    streaming_tts_.Close();
    hojo_.Close();
  }
 private:
  void Loop() {
    Segment s;
    while (jobs_.Pop(&s)) {
      const std::string stamp = TimeStamp(s.wall_start) + "_" + TimeStamp(s.wall_end);
      const fs::path wav = fs::path(c_.output.temp_dir) / (stamp + ".wav");
      if (!WriteWav(wav, s.samples, kRateOut)) {
        std::cerr << "[save] WAV failed: " << wav << "\n";
        RemoveWav(wav);
        continue;
      }
      std::cerr << "[save] WAV saved: " << wav << " (" << s.samples.size() / static_cast<double>(kRateOut) << "s)\n";
      if (!WriteJoinPoints(wav, s.join_points, kRateOut))
        std::cerr << "[save] join-point file failed: " << wav << ".joins.txt\n";
      fs::create_directories(fs::path(c_.output.text_file).parent_path());
      std::ofstream txt(c_.output.text_file, std::ios::app);
      if (s.parts.empty()) {
        auto timing = s.timing;
        const std::string text = Transcribe(wav, timing);
        txt << "[" << TimeStamp(s.wall_start) << " --> " << TimeStamp(s.wall_end) << "] " << text << "\n";
        llm_.ProcessAsrResult(text, timing);
      } else {
        // CampPlus parts are ASR-only slices.  The original VAD WAV below is
        // still the sole input to MP3 encoding, so speaker labeling cannot
        // change the established audio archival behavior.
        for (std::size_t i = 0; i < s.parts.size(); ++i) {
          const auto& part = s.parts[i];
          const std::size_t begin = std::min(part.begin, s.samples.size());
          const std::size_t end = std::min(std::max(part.end, begin), s.samples.size());
          if (end <= begin) continue;
          std::vector<int16_t> pcm(s.samples.begin() + begin, s.samples.begin() + end);
          const auto part_start = s.wall_start + std::chrono::milliseconds(static_cast<int64_t>(begin) * 1000 / kRateOut);
          const fs::path part_wav = fs::path(c_.output.temp_dir) / (stamp + "." + std::to_string(i) + ".wav");
          if (!WriteWav(part_wav, pcm, kRateOut)) continue;
          auto timing = s.timing;
          const std::string text = Transcribe(part_wav, timing);
          txt << part.speaker_id << "@" << SpeakerTimeStamp(part_start)
              << " " << text << "\n";
          llm_.ProcessAsrResult(text, timing);
          RemoveWav(part_wav);
        }
      }
      if (encoder_.empty()) {
        std::cerr << "[save] transcript saved; MP3 skipped because no encoder is available\n";
        RemoveWav(wav);
        continue;
      }
      const fs::path mp3 = fs::path(c_.output.mp3_dir) / (stamp + ".mp3");
      std::string cmd;
      if (encoder_kind_ == EncoderKind::kLame) {
        cmd = ShellQuote(encoder_) + " --silent " + ShellQuote(wav.string()) + " " + ShellQuote(mp3.string());
      } else {
        cmd = ShellQuote(encoder_) + " -y -loglevel error -i " + ShellQuote(wav.string()) + " -codec:a libmp3lame " + ShellQuote(mp3.string());
      }
      const int status = std::system(cmd.c_str());
      if (status != 0) {
        std::cerr << "[mp3] encoder failed status=" << status << ", WAV retained: " << wav << "\n";
        std::error_code ec;
        fs::remove(mp3, ec);
      } else if (fs::is_regular_file(mp3)) {
        std::cerr << "[save] MP3 saved: " << mp3 << "\n";
        RemoveWav(wav);
      } else {
        std::cerr << "[mp3] encoder returned success but file is missing: " << mp3 << "\n";
      }
    }
  }
  std::string Transcribe(const fs::path& wav, playback_latency::Timing& timing) {
    auto lease = npu2_arbiter_->Acquire();
    timing.asr_begin = playback_latency::NowNs();
    auto result = asr_.Transcribe(wav);
    timing.asr_end = playback_latency::NowNs();
    return result;
  }
  static void RemoveWav(const fs::path& wav) {
    std::error_code ec;
    if (fs::remove(wav, ec)) {
      std::cerr << "[save] temporary WAV removed: " << wav << "\n";
    } else if (ec) {
      std::cerr << "[save] failed to remove temporary WAV " << wav << ": "
                << ec.message() << "\n";
    }
  }
  enum class EncoderKind { kNone, kLame, kFfmpeg };
  apm_example::AppConfig c_;
  NpuPartitionLock* npu2_arbiter_;
  HojoTtsWorker hojo_;
  StreamingTtsWorker streaming_tts_;
  SenseVoiceRunner asr_;
  LlmWorker llm_;
  BlockingQueue<Segment> jobs_;
  std::thread thread_;
  std::string encoder_;
  EncoderKind encoder_kind_ = EncoderKind::kNone;
  bool closed_ = false;
  uint64_t segment_id_ = 0;
};

struct Child { pid_t pid = -1; int in = -1, out = -1, latency = -1; };

bool ReadAll(int fd, void* data, size_t n) { char* p = static_cast<char*>(data); while (n && !g_stop.load()) { const ssize_t r = read(fd, p, n); if (r <= 0) return false; p += r; n -= r; } return n == 0; }
bool WriteAll(int fd, const void* data, size_t n) { const char* p = static_cast<const char*>(data); while (n && !g_stop.load()) { const ssize_t w = write(fd, p, n); if (w <= 0) return false; p += w; n -= w; } return n == 0; }

bool UsesPlayback(const apm_example::AppConfig& config) {
  return config.runtime.playback_enabled &&
      (config.fastenhance.monitor_enabled || config.EnabledTtsCount());
}

Child StartApm(const apm_example::AppConfig& c, const std::string& config_path) {
  int in[2], out[2];
  if (pipe2(in, O_CLOEXEC) != 0) throw std::runtime_error("APM input pipe failed");
  if (pipe2(out, O_CLOEXEC) != 0) {
    close(in[0]);
    close(in[1]);
    throw std::runtime_error("APM output pipe failed");
  }
  const bool playback = UsesPlayback(c);
  if (playback) {
    // A single pipe page holds about 43 ms of mono PCM at 48 kHz.
    (void)fcntl(in[1], F_SETPIPE_SZ, 4096);
  }
  int latency[2] = {-1, -1};
  std::string latency_env;
  std::vector<char*> child_env;
  if (playback && c.EnabledTtsCount()) {
    if (pipe2(latency, O_CLOEXEC | O_NONBLOCK) == 0) {
      latency_env = std::string(playback_latency::kFdEnv) + '=';
      for (char** env = environ; *env; ++env)
        if (std::strncmp(*env, latency_env.c_str(), latency_env.size()) != 0) child_env.push_back(*env);
      latency_env += std::to_string(latency[0]);
      child_env.push_back(latency_env.data());
      child_env.push_back(nullptr);
    } else {
      std::cerr << "[latency] cannot create ALSA timing pipe\n";
    }
  }
  Child child;
  child.pid = fork();
  if (child.pid == 0) {
    if (dup2(in[0], STDIN_FILENO) < 0 || dup2(out[1], STDOUT_FILENO) < 0)
      _exit(126);
    if (latency[0] >= 0 && fcntl(latency[0], F_SETFD, 0) == 0) {
      const char* args[] = {c.runtime.apm_binary.c_str(), "--stdout", "--monitor-stdin",
                           config_path.c_str(), nullptr};
      execve(args[0], const_cast<char* const*>(args), child_env.data());
      _exit(127);
    }
    if (playback)
      execl(c.runtime.apm_binary.c_str(), c.runtime.apm_binary.c_str(),
            "--stdout", "--monitor-stdin", config_path.c_str(), static_cast<char*>(nullptr));
    else
      execl(c.runtime.apm_binary.c_str(), c.runtime.apm_binary.c_str(),
            "--stdout", config_path.c_str(), static_cast<char*>(nullptr));
    _exit(127);
  }
  close(in[0]);
  close(out[1]);
  if (latency[0] >= 0) close(latency[0]);
  if (child.pid < 0) {
    close(in[1]);
    close(out[0]);
    if (latency[1] >= 0) close(latency[1]);
    throw std::runtime_error("APM fork failed");
  }
  child.in = in[1];
  child.out = out[0];
  child.latency = latency[1];
  return child;
}

int StopChild(Child* child) {
  for (int* fd : {&child->in, &child->out}) {
    if (*fd >= 0) close(*fd);
    *fd = -1;
  }
  int status = 0;
  if (child->pid > 0) {
    kill(child->pid, SIGTERM);
    if (waitpid(child->pid, &status, 0) < 0) status = -1;
    child->pid = -1;
  }
  return status;
}

class Pipeline {
 public:
  Pipeline(apm_example::AppConfig c, std::string config_path)
      : config_(std::move(c)), config_path_(std::move(config_path)),
        npu1_arbiter_(config_.LittleLock()),
        npu2_arbiter_(config_.llm.npu_lock_file),
        playback_mixer_(),
        results_(config_, &npu2_arbiter_,
                 UsesPlayback(config_) ? TtsPlayback(
                     [this](std::vector<int16_t> samples, const ReplyTiming& timing) {
                       playback_mixer_.AppendTts(std::move(samples), timing);
                     }) : TtsPlayback{}, &playback_mixer_, &npu1_arbiter_),
        enhancer_(config_), vad_(config_),
        accumulator_(config_, &npu1_arbiter_,
                     [this](Segment s) { results_.Submit(std::move(s)); }),
        vad_jobs_(std::max<size_t>(
            4, config_.vad.input_buffer_ms / std::max(1, config_.vad.hop_ms))),
        monitor_queue_(monitor_queue_capacity(config_)) {
#ifdef KWS_AVAILABLE
    if (config_.kws.enabled) {
      const fs::path output(config_.kws.output_file);
      if (!output.parent_path().empty()) fs::create_directories(output.parent_path());
      std::ofstream(output, std::ios::trunc);
      kws_runtime_ = std::make_unique<kws::Runtime>(config_.kws);
      kws_jobs_ = std::make_unique<BlockingQueue<std::vector<int16_t>>>(
          std::max<size_t>(1, config_.kws.input_buffer_ms / 10));
      kws_thread_ = std::thread([this] { KwsLoop(); });
    }
#else
    if (config_.kws.enabled)
      throw std::runtime_error(
          "KWS is enabled but audio-pipeline was built without ONNX Runtime");
#endif
    vad_thread_ = std::thread([this] { VadLoop(); });
  }
  void Run() {
    child_ = StartApm(config_, config_path_);
    std::thread monitor;
    if (UsesPlayback(config_))
      monitor = std::thread([this, fd = child_.in, latency_fd = child_.latency] {
        MonitorLoop(fd, latency_fd);
        if (latency_fd >= 0) close(latency_fd);
      });
    try {
      std::vector<int16_t> raw(kRateIn / 100);
      while (!g_stop.load() && ReadAll(child_.out, raw.data(), raw.size() * sizeof(int16_t)))
        Process(raw);
      Close(g_stop.load());
    } catch (...) {
      monitor_queue_.Close();
      StopChild(&child_);
      if (monitor.joinable()) monitor.join();
      throw;
    }
    monitor_queue_.Close();
    if (g_stop.load()) {
      StopChild(&child_);
      if (monitor.joinable()) monitor.join();
      return;
    }
    if (monitor.joinable()) monitor.join();
    close(child_.in);
    close(child_.out);
    int status = 0;
    pid_t waited;
    do { waited = waitpid(child_.pid, &status, 0); } while (waited < 0 && errno == EINTR);
    child_ = {};
    if (waited < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0)
      throw std::runtime_error("APM input process exited with an error");
  }
  void Close(bool abort = false) {
    if (closed_) return;
    closed_ = true;
    if (!abort) {
      if (!enhance_remainder_.empty()) {
        const size_t n = enhance_remainder_.size();
        enhance_remainder_.resize(kEnhanceHop, 0);
        std::vector<int16_t> tail = enhance_remainder_;
        enhance_remainder_.clear();
        Process(tail, false);
        (void)n;
      }
      if (!vad_remainder_.empty()) {
        vad_remainder_.resize(vad_.Hop(), 0);
        if (BatchInput()) vad_jobs_.Push(vad_remainder_);
        else vad_jobs_.TryPush(vad_remainder_);
        vad_remainder_.clear();
      }
    }
#ifdef KWS_AVAILABLE
    if (kws_jobs_) kws_jobs_->Close();
    if (kws_thread_.joinable()) kws_thread_.join();
    if (kws_runtime_) {
      kws_runtime_->Report();
      std::cerr << "[kws] dropped_input_blocks="
                << kws_dropped_blocks_.load() << "\n";
    }
#endif
    vad_jobs_.Close();
    if (vad_thread_.joinable()) vad_thread_.join();
    if (!abort) accumulator_.Flush();
    results_.Close(abort);
    enhancer_.Report();
    vad_.Report();
  }
 private:
  void Process(const std::vector<int16_t>& input, bool feed_kws = true) {
#ifdef KWS_AVAILABLE
    // KWS listens to the post-APM, pre-FastEnhance signal. This copy is
    // strictly non-blocking; an overloaded KWS consumer loses old frames and
    // resets its streaming state while the main audio path keeps running.
    if (feed_kws && kws_jobs_ && !kws_jobs_->TryPush(input)) {
      kws_jobs_->TryDropOldest();
      ++kws_dropped_blocks_;
      kws_discontinuity_.store(true);
      kws_jobs_->TryPush(input);
    }
#endif
    enhance_remainder_.insert(
        enhance_remainder_.end(), input.begin(), input.end());
    while (enhance_remainder_.size() >= kEnhanceHop) {
      std::array<int16_t, kEnhanceHop> hop{};
      std::copy_n(enhance_remainder_.begin(), kEnhanceHop, hop.begin());
      enhance_remainder_.erase(
          enhance_remainder_.begin(), enhance_remainder_.begin() + kEnhanceHop);
      auto output = enhancer_.Process(hop);
      if (config_.fastenhance.monitor_enabled && config_.runtime.playback_enabled) {
        std::vector<int16_t> rendered(output.begin(), output.end());
        if (!monitor_queue_.TryPush(rendered)) {
          monitor_queue_.TryDropOldest();
          monitor_queue_.TryPush(std::move(rendered));
        }
      }
      std::vector<int16_t> enhanced(output.begin(), output.end());
      auto down = decimator_.Process(enhanced);
      vad_remainder_.insert(vad_remainder_.end(), down.begin(), down.end());
      while (vad_remainder_.size() >= static_cast<size_t>(vad_.Hop())) {
        std::vector<int16_t> v(
            vad_remainder_.begin(), vad_remainder_.begin() + vad_.Hop());
        vad_remainder_.erase(
            vad_remainder_.begin(), vad_remainder_.begin() + vad_.Hop());
        if (BatchInput()) vad_jobs_.Push(std::move(v));
        else if (!vad_jobs_.TryPush(v)) {
          vad_jobs_.TryDropOldest();
          vad_jobs_.TryPush(std::move(v));
        }
      }
    }
  }
#ifdef KWS_AVAILABLE
  void KwsLoop() {
    // CPU scheduling is deliberately best-effort; NPU arbitration also keeps
    // every waiting FastEnhance call ahead of KWS.
    setpriority(PRIO_PROCESS, 0, 10);
    std::vector<int16_t> samples;
    while (kws_jobs_->Pop(&samples)) {
      try {
        if (kws_discontinuity_.exchange(false)) {
          kws_runtime_->Reset();
          std::cerr << "[kws] input overflow; streaming state reset\n";
        }
        for (const auto& detection : kws_runtime_->Process48k(samples)) {
          std::ostringstream line;
          line << "[" << TimeStamp(WallClock::now()) << "] KWS: "
               << detection.label << " confidence=" << std::fixed
               << std::setprecision(2) << detection.confidence * 100.0f
               << "%";
          std::cerr << "[kws] " << detection.label << " confidence="
                    << std::fixed << std::setprecision(2)
                    << detection.confidence * 100.0f << "%\n";
          std::ofstream output(config_.kws.output_file, std::ios::app);
          if (output) output << line.str() << "\n";
        }
      } catch (const std::exception& error) {
        std::cerr << "[kws] worker stopped: " << error.what() << "\n";
        break;
      }
    }
  }
#endif
  void VadLoop() { std::vector<int16_t> hop; while (vad_jobs_.Pop(&hop)) { bool voiced = true; try { voiced = vad_.Process(hop); } catch (const std::exception& e) { std::cerr << "[ten-vad] " << e.what() << "\n"; } accumulator_.Push(hop, voiced); } }
  void MonitorLoop(int fd, int latency_fd) {
    constexpr auto period = std::chrono::nanoseconds(kEnhanceHop * 1000000000LL / kRateIn);
    auto next_hop = Clock::now();
    std::vector<int16_t> hop;
    std::vector<playback_latency::Marker> marks;
    uint64_t sent_frames = 0;
    while (!g_stop.load()) {
      // Pace playback independently of the capture hops. After a late tick,
      // resume at the current time instead of queuing a burst of old ticks.
      std::this_thread::sleep_until(next_hop);
      const auto now = Clock::now();
      if (now - next_hop >= period) next_hop = now;
      next_hop += period;
      bool drained = false;
      if (!monitor_queue_.TryPop(&hop, &drained)) {
        if (drained && playback_mixer_.PendingFrames() == 0) break;
        hop.assign(kEnhanceHop, 0);
      }
      marks.clear();
      playback_mixer_.Mix(&hop, config_.fastenhance.monitor_enabled, latency_fd >= 0 ? &marks : nullptr);
      for (auto& mark : marks) {
        mark.offset += sent_frames;
        mark.timing.monitor_send = playback_latency::NowNs();
        ssize_t n;
        do { n = write(latency_fd, &mark, sizeof(mark)); } while (n < 0 && errno == EINTR);
        if (n != sizeof(mark)) std::cerr << "[latency] dropped playback marker reply=" << mark.timing.reply_id << '\n';
      }
      if (!WriteAll(fd, hop.data(), hop.size() * sizeof(int16_t))) break;
      sent_frames += hop.size();
    }
  }
  bool BatchInput() const { return config_.runtime.input == "file" && config_.runtime.file_input_mode == "batch"; }
  static size_t monitor_queue_capacity(const apm_example::AppConfig& c) {
    constexpr int kMonitorBufferMs = 40;
    const auto ms = std::min(c.buffers.application_buffer_ms, kMonitorBufferMs);
    return std::max<size_t>(2, static_cast<size_t>(ms) * kRateIn / 1000 / kEnhanceHop);
  }
  apm_example::AppConfig config_; std::string config_path_; NpuPartitionLock npu1_arbiter_, npu2_arbiter_; PlaybackMixer playback_mixer_; ResultWorker results_; FastEnhance enhancer_; TenVad vad_; Decimator decimator_; Accumulator accumulator_; BlockingQueue<std::vector<int16_t>> vad_jobs_; BlockingQueue<std::vector<int16_t>> monitor_queue_; std::thread vad_thread_;
#ifdef KWS_AVAILABLE
  std::unique_ptr<kws::Runtime> kws_runtime_;
  std::unique_ptr<BlockingQueue<std::vector<int16_t>>> kws_jobs_;
  std::thread kws_thread_;
  std::atomic<bool> kws_discontinuity_{false};
  std::atomic<std::uint64_t> kws_dropped_blocks_{0};
#endif
  std::vector<int16_t> enhance_remainder_, vad_remainder_; Child child_; bool closed_ = false;
};

}  // namespace

int main(int argc, char** argv) {
  std::string config_path = "config/sdk-config.yaml";
  for (int i = 1; i < argc; ++i) { std::string arg = argv[i]; if (arg == "--config" && i + 1 < argc) config_path = argv[++i]; else { std::cerr << "Usage: " << argv[0] << " [--config PATH]\n"; return 2; } }
  apm_example::AppConfig config; std::string error; if (!apm_example::LoadAppConfig(config_path, &config, &error)) { std::cerr << "Configuration error: " << error << "\n"; return 1; }
  if (config.runtime.input == "file") { std::error_code ec; if (!fs::is_regular_file(config.runtime.input_wav, ec)) { std::cerr << "Configuration error: input WAV does not exist or is not a regular file: " << config.runtime.input_wav << "\n"; return 1; } }
  std::signal(SIGINT, HandleSignal); std::signal(SIGTERM, HandleSignal);
  std::signal(SIGPIPE, SIG_IGN);
  try { Pipeline pipeline(std::move(config), config_path); pipeline.Run(); } catch (const std::exception& e) { std::cerr << "audio-pipeline: " << e.what() << "\n"; return 1; }
  return 0;
}
