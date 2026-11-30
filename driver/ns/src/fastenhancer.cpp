#include "fastenhancer.hpp"

#include "../../cpu/ort_model.h"

#include <algorithm>
#include <array>
#include <cmath>

namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr float kCompressionPower = -0.7f;
constexpr float kDecompressionPower = 1.0f / 0.3f - 1.0f;

void fft(float* real, float* imaginary, int size, bool inverse) {
    for (int i = 1, j = 0; i < size; ++i) {
        int bit = size >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            std::swap(real[i], real[j]);
            std::swap(imaginary[i], imaginary[j]);
        }
    }

    for (int length = 2; length <= size; length <<= 1) {
        const double angle = (inverse ? 2.0 : -2.0) * kPi / length;
        const double step_real = std::cos(angle);
        const double step_imaginary = std::sin(angle);
        for (int base = 0; base < size; base += length) {
            double twiddle_real = 1.0;
            double twiddle_imaginary = 0.0;
            for (int offset = 0; offset < length / 2; ++offset) {
                const int even = base + offset;
                const int odd = even + length / 2;
                const float odd_real = static_cast<float>(
                    twiddle_real * real[odd] - twiddle_imaginary * imaginary[odd]);
                const float odd_imaginary = static_cast<float>(
                    twiddle_real * imaginary[odd] + twiddle_imaginary * real[odd]);
                real[odd] = real[even] - odd_real;
                imaginary[odd] = imaginary[even] - odd_imaginary;
                real[even] += odd_real;
                imaginary[even] += odd_imaginary;
                const double next_real =
                    twiddle_real * step_real - twiddle_imaginary * step_imaginary;
                twiddle_imaginary =
                    twiddle_real * step_imaginary + twiddle_imaginary * step_real;
                twiddle_real = next_real;
            }
        }
    }

    if (inverse) {
        for (int i = 0; i < size; ++i) {
            real[i] /= size;
            imaginary[i] /= size;
        }
    }
}

}  // namespace

FastEnhancer::FastEnhancer() {
    for (int i = 0; i < kNfft; ++i) {
        const float window = static_cast<float>(
            0.5 - 0.5 * std::cos(2.0 * kPi * static_cast<double>(i) / kNfft));
        window_[i] = window;
    }
    for (int i = 0; i < kNfft; ++i) {
        const float shifted = window_[(i + kHop) % kNfft];
        const float normalization = window_[i] * window_[i] + shifted * shifted;
        inverse_window_[i] = normalization > 0.0f ? window_[i] / normalization : 0.0f;
    }
}

FastEnhancer::~FastEnhancer() {
    shutdown();
}

bool FastEnhancer::fail(const std::string& message) {
    last_error_ = message;
    return false;
}

void FastEnhancer::shutdown() {
    model_.reset();
}

bool FastEnhancer::load(const std::string& model_path) {
    shutdown();
    last_error_.clear();
    try {
        auto model = std::make_unique<cpu_inference::FloatModel>(model_path);
        if (model->InputSize("comp_spec") != kModelBins * 2 ||
            model->OutputSize("mask") != kModelBins * 2 ||
            model->InputSize("cache_in_0") != kGruElements ||
            model->InputSize("cache_in_1") != kGruElements ||
            model->OutputSize("cache_out_0") != kGruElements ||
            model->OutputSize("cache_out_1") != kGruElements)
            return fail("model I/O does not match the 48 kHz FastEnhance ABI");
        model_ = std::move(model);
    } catch (const std::exception& error) {
        return fail(error.what());
    }

    stft_cache_.fill(0.0f);
    istft_cache_.fill(0.0f);
    gru_cache_0_.fill(0.0f);
    gru_cache_1_.fill(0.0f);
    return true;
}

void FastEnhancer::stft(const float* input, float* spectrum) {
    std::array<float, kNfft> real{};
    std::array<float, kNfft> imaginary{};
    std::copy(stft_cache_.begin(), stft_cache_.end(), real.begin());
    std::copy_n(input, kHop, real.begin() + kCacheLength);
    std::copy_n(input, kHop, stft_cache_.begin());
    for (int i = 0; i < kNfft; ++i) real[i] *= window_[i];
    fft(real.data(), imaginary.data(), kNfft, false);
    for (int bin = 0; bin < kFrequencyBins; ++bin) {
        spectrum[bin * 2] = real[bin];
        spectrum[bin * 2 + 1] = imaginary[bin];
    }
}

void FastEnhancer::istft(const float* spectrum, float* output) {
    std::array<float, kNfft> real{};
    std::array<float, kNfft> imaginary{};
    for (int bin = 0; bin < kFrequencyBins; ++bin) {
        real[bin] = spectrum[bin * 2];
        imaginary[bin] = spectrum[bin * 2 + 1];
    }
    for (int bin = 1; bin < kNfft / 2; ++bin) {
        real[kNfft - bin] = real[bin];
        imaginary[kNfft - bin] = -imaginary[bin];
    }
    fft(real.data(), imaginary.data(), kNfft, true);
    for (int i = 0; i < kNfft; ++i) real[i] *= inverse_window_[i];
    for (int i = 0; i < kCacheLength; ++i) real[i] += istft_cache_[i];
    std::copy_n(real.begin(), kHop, output);
    std::copy_n(real.begin() + kHop, kCacheLength, istft_cache_.begin());
}

bool FastEnhancer::run_core(const float* compressed_spectrum, float* mask) {
    try {
        model_->SetInput("comp_spec", compressed_spectrum, kModelBins * 2);
        model_->SetInput("cache_in_0", gru_cache_0_.data(), gru_cache_0_.size());
        model_->SetInput("cache_in_1", gru_cache_1_.data(), gru_cache_1_.size());
        model_->Run();
        std::copy_n(model_->Output("mask").data(), kModelBins * 2, mask);
        std::copy_n(model_->Output("cache_out_0").data(), kGruElements, gru_cache_0_.begin());
        std::copy_n(model_->Output("cache_out_1").data(), kGruElements, gru_cache_1_.begin());
        return true;
    } catch (const std::exception& error) {
        return fail(error.what());
    }
}

bool FastEnhancer::process(const float* input, float* output) {
    if (!model_) return fail("model is not loaded");

    std::array<float, kFrequencyBins * 2> spectrum{};
    std::array<float, kModelBins * 2> compressed{};
    std::array<float, kModelBins * 2> mask{};
    std::array<float, kFrequencyBins * 2> enhanced{};
    stft(input, spectrum.data());

    for (int bin = 0; bin < kModelBins; ++bin) {
        const float real = spectrum[bin * 2];
        const float imaginary = spectrum[bin * 2 + 1];
        const float magnitude = std::max(std::hypot(real, imaginary), 1.0e-5f);
        const float scale = std::pow(magnitude, kCompressionPower);
        compressed[bin * 2] = real * scale;
        compressed[bin * 2 + 1] = imaginary * scale;
    }
    if (!run_core(compressed.data(), mask.data())) return false;

    for (int bin = 0; bin < kModelBins; ++bin) {
        const float real = compressed[bin * 2];
        const float imaginary = compressed[bin * 2 + 1];
        const float mask_real = mask[bin * 2];
        const float mask_imaginary = mask[bin * 2 + 1];
        const float masked_real = real * mask_real - imaginary * mask_imaginary;
        const float masked_imaginary = real * mask_imaginary + imaginary * mask_real;
        const float magnitude = std::hypot(masked_real, masked_imaginary);
        const float scale = std::pow(magnitude, kDecompressionPower);
        enhanced[bin * 2] = masked_real * scale;
        enhanced[bin * 2 + 1] = masked_imaginary * scale;
    }
    enhanced[kModelBins * 2] = 0.0f;
    enhanced[kModelBins * 2 + 1] = 0.0f;
    istft(enhanced.data(), output);
    for (int i = 0; i < kHop; ++i) output[i] = std::clamp(output[i], -1.0f, 1.0f);
    return true;
}
