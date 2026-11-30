#pragma once

#include <chrono>
#include <cstdint>

namespace playback_latency {

inline constexpr char kFdEnv[] = "AX_AUDIO_PLAYBACK_LATENCY_FD";

inline int64_t NowNs() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
}

struct Timing {
  uint64_t segment_id = 0;
  uint64_t reply_id = 0;
  int64_t vad_submit = 0;
  int64_t asr_begin = 0;
  int64_t asr_end = 0;
  int64_t qwen_begin = 0;
  int64_t qwen_first_token = 0;
  int64_t tts_begin = 0;
  int64_t first_pcm = 0;
  int64_t monitor_send = 0;
};

// The side pipe counts mono frames written to monitor stdin. The ALSA
// backend converts the offset to interleaved samples for each queue.
struct Marker {
  uint64_t offset;
  Timing timing;
};

}  // namespace playback_latency
