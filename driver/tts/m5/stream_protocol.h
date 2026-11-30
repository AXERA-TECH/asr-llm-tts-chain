#pragma once

#include <array>
#include <cerrno>
#include <cstdint>
#include <string>
#include <unistd.h>

namespace m5tts {
constexpr char kProtocol[] = "M5_PCM_V1";
constexpr int kPcmRate = 24000;
constexpr uint32_t kMaxFrameBytes = 256 * 1024;

inline bool ReadAll(int fd, void* data, size_t size) {
  auto* bytes = static_cast<char*>(data);
  while (size > 0) {
    const ssize_t count = read(fd, bytes, size);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) return false;
    bytes += count;
    size -= count;
  }
  return true;
}

inline bool WriteAll(int fd, const void* data, size_t size) {
  auto* bytes = static_cast<const char*>(data);
  while (size > 0) {
    const ssize_t count = write(fd, bytes, size);
    if (count < 0 && errno == EINTR) continue;
    if (count <= 0) return false;
    bytes += count;
    size -= count;
  }
  return true;
}

// Type byte, little-endian uint32 payload length, then the payload.
inline bool WriteFrame(int fd, char type, const void* data, uint32_t size) {
  if (size > kMaxFrameBytes) return false;
  const std::array<uint8_t, 5> header = {
      static_cast<uint8_t>(type), static_cast<uint8_t>(size),
      static_cast<uint8_t>(size >> 8), static_cast<uint8_t>(size >> 16),
      static_cast<uint8_t>(size >> 24)};
  return WriteAll(fd, header.data(), header.size()) && WriteAll(fd, data, size);
}

inline bool ReadFrame(int fd, char* type, std::string* payload) {
  std::array<uint8_t, 5> header{};
  if (!ReadAll(fd, header.data(), header.size())) return false;
  const uint32_t size = uint32_t(header[1]) | (uint32_t(header[2]) << 8) |
                        (uint32_t(header[3]) << 16) | (uint32_t(header[4]) << 24);
  if (size > kMaxFrameBytes) return false;
  *type = static_cast<char>(header[0]);
  payload->resize(size);
  return ReadAll(fd, payload->data(), size);
}
}  // namespace m5tts
