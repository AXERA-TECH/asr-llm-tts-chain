// Included by audio_pipeline.cpp after the playback and WAV helpers.
class StreamingTtsWorker {
 public:
  StreamingTtsWorker(const apm_example::AppConfig::M5Tts& config, TtsPlayback playback)
      : config_(config), playback_(std::move(playback)) {
    if (!config_.enabled) return;
    const auto executable = FindExecutable(config_.runner);
    if (executable.empty())
      throw std::runtime_error(std::string("M5-TTS worker is not executable: ") + config_.runner);
    if (!fs::is_regular_file(config_.prompt_wav))
      throw std::runtime_error(std::string("M5-TTS reference audio is missing: ") + config_.prompt_wav);
    if (config_.text_normalization) {
      normalizer_.emplace(config_.normalizer_library, config_.normalizer_model_dir);
      std::cout << "[m5] WeTextProcessing text normalization ready\n";
    }
    fs::create_directories(config_.output_dir);
    Start(executable);
    PublishStatus("ready");
    thread_ = std::thread([this] { Run(); });
  }

  ~StreamingTtsWorker() { Close(); }

  void Begin(const std::string& prefix, const ReplyTiming& timing = {}) {
    if (config_.enabled) events_.Push({EventType::Begin, prefix, Clock::now(), timing});
  }

  void Token(const std::string& delta) {
    if (config_.enabled) events_.Push({EventType::Token, delta, {}});
  }

  void Finish(const std::string& text, bool success, Clock::time_point finished) {
    if (config_.enabled)
      events_.Push({success ? EventType::Finish : EventType::Fail, text, finished});
  }

  void Close() {
    events_.Close();
    if (thread_.joinable()) {
      thread_.join();
      PublishStatus("stopped");
    }
    ClosePipes();
  }

 private:
  enum class EventType { Begin, Token, Finish, Fail };
  struct Event {
    EventType type;
    std::string text;
    Clock::time_point time;
    ReplyTiming timing = {};
  };

  class TextStream {
   public:
    explicit TextStream(const std::string& prefix, const m5tts::TextNormalizer* normalizer = nullptr)
        : language(prefix), normalizer_(normalizer) {}
    std::vector<std::string> Feed(std::string text, bool final) {
      if (!splitter_) {
        head_ += text;
        if (head_.size() < 4 && !final) return {};
        if (head_.rfind("[zh]", 0) == 0 || head_.rfind("[en]", 0) == 0) {
          if (language.empty()) language = head_.substr(0, 4);
          head_.erase(0, 4);
        }
        splitter_.emplace(6, 3, language, 48);
        if (normalizer_) normalization_.emplace(*normalizer_, language);
        text = std::move(head_);
      }
      if (normalization_) text = normalization_->Feed(text, final);
      return splitter_->Feed(text, final);
    }

    std::string language;
   private:
    const m5tts::TextNormalizer* normalizer_;
    std::string head_;
    std::optional<m5tts::StreamingTextNormalization> normalization_;
    std::optional<HojoTextChunks> splitter_;
  };

  void Run() {
    Event event;
    while (events_.Pop(&event)) {
      if (g_stop.load()) break;
      try {
        switch (event.type) {
          case EventType::Begin:
            prefix_ = std::move(event.text);
            stream_.emplace(prefix_, normalizer_ ? &*normalizer_ : nullptr);
            started_ = event.time;
            reply_timing_ = std::move(event.timing);
            synthesis_started_.reset();
            first_pcm_.reset();
            qwen_finished_.reset();
            synthesis_failed_ = false;
            raw_.clear();
            submitted_.clear();
            archive_.clear();
            previous_.reset();
            PublishStatus("waiting_text");
            break;
          case EventType::Token:
            raw_ += event.text;
            SpeakChunks(stream_->Feed(std::move(event.text), false), stream_->language);
            break;
          case EventType::Finish:
            qwen_finished_ = event.time;
            Complete(std::move(event.text));
            PublishStatus(synthesis_failed_ ? "failed" : "complete");
            break;
          case EventType::Fail:
            PublishStatus("failed");
            if (!archive_.empty())
              std::cerr << "[m5] Qwen failed after beginning playback\n";
            break;
        }
      } catch (const std::exception& error) {
        synthesis_failed_ = true;
        PublishStatus("failed");
        std::cerr << "[m5] " << error.what() << "\n";
      }
    }
  }

  void Complete(std::string final_text) {
    if (raw_ == final_text) {
      SpeakChunks(stream_->Feed("", true), stream_->language);
    } else {
      TextStream final_stream(prefix_, normalizer_ ? &*normalizer_ : nullptr);
      auto chunks = final_stream.Feed(std::move(final_text), true);
      if (chunks.size() >= submitted_.size() &&
          std::equal(submitted_.begin(), submitted_.end(), chunks.begin())) {
        chunks.erase(chunks.begin(), chunks.begin() + submitted_.size());
        SpeakChunks(chunks, final_stream.language);
      } else {
        std::cerr << "[m5] final text revised an already submitted speech segment; "
                     "remaining audio for this reply was skipped\n";
      }
    }
    if (!archive_.empty()) SaveWav(archive_);
  }

  void SpeakChunks(const std::vector<std::string>& chunks, const std::string& language) {
    for (const auto& chunk : chunks) {
      if (pid_ <= 0 || g_stop.load()) return;
      const auto before = archive_.size();
      SpeakChunk(language, chunk);
      if (archive_.size() != before) submitted_.push_back(chunk);
    }
  }

  void SpeakChunk(std::string language, std::string text) {
    if (language.empty()) {
      for (std::size_t offset = 0; offset < text.size();) {
        if (text_utils::IsChinese(text_utils::Next(text, &offset))) {
          language = "[zh]";
          break;
        }
      }
    }
    text.insert(text.begin(), language == "[zh]" ? 'Z' : 'E');
    if (text.size() > m5tts::kMaxFrameBytes) {
      synthesis_failed_ = true;
      std::cerr << "[m5] synthesis request exceeds the protocol size limit\n";
      return;
    }
    if (!synthesis_started_) {
      synthesis_started_ = Clock::now();
      if (reply_timing_) reply_timing_->tts_begin = playback_latency::NowNs();
    }
    if (!m5tts::WriteFrame(input_, 'S', text.data(), text.size())) {
      Disconnect();
      return;
    }
    PublishStatus("synthesizing");

    std::string payload;
    char type;
    bool first_in_chunk = true;
    while (m5tts::ReadFrame(output_, &type, &payload)) {
      if (type == 'D' && payload.empty()) return;
      if (type == 'E') {
        synthesis_failed_ = true;
        PublishStatus("failed");
        std::cerr << "[m5] " << payload << "\n";
        return;
      }
      if (type != 'P' || payload.empty() || payload.size() % sizeof(int16_t) != 0)
        break;
      const auto* bytes = reinterpret_cast<const unsigned char*>(payload.data());
      std::vector<int16_t> playback;
      if (playback_) playback.reserve(payload.size());
      const bool first = !first_pcm_;
      if (first) {
        first_pcm_ = Clock::now();
        if (reply_timing_) reply_timing_->first_pcm = playback_latency::NowNs();
      }
      for (std::size_t offset = 0; offset < payload.size(); offset += 2) {
        const int16_t sample = static_cast<int16_t>(ReadLe16(bytes + offset));
        archive_.push_back(sample);
        if (playback_) {
          // Keep interpolation continuous across all blocks in this reply.
          const double midpoint = (previous_.value_or(sample) + sample) * 0.5;
          playback.push_back(ApplyGain(midpoint));
          playback.push_back(ApplyGain(sample));
          previous_ = sample;
        }
      }
      if (playback_) playback_(std::move(playback), reply_timing_);
      if (first) {
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            *first_pcm_ - started_).count();
        std::cerr << "[m5] first PCM block received in " << elapsed << " ms\n";
      }
      if (first_in_chunk) {
        first_in_chunk = false;
        PublishStatus("streaming_pcm");
      }
    }
    Disconnect();
  }

  void ClosePipes() {
    if (input_ >= 0) close(input_);
    if (output_ >= 0) close(output_);
    input_ = output_ = -1;
    if (pid_ > 0) {
      while (waitpid(pid_, nullptr, 0) < 0 && errno == EINTR) {}
      pid_ = -1;
    }
  }

  void Start(const std::string& executable) {
    std::vector<std::string> args = {
        executable, "--server", "--model-dir", AbsolutePath(config_.model_path),
        "--assets", AbsolutePath(config_.model_path + "/assets"),
        "--npu-lock-file", AbsolutePath(config_.npu_lock_file),
        "--ref-cache", AbsolutePath(config_.output_dir + "/ref-cache-npu1-v1"),
        "--prompt-wav", AbsolutePath(config_.prompt_wav),
        "--prompt-text", config_.prompt_text,
        "--max-frames", std::to_string(config_.max_frames)};
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);

    int requests[2];
    int responses[2];
    if (pipe2(requests, O_CLOEXEC) != 0)
      throw std::runtime_error("cannot create request pipe for M5-TTS");
    if (pipe2(responses, O_CLOEXEC) != 0) {
      close(requests[0]);
      close(requests[1]);
      throw std::runtime_error("cannot create response pipe for M5-TTS");
    }
    pid_ = fork();
    if (pid_ == 0) {
      if (dup2(requests[0], STDIN_FILENO) < 0 ||
          dup2(responses[1], STDOUT_FILENO) < 0) _exit(126);
      execv(executable.c_str(), argv.data());
      _exit(127);
    }
    close(requests[0]);
    close(responses[1]);
    input_ = requests[1];
    output_ = responses[0];
    char type;
    std::string ready;
    if (pid_ < 0 || !m5tts::ReadFrame(output_, &type, &ready) ||
        type != 'R' || ready != m5tts::kProtocol) {
      ClosePipes();
      throw std::runtime_error("M5-TTS worker failed to start");
    }
    std::cerr << "[m5] resident NPU1 PCM stream is ready\n";
  }

  int16_t ApplyGain(double sample) const {
    return static_cast<int16_t>(std::clamp(
        std::lround(sample * config_.playback_gain), -32768L, 32767L));
  }

  void Disconnect() {
    synthesis_failed_ = true;
    PublishStatus("failed");
    std::cerr << "[m5] worker disconnected or sent an invalid PCM frame\n";
    ClosePipes();
  }

  void PublishStatus(const char* phase) const {
    const fs::path directory(config_.output_dir);
    const fs::path temporary = directory / (".stream-status-" + std::to_string(getpid()) + ".tmp");
    std::ofstream out(temporary);
    const auto write_ms = [&](std::optional<Clock::time_point> point) {
      if (point) out << std::chrono::duration_cast<std::chrono::milliseconds>(*point - started_).count();
      else out << "null";
    };
    out << "{\"phase\":\"" << phase << "\",\"pending_events\":" << events_.Size()
        << ",\"playback_enabled\":" << (playback_ ? "true" : "false")
        << ",\"updated_unix_ms\":" << std::chrono::duration_cast<std::chrono::milliseconds>(
               WallClock::now().time_since_epoch()).count()
        << ",\"synthesis_started_ms\":";
    write_ms(synthesis_started_);
    out << ",\"first_pcm_ms\":";
    write_ms(first_pcm_);
    out << ",\"qwen_finished_ms\":";
    write_ms(qwen_finished_);
    out << ",\"synthesis_started_before_qwen_finished\":";
    if (synthesis_started_ && qwen_finished_)
      out << (*synthesis_started_ < *qwen_finished_ ? "true" : "false");
    else
      out << "null";
    out << "}\n";
    out.close();
    std::error_code error;
    if (out) fs::rename(temporary, directory / "stream-status.json", error);
    if (!out || error) fs::remove(temporary, error);
  }

  void SaveWav(const std::vector<int16_t>& samples) {
    const fs::path directory(config_.output_dir);
    const fs::path latest = directory / "latest.wav";
    const fs::path temporary = directory / (".latest-" + std::to_string(getpid()) + ".tmp");
    std::error_code error;
    if (WriteWav(temporary, samples, m5tts::kPcmRate)) {
      fs::rename(temporary, latest, error);
      if (!error && config_.keep_wav) {
        const auto name = TimeStamp(WallClock::now()) + "-" +
            std::to_string(getpid()) + "-" + std::to_string(++sequence_) + ".wav";
        fs::create_hard_link(latest, directory / name, error);
      }
    } else {
      error = std::make_error_code(std::errc::io_error);
    }
    if (error) {
      std::cerr << "[m5] cannot save WAV: " << error.message() << "\n";
      fs::remove(temporary, error);
    }
  }

  const apm_example::AppConfig::M5Tts config_;
  TtsPlayback playback_;
  ReplyTiming reply_timing_;
  pid_t pid_ = -1;
  int input_ = -1;
  int output_ = -1;
  uint64_t sequence_ = 0;
  BlockingQueue<Event> events_;
  std::thread thread_;
  std::optional<m5tts::TextNormalizer> normalizer_;
  std::optional<TextStream> stream_{std::in_place, ""};
  std::string prefix_, raw_;
  std::vector<std::string> submitted_;
  std::vector<int16_t> archive_;
  std::optional<int16_t> previous_;
  Clock::time_point started_;
  std::optional<Clock::time_point> synthesis_started_, first_pcm_, qwen_finished_;
  bool synthesis_failed_ = false;

};
