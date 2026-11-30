#define main audio_pipeline_main
#include "../../audio_pipeline.cpp"
#undef main

#include <cassert>

void CheckNormalization(const m5tts::TextNormalizer& normalizer) {
  struct Case { const char* language; const char* input; const char* spoken; };
  for (const Case& item : {
      Case{"[zh]", "价格12.50 元，占比12.5%，编号00128。",
           "价格十二点五零元，占比百分之十二点五，编号零零一二八。"},
      Case{"", "12.50元。日期2026年11月27日。",
           "十二点五零元。日期二零二六年十一月二十七日。"},
      Case{"[zh]", "读数12.5，折扣12.5 %，现价￥ 12.50。",
           "读数十二点五，折扣百分之十二点五，现价十二点五零元。"},
      Case{"[zh]", "升级到v2.1，满额１２．５％。",
           "升级到v二点一，满额百分之十二点五。"},
      Case{"[zh]", "访问https://example.com/a?x=1.2&y=3。",
           "访问h t t p s冒号斜杠斜杠example点com斜杠a问号x等号一点二和y等号三。"},
      Case{"[zh]", "访问www.example.cn。邮箱dev@example.com。",
           "访问w w w点example点cn。邮箱dev艾特example点com。"},
      Case{"[en]", "Pay $ 12.50 or save 12.5 %. Open example.dev/a?x=3 now.",
           "Pay twelve point five dollars or save twelve point five percent. "
           "Open example dot dev slash a question mark x equals three now."},
      Case{"[zh]", "<think>别把123读出来</think>你好！", "你好！"},
    }) {
    m5tts::StreamingTextNormalization whole(normalizer, item.language);
    assert(whole.Feed(item.input, true) == item.spoken);
    m5tts::StreamingTextNormalization bytewise(normalizer, item.language);
    std::string spoken;
    for (const char c : std::string_view(item.input))
      spoken += bytewise.Feed(std::string_view(&c, 1), false);
    spoken += bytewise.Feed("", true);
    assert(spoken == item.spoken);
  }
  m5tts::StreamingTextNormalization stream(normalizer, "[zh]");
  assert(stream.Feed("你好。价格12.", false) == "你好。价格");
  assert(stream.Feed("50元。", false) == "十二点五零元。");
  assert(stream.Feed("网址example.", false) == "网址");
  assert(stream.Feed("com？", false) == "example点com？");
}

int main(int argc, char** argv) {
  assert(argc == 5 || argc == 7);
  if (argc == 7) {
    const m5tts::TextNormalizer normalizer(argv[5], argv[6]);
    CheckNormalization(normalizer);
  }
  std::signal(SIGPIPE, SIG_IGN);
  {
    PlaybackMixer mixer;
    auto first = std::make_shared<playback_latency::Timing>();
    first->reply_id = 1;
    auto second = std::make_shared<playback_latency::Timing>();
    second->reply_id = 2;
    mixer.AppendTts({0, 184}, first);
    mixer.AppendTts({0, -185}, first);
    mixer.AppendTts({185}, first);
    mixer.AppendTts({186}, second);
    std::vector<playback_latency::Marker> marks;
    std::vector<int16_t> hop(3, 1000);
    mixer.Mix(&hop, true, &marks);
    assert(marks.empty());
    mixer.Mix(&hop, false, &marks);
    assert((hop == std::vector<int16_t>{-185, 185, 186}));
    assert(marks.size() == 2);
    assert(marks[0].offset == 0 && marks[0].timing.reply_id == 1);
    assert(marks[1].offset == 2 && marks[1].timing.reply_id == 2);
  }
  const fs::path root(argv[1]);
  apm_example::AppConfig defaults;
  std::string error;
  assert(apm_example::LoadAppConfig(argv[4], &defaults, &error));
  assert(defaults.m5_tts.enabled && !defaults.hojo_tts.enabled);
  assert(defaults.m5_tts.max_frames == 250);
  assert(defaults.m5_tts.text_normalization);
  const auto lock = root / "lock";
  const auto alias = root / "lock-alias";
  std::ofstream(lock.string()).close();
  fs::create_hard_link(lock, alias);
  defaults.m5_tts.npu_lock_file = lock.string();
  defaults.llm.npu_lock_file = alias.string();
  assert(!apm_example::ValidateAppConfig(defaults, &error));
  assert(error.find("different files") != std::string::npos);

  apm_example::AppConfig c;
  c.m5_tts.enabled = true;
  c.m5_tts.runner = argv[2];
  c.m5_tts.prompt_wav = (root / "reference.wav").string();
  c.m5_tts.output_dir = (root / "outputs").string();
  c.m5_tts.playback_gain = 2;
  c.m5_tts.keep_wav = false;
  std::ofstream(c.m5_tts.prompt_wav).close();
  const fs::path latest = fs::path(c.m5_tts.output_dir) / "latest.wav";
  std::vector<std::vector<int16_t>> blocks;
  StreamingTtsWorker worker(c.m5_tts, [&](std::vector<int16_t> pcm, const ReplyTiming&) {
    if (blocks.empty()) {
      assert(!fs::exists(latest));
      std::ofstream(root / "playing").close();
    }
    blocks.push_back(std::move(pcm));
  });

  worker.Begin("");
  worker.Token("[en]Hello <think>ignore me</think> there.");
  worker.Finish("[en]Hello <think>ignore me</think> there.", true, Clock::now());
  worker.Close();
  assert((blocks == std::vector<std::vector<int16_t>>{{2000, 2000, 4000, 6000}, {2000, -2000}}));
  assert(fs::file_size(latest) == 44 + 3 * sizeof(int16_t));
  std::ifstream wav(latest, std::ios::binary);
  wav.seekg(44);
  int16_t saved[3];
  assert(wav.read(reinterpret_cast<char*>(saved), sizeof(saved)));
  assert(saved[0] == 1000 && saved[1] == 3000 && saved[2] == -1000);

  // Run the normal pipeline with finite capture. The M5 fixture withholds
  // completion until the fake APM child sees the first non-silent audio.
  const fs::path eof = root / "capture-eof";
  fs::create_directory(eof);
  c.m5_tts.prompt_wav = (eof / "reference.wav").string();
  c.m5_tts.output_dir = (eof / "tts").string();
  std::ofstream(c.m5_tts.prompt_wav).close();
  if (argc == 7) {
    c.m5_tts.text_normalization = true;
    c.m5_tts.normalizer_library = argv[5];
    c.m5_tts.normalizer_model_dir = argv[6];
    std::ofstream(eof / "wetext-enabled").close();
  }
  c.fastenhance.enabled = false;
  c.fastenhance.monitor_enabled = false;
  c.kws.enabled = false;
  c.vad.enabled = false;
  c.asr.enabled = true;
  c.asr.library = argv[3];
  c.llm.enabled = true;
  c.llm.runner = argv[2];
  c.llm.model_path = eof.string();
  c.llm.stream_tokens = false;
  c.llm.output_file = (eof / "llm.txt").string();
  c.llm.npu_lock_file = (eof / "npu.lock").string();
  c.m5_tts.npu_lock_file = (eof / "little.lock").string();
  c.output.temp_dir = (eof / "segments").string();
  c.output.text_file = (eof / "transcript.txt").string();
  c.output.mp3_dir = (eof / "mp3").string();
  c.runtime.input = "file";
  c.runtime.file_input_mode = "batch";
  c.runtime.apm_binary = argv[2];
  c.runtime.playback_enabled = true;
  Pipeline pipeline(c, (eof / "config.yaml").string());
  pipeline.Run();
  if (argc == 7) {
    std::ifstream reply(eof / "llm.txt");
    const std::string raw((std::istreambuf_iterator<char>(reply)), {});
    assert(raw.find("占比12.5%的详情见example.com。") != std::string::npos);
  }
  assert(fs::is_regular_file(eof / "tts/latest.wav"));
  assert(fs::is_regular_file(eof / "received_pcm"));
  assert(fs::file_size(eof / "playback.pcm") > 0);
  std::ifstream status(eof / "tts/stream-status.json");
  std::string snapshot;
  std::getline(status, snapshot);
  assert(snapshot.find("\"phase\":\"stopped\"") != std::string::npos);
  assert(snapshot.find("\"first_pcm_ms\":null") == std::string::npos);
  assert(snapshot.find("\"synthesis_started_before_qwen_finished\":true") != std::string::npos);
}
