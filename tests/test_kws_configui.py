from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import yaml


ROOT = Path(__file__).resolve().parents[1]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class KwsConfigUiTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config_ui = load_module(
            "test_sdk_config_ui", ROOT / "framework/configui/sdk-config-ui.py"
        )
        cls.runtime_ui = load_module(
            "test_runtime_ui", ROOT / "framework/configui/runtime-ui.py"
        )

    def test_kws_form_round_trip_keeps_other_sections(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "sdk-config.yaml"
            shutil.copy(ROOT / "config/sdk-config.yaml", target)
            original = self.config_ui._read(str(target))
            values = list(self.config_ui._controls_from_config(original))
            self.assertEqual(len(values), 98)
            values[16:19] = [0.73, 5, 1200]

            app = self.config_ui.build_ui(target)
            try:
                content, _ = app.fns[0].fn(str(target), *values)
            finally:
                app.close()
            saved = yaml.safe_load(content)

            self.assertEqual(
                (saved["kws"]["threshold"], saved["kws"]["stable_frames"],
                 saved["kws"]["cooldown_ms"]),
                (0.73, 5, 1200),
            )
            for section in ("llm", "hojo_tts", "m5_tts", "runtime"):
                self.assertEqual(saved[section], original[section])

    def test_tts_and_filter_controls_round_trip_and_validate(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "sdk-config.yaml"
            shutil.copy(ROOT / "config/sdk-config.yaml", target)
            values = list(self.config_ui._controls_from_config(self.config_ui._read(str(target))))
            values[79:81] = [3, 0.25]
            values[70:73] = ["reference audio.wav", "准确转写。", 160]
            values[81:83] = [str(Path(directory) / "little.lock"), False]
            app = self.config_ui.build_ui(target)
            try:
                content, _ = app.fns[0].fn(str(target), *values)
                saved = yaml.safe_load(content)
                self.assertEqual(saved["llm"]["min_asr_characters"], 3)
                self.assertEqual(saved["llm"]["max_asr_punctuation_ratio"], 0.25)
                self.assertEqual(saved["m5_tts"]["prompt_wav"], "reference audio.wav")
                self.assertEqual(saved["m5_tts"]["prompt_text"], "准确转写。")
                self.assertEqual(saved["m5_tts"]["max_frames"], 160)
                self.assertEqual(saved["m5_tts"]["npu_lock_file"], values[81])
                self.assertFalse(saved["runtime"]["playback_enabled"])
                for index, bad in [(79, -1), (80, 0), (80, float("nan")), (70, ""), (71, ""), (72, 251), (75, -1)]:
                    invalid = values.copy()
                    invalid[index] = bad
                    with self.assertRaises(Exception):
                        app.fns[0].fn(str(target), *invalid)
                self.assertEqual(target.read_text(), content)
                lock = Path(values[81])
                lock.touch()
                alias = lock.with_name("different-name.lock")
                alias.hardlink_to(lock)
                for index, bad, message in (
                    (66, values[81], "不同文件"),
                    (66, f"{lock.parent}/./{lock.name}", "不同文件"),
                    (66, str(alias), "不同文件"),
                    (81, "", "非空"),
                    (34, False, "SenseVoice"),
                    (43, False, "Qwen3"),
                    (83, True, "请选择一个 TTS"),
                ):
                    invalid = values.copy()
                    invalid[index] = bad
                    with self.assertRaisesRegex(Exception, message):
                        app.fns[0].fn(str(target), *invalid)
                    self.assertEqual(target.read_text(), content)
            finally:
                app.close()

    def test_tts_status_active_stopped_stale_and_invalid(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / "queue-status.json"
            status = {"pending_frames": 5, "text_frames": 3, "playback_frames": 2,
                      "threshold": 8, "overflows": 1, "running": True,
                      "updated_unix_ms": time.time() * 1000}
            path.write_text(json.dumps(status))
            self.assertIn("积压子帧：5", self.runtime_ui.read_tts_queue(root))
            self.assertIn("待播放 2", self.runtime_ui.read_tts_queue(root))
            status["running"] = False
            path.write_text(json.dumps(status))
            self.assertIn("已停止", self.runtime_ui.read_tts_queue(root))
            status.update(running=True, updated_unix_ms=0)
            path.write_text(json.dumps(status))
            self.assertIn("已过期", self.runtime_ui.read_tts_queue(root))
            path.write_text("{")
            self.assertIn("暂无", self.runtime_ui.read_tts_queue(root))

    def test_runtime_snapshot_contains_kws(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = yaml.safe_load(
                (ROOT / "config/sdk-config.yaml").read_text()
            )
            paths = {
                "kws": root / "kws.txt",
                "asr": root / "asr.txt",
                "llm": root / "llm.txt",
                "tts": root / "tts",
            }
            paths["kws"].write_text("[time] KWS: yes confidence=90.00%\n")
            paths["asr"].write_text("asr\n")
            paths["llm"].write_text("[time] Qwen3: answer\n")
            paths["tts"].mkdir()
            config["kws"]["output_file"] = str(paths["kws"])
            config["output"]["text_file"] = str(paths["asr"])
            config["llm"]["output_file"] = str(paths["llm"])
            config["m5_tts"]["output_dir"] = str(paths["tts"])
            config_path = root / "config.yaml"
            config_path.write_text(
                yaml.safe_dump(config, allow_unicode=True, sort_keys=False)
            )

            outputs = self.runtime_ui.load_runtime_outputs(config_path, root)
            self.assertTrue(outputs.m5_tts)
            self.assertTrue(outputs.tts_enabled)
            self.assertEqual(
                self.runtime_ui.read_snapshot(outputs)[:3],
                ("[time] KWS: yes confidence=90.00%\n",
                 "asr\n", "[time] Qwen3: answer"),
            )
            (paths["tts"] / "stream-status.json").write_text(json.dumps({
                "phase": "complete", "updated_unix_ms": int(time.time() * 1000),
                "pending_events": 2, "playback_enabled": False,
                "synthesis_started_ms": 480, "first_pcm_ms": 1200, "qwen_finished_ms": 730,
                "synthesis_started_before_qwen_finished": True,
            }))
            status = self.runtime_ui.read_snapshot(outputs)[4]
            self.assertIn("M5 首块 PCM 1200 ms", status)
            self.assertIn("Qwen3 输出期间", status)
            self.assertIn("ALSA 播放已关闭", status)
            config["m5_tts"]["enabled"] = False
            config["hojo_tts"] = {"enabled": True, "output_dir": "legacy-hojo"}
            config_path.write_text(yaml.safe_dump(config))
            outputs = self.runtime_ui.load_runtime_outputs(config_path, root)
            self.assertFalse(outputs.m5_tts)
            self.assertEqual(outputs.tts_dir, root / "legacy-hojo")
            config["hojo_tts"]["enabled"] = False
            config_path.write_text(yaml.safe_dump(config))
            outputs = self.runtime_ui.load_runtime_outputs(config_path, root)
            self.assertFalse(outputs.tts_enabled)
            self.assertIn("M5-TTS 已关闭", self.runtime_ui.read_snapshot(outputs)[4])

    def test_old_config_migration_preserves_settings_and_is_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sdk.yaml"
            original = yaml.safe_load((ROOT / "config/sdk-config.yaml").read_text())
            original["llm"]["system_prompt"] = "你是一个乐于助人的助手。"
            for key in ("min_asr_characters", "max_asr_punctuation_ratio"):
                del original["llm"][key]
            original.pop("m5_tts")
            original["hojo_tts"] = {"enabled": True, "english_voice": 7, "npu_core": 1,
                                    "model_path": "models-for-asr-chain/tts/hojo/models",
                                    "keep_wav": False, "playback_gain": 1.5}
            path.write_text(yaml.safe_dump(original, allow_unicode=True, sort_keys=False))
            command = ["bash", str(ROOT / "scripts/migrate-config.sh"), str(path)]
            subprocess.run(command, check=True, capture_output=True)
            migrated = yaml.safe_load(path.read_text())
            self.assertEqual(migrated["audio"], original["audio"])
            self.assertEqual(migrated["hojo_tts"]["english_voice"], original["hojo_tts"]["english_voice"])
            self.assertTrue(migrated["hojo_tts"]["enabled"])
            self.assertEqual(migrated["hojo_tts"]["npu_core"], 0)
            self.assertFalse(migrated["m5_tts"]["enabled"])
            self.assertFalse(migrated["hojo_tts"]["keep_wav"])
            self.assertEqual(migrated["hojo_tts"]["playback_gain"], 1.5)
            self.assertEqual(migrated["llm"]["min_asr_characters"], 5)
            self.assertIn("简洁干练", migrated["llm"]["system_prompt"])
            first = path.read_bytes()
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(path.read_bytes(), first)
            migrated["llm"]["system_prompt"] = "用户自定义提示词"
            path.write_text(yaml.safe_dump(migrated, allow_unicode=True, sort_keys=False))
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(yaml.safe_load(path.read_text())["llm"]["system_prompt"], "用户自定义提示词")

    def test_m5_bundle_migration_keeps_custom_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sdk.yaml"
            default = (ROOT / "config/default-config.yaml").read_text()
            default_m5 = yaml.safe_load(default)["m5_tts"]
            old_model = "models-for-asr-chain/tts/m5-npu1/models"
            old_prompt = "models-for-asr-chain/tts/m5/samples/aslp_default_voice.wav"
            command = ["bash", str(ROOT / "scripts/migrate-config.sh"), str(path)]
            for model, expected in ((old_model, default_m5["model_path"]),
                                    (old_model + "/custom", old_model + "/custom")):
                with self.subTest(model=model):
                    original = default.replace(default_m5["model_path"], f'"{model}" # custom settings')
                    path.write_text(original.replace(default_m5["prompt_wav"], f"'{old_prompt}'"))
                    subprocess.run(command, check=True, capture_output=True)
                    migrated = yaml.safe_load(path.read_text())["m5_tts"]
                    self.assertEqual(migrated["model_path"], expected)
                    self.assertEqual(migrated["prompt_wav"], default_m5["prompt_wav"])
                    self.assertIn("# custom settings", path.read_text())

    def test_removed_tts_profile_migrates_to_m5(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sdk.yaml"
            default = yaml.safe_load((ROOT / "config/default-config.yaml").read_text())
            command = ["bash", str(ROOT / "scripts/migrate-config.sh"), str(path)]
            for existing_m5 in (None, {"enabled": False, "max_frames": 160}, {"max_frames": 160}):
                with self.subTest(existing_m5=existing_m5):
                    original = {key: value for key, value in default.items() if key != "m5_tts"}
                    original["cute_tts"] = {"enabled": True, "runner": "obsolete"}
                    if existing_m5 is not None:
                        original["m5_tts"] = existing_m5
                    content = yaml.safe_dump(original, allow_unicode=True, sort_keys=False)
                    content = content.replace('cute_tts:\n  enabled: true',
                                              'cute_tts: # 旧配置\n  enabled: "TRUE"')
                    content = content.replace("m5_tts:\n", "m5_tts: # M5 配置\n")
                    path.write_text(content)
                    subprocess.run(command, check=True, capture_output=True)
                    migrated = yaml.safe_load(path.read_text())
                    self.assertNotIn("cute_tts", migrated)
                    expected_m5 = {
                        key: default["m5_tts"][key]
                        for key in ("text_normalization", "normalizer_library", "normalizer_model_dir")
                    }
                    expected_m5.update(default["m5_tts"] if existing_m5 is None else existing_m5)
                    self.assertEqual(migrated["m5_tts"], {**expected_m5, "enabled": True})
                    self.assertEqual(migrated["hojo_tts"], original["hojo_tts"])
                    first = path.read_bytes()
                    subprocess.run(command, check=True, capture_output=True)
                    self.assertEqual(path.read_bytes(), first)


if __name__ == "__main__":
    unittest.main()
