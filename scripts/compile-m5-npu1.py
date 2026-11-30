#!/usr/bin/env python3
"""Export, calibrate and compile the six M5-TTS graphs for AX650 NPU1."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import numpy as np
import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE_REVISION = "4aa5ec2f6ea13eafc3e874727c293de451f8da95"
MODELS = ("lm_prefill", "lm_decode", "depth_prefill", "depth_step",
          "codec_encoder", "codec_decoder")
REFERENCE_TEXT = "猪携带该疾病，然后通过蚊子传染给人类。"
UTTERANCES = (
    ("Chinese", "你好，欢迎使用我们的语音合成模型。"),
    ("Chinese", "请注意安全，列车即将进站。"),
    ("Chinese", "今天下午我们一起去公园散步吧。"),
    ("Chinese", "会议马上开始，请大家把手机调成静音模式。"),
    ("English", "Hello, and welcome to our speech synthesis system."),
    ("English", "The weather is nice today. Let us go for a walk."),
    ("English", "Please send me the report by Friday."),
    ("English", "The meeting starts in five minutes."),
)


def run(argv, log=None, **kwargs):
    if log:
        with log.open("w") as out:
            subprocess.run(argv, stdout=out, stderr=subprocess.STDOUT,
                           check=True, **kwargs)
    else:
        subprocess.run(argv, check=True, **kwargs)


def prepare_export(args):
    source = args.work / "exporter"
    if not source.exists():
        run(["git", "clone", "--branch", "npu2", "--depth", "1",
             "https://github.com/ZY-2012/M5-TTS.AXERA.git", str(source)])
    revision = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"],
                                       text=True).strip()
    if revision != SOURCE_REVISION:
        raise ValueError(f"Unexpected M5 conversion revision: {revision}")
    local = args.work / "onnx-export"
    local.mkdir(exist_ok=True)
    conversion = local / "model_convert"
    shutil.copytree(source / "model_convert", conversion, dirs_exist_ok=True)
    base = conversion / "export_onnx.py"
    base_source = base.read_text().replace(
        'C.ROOT.parents[1] / "M5-TTS" / "assets" / "aslp_default_voice.wav"',
        'Path(__import__("os").environ["M5_REFERENCE_WAV"])',
    )
    # The upstream encoder check reads an RVQ asset from this export.
    base_source = base_source.replace(
        "    run_checks(model, codec, graphs, with_codec=not args.skip_codec)\n"
        '    print("saving assets ...", flush=True)\n'
        "    cfg = C.export_assets(model, tokenizer, codec)\n",
        '    print("saving assets ...", flush=True)\n'
        "    cfg = C.export_assets(model, tokenizer, codec)\n"
        "    run_checks(model, codec, graphs, with_codec=not args.skip_codec)\n",
    )
    base.write_text(base_source)
    env = dict(os.environ, M5_SRC=str(args.m5_source), M5_LM_BUNDLE=str(args.lm),
               M5_CODEC_BUNDLE=str(args.codec), M5_CODEC_FRAMES="8",
               M5_REFERENCE_WAV=str(args.reference),
               OMP_NUM_THREADS=os.environ.get("OMP_NUM_THREADS", "4"))
    env["PYTHONPATH"] = os.pathsep.join(
        part for part in (str(conversion), env.get("PYTHONPATH", "")) if part
    )
    graphs = local / "export" / "onnx"
    print("Exporting original M5 graphs and host tensor assets", flush=True)
    command = [sys.executable, str(base)]
    if args.reuse_base_graphs:
        command.append("--check")
    run(command, log=args.work / "export.log", env=env)
    print("Exporting the codec decoder with on-graph RVQ", flush=True)
    run([sys.executable, str(conversion / "allnpu/export_allnpu.py")],
        log=args.work / "export-codec.log", env=env)
    return local, graphs, env


def calibration(local, env, reference):
    os.environ.update(env)
    sys.path.insert(0, str(local / "model_convert"))
    from common import CODEC_FRAMES, read_reference
    from ref_pipeline import RefPipeline

    pipe = RefPipeline()
    decode = pipe.decode_codes

    def record_codes(codes, record=None, record_every=3):
        previous = len(record.get("codec_decoder", ())) if record is not None else 0
        result = decode(codes, record, record_every)
        if record is not None:
            rows = record["codec_decoder"][previous:]
            for index, row in enumerate(rows):
                start = index * record_every * CODEC_FRAMES
                chunk = codes[start:start + CODEC_FRAMES].astype(np.int32)
                padded = np.zeros((CODEC_FRAMES, 16), dtype=np.int32)
                padded[:len(chunk)] = chunk
                row["i0"] = padded[:, 0][None]
                offsets = np.arange(15, dtype=np.int32) * 2048
                row["i1"] = (padded[:, 1:] + offsets).reshape(1, -1)
                for state in range(21):
                    row[f"state_{state}"] = row[f"conv_{state}"]
        return result

    pipe.decode_codes = record_codes
    audio = read_reference(str(reference))
    records = {}
    for index, (language, text) in enumerate(UTTERANCES):
        print(f"Calibration {index + 1}/{len(UTTERANCES)} {language}", flush=True)
        pipe.generate(text, audio, REFERENCE_TEXT, lang=language, seed=11 + index,
                      max_frames=96, record=records, record_every=12)
    return records


def config_for(name, model, records, args):
    compile_dir = args.work / "compile"
    destination = compile_dir / "calibration" / name
    destination.mkdir(parents=True, exist_ok=True)
    graph = onnx.load(str(model), load_external_data=False).graph
    count = min(len(records), 8 if name in {"lm_prefill", "codec_encoder"} else 24)
    if not count:
        raise ValueError(f"No real calibration inputs for {name}")
    tensors, shapes = [], []
    for tensor in graph.input:
        key = tensor.name
        shape = tuple(dim.dim_value for dim in tensor.type.tensor_type.shape.dim)
        shapes.append(key + ":" + "x".join(map(str, shape)))
        packed = destination / (key + ".tar.gz")
        with tarfile.open(packed, "w:gz", compresslevel=1) as archive:
            for index, record in enumerate(records[:count]):
                array = np.asarray(record[key]).reshape(shape)
                buffer = io.BytesIO()
                np.save(buffer, array)
                item = tarfile.TarInfo(f"{index:05d}.npy")
                item.size = buffer.tell()
                buffer.seek(0)
                archive.addfile(item, buffer)
        tensors.append({
            "tensor_name": key, "calibration_dataset": str(packed),
            "calibration_format": "Numpy", "calibration_size": count,
            "calibration_mean": [], "calibration_std": [],
        })
    config = {
        "input": str(model), "output_dir": str(compile_dir),
        "output_name": name + ".axmodel", "work_dir": str(compile_dir / "work" / name),
        "model_type": "ONNX", "target_hardware": "AX650", "npu_mode": "NPU1",
        "input_shapes": ";".join(shapes),
        "onnx_opt": {"disable_onnx_optimization": False, "enable_onnxsim": False, "model_check": True},
        "quant": {
            "calibration_method": "MinMax", "input_configs": tensors,
            "layer_configs": [{"start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"],
                               "data_type": "U16", "weight_data_type": "S8", "output_data_type": "U16"}],
            "highest_mix_precision": False, "enable_smooth_quant": True,
            "precision_analysis": False,
            **({"transformer_opt_level": 1} if name.startswith("depth_") else {}),
        },
        "compiler": {"check": 0},
    }
    path = compile_dir / f"{name}.json"
    path.write_text(json.dumps(config, indent=2))
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--m5-source", type=Path, required=True)
    parser.add_argument("--lm", type=Path, required=True)
    parser.add_argument("--codec", type=Path, required=True)
    parser.add_argument("--reference", type=Path,
                        default=ROOT / "models-for-asr-chain/tts/m5/samples/aslp_default_voice.wav")
    parser.add_argument("--pulsar2-image", default="docker-registry.aitsw.axera-tech.com/pulsar2:8.0")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--reuse-base-graphs", action="store_true",
                        help="Validate previously exported FP32 graphs and regenerate calibration")
    parser.add_argument("--compile-only", action="store_true",
                        help="Reuse existing six compiler configs and calibration sets")
    args = parser.parse_args()
    for name in ("work", "m5_source", "lm", "codec", "reference"):
        setattr(args, name, getattr(args, name).resolve())
    args.work.mkdir(parents=True, exist_ok=True)
    compile_dir = args.work / "compile"
    if args.compile_only:
        configs = [compile_dir / f"{name}.json" for name in MODELS]
    else:
        local, graphs, env = prepare_export(args)
        records = calibration(local, env, args.reference)
        graph_paths = {name: graphs / (name + ".onnx") for name in MODELS}
        # Keep the CPU-latent decoder intact for the reference pipeline and repeat exports.
        graph_paths["codec_decoder"] = local / "model_convert/export/onnx/codec_decoder.onnx"
        run([sys.executable, str(local / "model_convert/fix_reshape.py"),
             *(str(path) for path in graph_paths.values())], env=env)
        configs = [config_for(name, path, records[name], args) for name, path in graph_paths.items()]

    def build(config):
        command = ["docker", "run", "--rm", "-e", "OMP_NUM_THREADS=4",
                   "-v", f"{args.work}:{args.work}",
                   "-w", str(args.work), "--entrypoint", "/opt/pulsar2/pulsar2",
                   args.pulsar2_image, "build", "--config", str(config)]
        log = compile_dir / f"{config.stem}.log"
        print(f"Building {config.stem} with Pulsar2 NPU1 → {log}", flush=True)
        run(command, log=log)
        result = compile_dir / (config.stem + ".axmodel")
        if result.stat().st_size <= 0:
            raise ValueError(f"Empty Pulsar2 output: {result}")

    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        list(pool.map(build, configs))
    original = ROOT / "models-for-asr-chain/tts/m5"
    target = ROOT / "models-for-asr-chain/tts/m5-npu1/models"
    shutil.copytree(original / "models/assets", target / "assets", dirs_exist_ok=True)
    manifest = {}
    for name in MODELS:
        filename = name + ".axmodel"
        src = compile_dir / filename
        staged = target / (filename + ".tmp")
        shutil.copy2(src, staged)
        with staged.open("rb") as binary:
            manifest[filename] = hashlib.file_digest(binary, "sha256").hexdigest()
        staged.replace(target / filename)
    report = {"target": "AX650", "npu_mode": "NPU1", "pulsar2_image": args.pulsar2_image,
              "source_revision": SOURCE_REVISION, "sha256": manifest}
    (target / "pulsar2-build.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Installed {len(manifest)} NPU1 models to {target}", flush=True)


if __name__ == "__main__":
    main()
