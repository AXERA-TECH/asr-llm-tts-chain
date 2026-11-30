#!/usr/bin/env python3
"""Calibrate and compile the Hojo fine and waveform decoders for AX650 NPU1."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import tarfile

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import onnxruntime as ort
from tokenizers import Tokenizer


TMAX = 2048
MODEL = "Hojo-TTS-Light-40M-"
IMAGE = "docker-registry.aitsw.axera-tech.com/pulsar2:7.0-patch1"
SOURCE_REVISION = "9616435bd789866180c60d846f9f49826bf309a9"
ACOUSTIC_MODELS = ("fine_local", "decoder_sq")
EXAMPLES = (
    (13, "你好，欢迎使用语音合成。"),
    (14, "今天下午的会议将在三点开始，请提前到达会议室。"),
    (13, "请大家注意安全，列车即将进站。"),
    (14, "天气好的时候，我们喜欢一起去公园散步。"),
    (9, "Good morning. How can I help you today?"),
    (5, "The pig carries the disease and transmits it to people through mosquitoes."),
    (0, "Please send me the report by the end of the week."),
    (12, "Turn left at the next corner, then continue for two blocks."),
)


def float_model(path):
    model = onnx.load(path)
    graph = model.graph

    def promote(tensor):
        if tensor.data_type == TensorProto.BFLOAT16:
            array = numpy_helper.to_array(tensor).astype(np.float32)
            tensor.CopyFrom(numpy_helper.from_array(array, tensor.name))

    for tensor in graph.initializer:
        promote(tensor)
    for value in (*graph.input, *graph.output, *graph.value_info):
        tensor_type = value.type.tensor_type
        if tensor_type.elem_type == TensorProto.BFLOAT16:
            tensor_type.elem_type = TensorProto.FLOAT
    for node in graph.node:
        for attribute in node.attribute:
            if attribute.HasField("t"):
                promote(attribute.t)
            if node.op_type == "Cast" and attribute.name == "to" and attribute.i == TensorProto.BFLOAT16:
                attribute.i = TensorProto.FLOAT
    return model


def session(model):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    options.inter_op_num_threads = 1
    return ort.InferenceSession(model.SerializeToString(), options, providers=["CPUExecutionProvider"])


def collect(source, assets, fine, decoder_frames):
    lm = session(float_model(source / (MODEL + "llm.onnx")))
    local = session(fine)
    tokenizer = Tokenizer.from_file(str(assets / "tokenizer.json"))
    embedded = np.fromfile(assets / "lm_s8/embed_tokens.bin", dtype=np.uint16).astype(np.uint32)
    embedding = (embedded << 16).view(np.float32).reshape(-1, 512)
    speakers = np.fromfile(assets / "speaker_embeds.bin", dtype=np.float32).reshape(15, 16, 512)
    vectors = np.fromfile(assets / "speaker_vecs.bin", dtype=np.float32).reshape(15, 192)
    code_ids = np.flatnonzero(np.fromfile(assets / "id2code.bin", dtype=np.int64) >= 0)
    stop = tokenizer.token_to_id("[target_speech_end]")
    assert stop == 17659
    candidates = np.append(code_ids, stop)
    slots = "".join(f"[spk_emb_{i}]" for i in range(16))
    rng = np.random.default_rng(2026)
    fine_inputs, decoder_inputs = [], []
    for voice, text in EXAMPLES:
        prompt = f"[target_text_start]{text}[target_text_end][spk_start]{slots}[spk_end][target_speech_start]"
        ids = tokenizer.encode(prompt, add_special_tokens=False).ids
        embeds = embedding[ids][None]
        start = ids.index(tokenizer.token_to_id("[spk_start]")) + 1
        embeds[0, start:start + 16] = speakers[voice]
        cached = {i.name: np.empty((1, 1, 0, 128), np.float32) for i in lm.get_inputs()[2:]}
        position = 0
        history, hidden = [], []
        for _ in range(200):
            end = position + embeds.shape[1]
            logits, states, *cache = lm.run(None, {
                "inputs_embeds": embeds, "position_ids": np.arange(position, end, dtype=np.int64)[None],
                **cached,
            })
            scores = logits[0, -1, candidates].copy()
            if history:
                scores[np.isin(candidates, history[-20:])] -= 0.4
            best = np.argpartition(scores, -32)[-32:]
            weights = np.exp((scores[best] - scores[best].max()) / 0.8)
            token = int(candidates[rng.choice(best, p=weights / weights.sum())])
            if token == stop:
                break
            hidden.append(states[0, -1].copy())
            history.append(token)
            cached.update(zip(cached, cache))
            position = end
            embeds = embedding[token][None, None, :]
        if not history:
            raise RuntimeError(f"No calibration audio tokens for {text!r}")
        frames = len(history)
        states = np.stack(hidden)
        states /= np.sqrt((states ** 2).mean(axis=-1, keepdims=True) + 1e-6)
        logits = local.run(None, {
            "hidden_states": states[None], "coarse_embeddings": embedding[history][None],
            "speaker_embedding": vectors[voice][None], "valid_mask": np.ones((1, frames), dtype=bool),
        })[0]
        padding = ((0, 0), (0, TMAX - frames), (0, 0))
        fine_inputs.append({
            "hidden_states": np.pad(states[None], padding),
            "coarse_embeddings": np.pad(embedding[history][None], padding),
            "speaker_embedding": vectors[voice][None],
            "valid_mask_fp32": (np.arange(TMAX)[None] < frames).astype(np.float32),
        })
        bits = np.sign(logits[0]).astype(np.float32)
        bits[bits == 0] = -1
        decoder_inputs.append({"bits": np.pad(bits, ((0, decoder_frames - frames), (0, 0)))})
        print(f"Calibration voice {voice}, {frames} audio frames", flush=True)
    return fine_inputs, decoder_inputs


def compile_config(work, name, model, records):
    if name == "decoder_sq":
        frames = records[0]["bits"].shape[0]
        output_shapes = {"mag": (961, frames), "phase": (961, frames)}
    else:
        output_shapes = {"binary_logits": (1, TMAX, 128)}
    for value in model.graph.input:
        for dim, size in zip(value.type.tensor_type.shape.dim, records[0][value.name].shape):
            dim.dim_value = size
    for value in model.graph.output:
        for dim, size in zip(value.type.tensor_type.shape.dim, output_shapes[value.name]):
            dim.dim_value = size
    path = work / (name + ".onnx")
    onnx.checker.check_model(model)
    onnx.save(model, path)
    config_inputs = []
    shapes = []
    for key, array in records[0].items():
        tar = work / f"{name}-{key}.tar.gz"
        with tarfile.open(tar, "w:gz", compresslevel=1) as archive:
            for index, row in enumerate(records):
                buffer = io.BytesIO()
                np.save(buffer, row[key])
                entry = tarfile.TarInfo(f"{index:04d}.npy")
                entry.size = buffer.tell()
                buffer.seek(0)
                archive.addfile(entry, buffer)
        shapes.append(key + ":" + "x".join(map(str, array.shape)))
        config_inputs.append({"tensor_name": key, "calibration_dataset": str(tar),
                              "calibration_format": "Numpy", "calibration_size": len(records)})
    config = {
        "input": str(path), "output_dir": str(work), "output_name": name + ".axmodel",
        "work_dir": str(work / (name + "-work")), "model_type": "ONNX",
        "target_hardware": "AX650", "npu_mode": "NPU1", "input_shapes": ";".join(shapes),
        "onnx_opt": {"enable_onnxsim": True, "model_check": True},
        "quant": {
            "calibration_method": "MinMax", "input_configs": config_inputs,
            "layer_configs": [{"start_tensor_names": ["DEFAULT"], "end_tensor_names": ["DEFAULT"],
                               "data_type": "U16", "weight_data_type": "S8", "output_data_type": "U16"}],
            "enable_smooth_quant": True,
        },
        "compiler": {"check": 0},
    }
    (work / (name + ".json")).write_text(json.dumps(config, indent=2) + "\n")


def publish(work, lm, assets, target, image, decoder_image, decoder_frames):
    layers = {f"lm_s8/qwen3_p8_l{i}_together.axmodel": lm / f"qwen3_l{i}.axmodel"
              for i in range(10)}
    layers["lm_s8/qwen3_post.axmodel"] = lm / "qwen3_post.axmodel"
    models = {**layers, **{name + ".axmodel": work / (name + ".axmodel")
                          for name in ACOUSTIC_MODELS}}
    for path in models.values():
        if path.stat().st_size == 0:
            raise ValueError(f"Empty Pulsar2 output: {path}")
    (target / "lm_s8").mkdir(parents=True, exist_ok=True)
    for name in ("id2code.bin", "speaker_embeds.bin", "speaker_vecs.bin", "tokenizer.json",
                 "tokenizer_config.json", "lm_s8/embed_tokens.bin", "lm_s8/post_config.json",
                 "lm_s8/tokenizer.txt"):
        shutil.copy2(assets / name, target / name)
    hashes = {}
    for name, path in models.items():
        staged = target / (name + ".tmp")
        shutil.copy2(path, staged)
        with staged.open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
        staged.replace(target / name)
    report = {"target": "AX650", "npu_mode": "NPU1", "lm_image": IMAGE,
              "fine_local_image": image, "decoder_image": decoder_image,
              "decoder_frames": decoder_frames,
              "source_revision": SOURCE_REVISION, "sha256": hashes}
    manifest = target / "pulsar2-build.json"
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n")
    tmp.replace(manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--image", default=IMAGE)
    parser.add_argument("--decoder-image", help="Override the Pulsar2 image for the waveform decoder")
    parser.add_argument("--decoder-frames", type=int, choices=(256, TMAX), default=TMAX)
    parser.add_argument("--compile-only", action="store_true")
    parser.add_argument("--publish-only", action="store_true")
    parser.add_argument("--compiled-lm", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    decoder_image = args.decoder_image or args.image
    if args.publish_only:
        if not args.compiled_lm or not args.output:
            parser.error("--publish-only requires --compiled-lm and --output")
        publish(work, args.compiled_lm, args.assets, args.output, args.image,
                decoder_image, args.decoder_frames)
        return
    if not args.compile_only:
        fine = float_model(args.source / (MODEL + "fine_local.onnx"))
        decoder = onnx.load(args.source / (MODEL + "decoder.onnx"))
        fine_inputs, decoder_inputs = collect(args.source, args.assets, fine, args.decoder_frames)
        mask = next(value for value in fine.graph.input if value.name == "valid_mask")
        mask.name = "valid_mask_fp32"
        mask.type.tensor_type.elem_type = TensorProto.FLOAT
        fine.graph.node.insert(0, helper.make_node("Cast", [mask.name], ["valid_mask"], to=TensorProto.BOOL))
        # The runtime's ISTFT applies the exponent and amplitude clipping on CPU.
        magnitude = next(node for node in decoder.graph.node if "mag" in node.output)
        clip = next(node for node in decoder.graph.node if magnitude.input[0] in node.output)
        exponent = next(node for node in decoder.graph.node if clip.input[0] in node.output)
        assert clip.op_type == "Clip" and exponent.op_type == "Exp"
        magnitude.input[0] = exponent.input[0]
        decoder.graph.node.remove(clip)
        decoder.graph.node.remove(exponent)
        compile_config(work, "fine_local", fine, fine_inputs)
        compile_config(work, "decoder_sq", decoder, decoder_inputs)

    def build(name):
        image = decoder_image if name == "decoder_sq" else args.image
        with (work / (name + ".log")).open("w") as log:
            subprocess.run(["docker", "run", "--rm", "-e", "OMP_NUM_THREADS=4",
                            "-v", f"{work}:{work}", "--entrypoint", "/opt/pulsar2/pulsar2",
                            image, "build", "--config", str(work / (name + ".json"))],
                           stdout=log, stderr=subprocess.STDOUT, check=True)

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(build, ACOUSTIC_MODELS))


if __name__ == "__main__":
    main()
