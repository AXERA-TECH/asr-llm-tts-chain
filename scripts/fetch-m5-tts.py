#!/usr/bin/env python3
"""Fetch and verify the pinned AXERA NPU1 M5-TTS bundle."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
MANIFESTS = ROOT / "driver/tts/m5"
MODEL_ROOT = ROOT / "models-for-asr-chain/tts"
REPO = "https://huggingface.co/AXERA-TECH/M5-TTS.AXERA"


def matches(path, expected_hash, size):
    if not path.is_file() or path.stat().st_size != size:
        return False
    git_blob = expected_hash.startswith("git:")
    digest = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        digest.update(f"blob {size}\0".encode())
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected_hash.removeprefix("git:")


def fetch(revision, destination, entry):
    expected_hash, size, name = entry
    target = destination / name
    if matches(target, expected_hash, size):
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    existing = MODEL_ROOT / "m5" / name
    reuse = existing != target and matches(existing, expected_hash, size)
    url = f"{REPO}/resolve/{revision}/{name}?download=true"
    for attempt in range(3):
        with tempfile.NamedTemporaryFile(dir=target.parent, delete=False) as output:
            path = Path(output.name)
            try:
                if reuse:
                    with existing.open("rb") as source:
                        shutil.copyfileobj(source, output)
                else:
                    with urllib.request.urlopen(url, timeout=90) as source:
                        shutil.copyfileobj(source, output)
                output.close()
                if not matches(path, expected_hash, size):
                    raise ValueError(f"Size or checksum mismatch for {name}")
                path.chmod(0o644)
                path.replace(target)
                print(f"Fetched {name}", flush=True)
                return
            except (OSError, ValueError):
                if attempt == 2:
                    raise
            finally:
                path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-only", action="store_true",
                        help="Fetch the host tables, reference WAV, and licenses only")
    parser.add_argument("--legacy-npu2", action="store_true",
                        help="Fetch the original NPU2 bundle used by the legacy conversion workflow")
    args = parser.parse_args()
    if args.legacy_npu2:
        manifest, destination = MANIFESTS / "model-manifest.txt", MODEL_ROOT / "m5"
    else:
        manifest, destination = MANIFESTS / "npu1-model-manifest.txt", MODEL_ROOT / "m5-npu1-int8"
    header, *files = manifest.read_text().splitlines()
    revision = header.split()[-1]
    entries = [(digest, int(size), name) for digest, size, name in
               (line.split(maxsplit=2) for line in files)]
    if args.assets_only:
        entries = [entry for entry in entries if not entry[2].endswith(".axmodel")]
    with ThreadPoolExecutor(max_workers=4) as workers:
        list(workers.map(lambda entry: fetch(revision, destination, entry), entries))
    print(f"M5-TTS assets verified at {destination}")


if __name__ == "__main__":
    main()
