#!/usr/bin/env python3
"""Prepare the pinned ARM64 ONNX Runtime SDK used by the CPU frontend."""
import hashlib
from pathlib import Path
import shutil
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "build/deps/onnxruntime"
VERSION = "1.23.1"
WHEEL = ("https://files.pythonhosted.org/packages/3a/b9/"
         "1232fd295fa9c818aa2a7883d87a2f864fb5edee56ec757c6e857fdd1863/"
         "onnxruntime-1.23.1-cp312-cp312-manylinux_2_27_aarch64.manylinux_2_28_aarch64.whl")
SHA256 = "4e6b6b5ea80a96924f67fe1e5519f6c6f9cd716fdb5a4fd1ecb4f2b0971e8d00"


def main():
    sdk_lib = SDK / "lib"
    sdk_lib.mkdir(parents=True, exist_ok=True)
    library = sdk_lib / f"libonnxruntime.so.{VERSION}"
    if not library.exists():
        with tempfile.TemporaryFile() as wheel:
            with urllib.request.urlopen(WHEEL, timeout=90) as response:
                shutil.copyfileobj(response, wheel)
            wheel.seek(0)
            if hashlib.file_digest(wheel, "sha256").hexdigest() != SHA256:
                raise ValueError("ONNX Runtime wheel checksum mismatch")
            with zipfile.ZipFile(wheel) as archive:
                temporary = library.with_suffix(".tmp")
                temporary.write_bytes(archive.read(f"onnxruntime/capi/{library.name}"))
                temporary.replace(library)
                for name in ("LICENSE", "ThirdPartyNotices.txt"):
                    (SDK / name).write_bytes(archive.read(f"onnxruntime/{name}"))
    for name in ("libonnxruntime.so", "libonnxruntime.so.1"):
        link = sdk_lib / name
        if not link.exists() and not link.is_symlink():
            link.symlink_to(library.name)
    shutil.copytree(ROOT / "driver/cpu/onnxruntime-headers", SDK / "include",
                    dirs_exist_ok=True)
    print(f"ARM64 ONNX Runtime CPU SDK ready at {SDK}")


if __name__ == "__main__":
    main()
