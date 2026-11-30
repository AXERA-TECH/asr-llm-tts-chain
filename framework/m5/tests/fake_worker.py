#!/usr/bin/env python3
import fcntl
import os
from pathlib import Path
import struct
import sys
import time


def send(kind, payload=b""):
    sys.stdout.buffer.write(struct.pack("<cI", kind, len(payload)) + payload)
    sys.stdout.buffer.flush()


args = sys.argv[1:]
if "--stdout" in args:
    root = Path(args[-1]).parent
    sys.stdout.buffer.write(b"\0\0" * 57600)
    sys.stdout.flush()
    os.close(sys.stdout.fileno())
    audible = bytearray()
    while block := sys.stdin.buffer.read(1024):
        audible.extend(block)
        if any(block) and not (root / "received_pcm").exists():
            (root / "received_pcm").touch()
            (root / "playing").touch()
    (root / "playback.pcm").write_bytes(audible)
    sys.exit(0)

if "--response-fd" in args:
    fd = int(args[args.index("--response-fd") + 1])
    root = Path(args[args.index("--model") + 1])
    os.write(fd, struct.pack("<cI", b"R", 5) + b"ready")
    while size := sys.stdin.buffer.read(4):
        assert sys.stdin.buffer.read(struct.unpack("<I", size)[0]) == b"test input"
        assert "--stream-tokens" in args
        parts = ["你好。"]
        if (root / "wetext-enabled").exists():
            parts = ["占比12.", "5%的详情见exam", "ple.", "com。"]
        answer = "".join(parts).encode()
        (root / "qwen-active").touch()
        for part in parts:
            token = part.encode()
            os.write(fd, struct.pack("<cI", b"T", len(token)) + token)
        for _ in range(300):
            if (root / "received_pcm").exists():
                break
            time.sleep(0.01)
        else:
            raise RuntimeError("Qwen waited for PCM before sending final text")
        (root / "qwen-active").unlink()
        os.write(fd, struct.pack("<cI", b"D", len(answer)) + answer)
    sys.exit(0)

work = Path(args[args.index("--prompt-wav") + 1]).parent
assert "--server" in args
send(b"R", b"M5_PCM_V1")
while header := sys.stdin.buffer.read(5):
    kind, size = struct.unpack("<cI", header)
    request = sys.stdin.buffer.read(size)
    assert kind == b"S"
    if request == b"Efail":
        send(b"E", b"test inference failure")
        continue
    if (work / "wetext-enabled").exists():
        assert request == "Z占比百分之十二点五的详情见example点com。".encode(), request
    else:
        assert request in {b"EHello  there.", "Z你好。".encode()}, request
    if (work / "npu.lock").is_file():
        assert (work / "qwen-active").is_file()
        little = Path(args[args.index("--npu-lock-file") + 1])
        assert little != work / "npu.lock"
        with little.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    send(b"P", struct.pack("<hh", 1000, 3000))
    # Completion requires evidence that the parent delivered the first PCM.
    for _ in range(300):
        if (work / "playing").exists():
            (work / "playing").unlink()
            break
        time.sleep(0.01)
    else:
        raise RuntimeError("PCM was not delivered before synthesis completion")
    send(b"P", struct.pack("<h", -1000))
    send(b"D")
