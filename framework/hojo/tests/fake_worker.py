#!/usr/bin/env python3
"""Model-free protocol fixture. Logs observable scheduling and overlap."""
import fcntl
import json
import os
from pathlib import Path
import shlex
import struct
import sys
import time
import wave

root = Path(os.environ['CELL_TEST_ROOT'])
scenario = os.environ['CELL_TEST_SCENARIO']


def event(text):
    with (root / 'events').open('a') as f:
        f.write(text + '\n')


def assert_locked(name='npu.lock'):
    with (root / name).open('r') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return
        raise AssertionError(f'Inference released {name} early')


def read_exact(n):
    data = b''
    while len(data) < n:
        part = sys.stdin.buffer.read(n - len(data))
        if not part:
            return None
        data += part
    return data


def wait_for(condition, message):
    deadline = time.monotonic() + 5
    while not condition():
        assert time.monotonic() < deadline, message
        time.sleep(.005)


def event_count(prefix):
    return sum(line.startswith(prefix) for line in (root / 'events').read_text().splitlines())


def overflow_reported():
    path = root / 'tts with spaces' / 'queue-status.json'
    return path.exists() and json.loads(path.read_text())['overflows'] == 1


if '--server' in sys.argv:
    cache = {}
    print('READY PREPARE_V1', flush=True)
    for line in sys.stdin:
        op = line.split()[0]
        if op == 'PREPARE':
            _, ident, voice, text = line.rstrip('\n').split(' ', 3)
            event(f'PREPARE {text}')
            if scenario == 'prepare_error' and not (root / 'failed').exists():
                (root / 'failed').touch()
                print('ERR mock preparation failure', flush=True)
                continue
            cache[ident] = (voice, text)
        elif op == 'SYNTH':
            _, ident, tokens, output = shlex.split(line)
            assert_locked('little.lock')
            voice, text = cache.pop(ident)
            event(f'SYNTH {voice} {text}')
            if scenario in ('overflow_zh', 'overflow_en', 'overflow_fallback') and text in ('你好，', 'One,'):
                assert_locked('npu.lock')
                wait_for(overflow_reported, 'in-flight synthesis did not trigger backlog protection')
            if scenario == 'synth_error' and not (root / 'failed').exists():
                (root / 'failed').touch()
                print('ERR mock synthesis failure', flush=True)
                continue
            with wave.open(output, 'wb') as wav:
                wav.setparams((1, 2, 24000, 0, 'NONE', 'NONE'))
                sample = 222 if text.startswith(('Please speak more slowly', '请慢点说')) else 100
                wav.writeframes(struct.pack('<240h', *([sample] * 240)))
        elif op == 'CLEAR':
            cache.clear()
        else:
            raise AssertionError(line)
        print('OK', flush=True)
else:
    fd = int(sys.argv[sys.argv.index('--response-fd') + 1])

    def frame(kind, text):
        payload = text.encode()
        os.write(fd, kind.encode() + struct.pack('=I', len(payload)) + payload)

    frame('R', 'ready')
    count = 0
    while True:
        size = read_exact(4)
        if size is None:
            break
        prompt = read_exact(struct.unpack('=I', size)[0]).decode()
        if scenario == 'translation_zh':
            assert '你是翻译引擎，不是助手。' in prompt
            assert '以下内容翻译成中文：test input' in prompt
        if scenario == 'translation_en':
            assert 'You are a translation engine, not an assistant.' in prompt
            assert 'translate the following text into English：你好世界朋友' in prompt
        count += 1
        assert_locked()
        event(f'QBEGIN {count}')
        text = '[zh]你好，世界' if count == 1 else '[en]Hello,world'
        if scenario == 'translation_zh':
            text = '你好，世界'
        if scenario == 'translation_en':
            text = 'Hello,world'
        if scenario in ('overflow_zh', 'overflow_en', 'overflow_fallback') and count == 1:
            text = '[en]One,two,three,four.' if scenario == 'overflow_en' else '[zh]你好，世界，再见，朋友。'
        if scenario in ('error', 'disconnect', 'empty', 'prepare_error', 'synth_error') and count == 1:
            text = 'partial,'
        if scenario == 'mismatch' and count == 1:
            text = '[zh]错误，'
        if scenario == 'final_suffix' and count == 1:
            text = '[zh]你好，'
        if scenario != 'disabled':
            assert '--stream-tokens' in sys.argv
            plays = event_count('PLAY')
            remainder = ''
            initial = text
            if scenario in ('overflow_zh', 'overflow_en', 'overflow_fallback') and count == 1:
                boundary = text.find(',') + 1 if scenario == 'overflow_en' else text.find('，') + 1
                initial, remainder = text[:boundary], text[boundary:]
            frame('T', initial)
            if remainder:
                wait_for(lambda: event_count('SYNTH ') == 1, 'first chunk did not start while Qwen was active')
                frame('T', remainder)
                wait_for(lambda: event_count('NOTICE') == 1, 'overload notice waited for Qwen to finish')
            elif scenario == 'overflow_audio' and count == 2:
                wait_for(lambda: event_count('NOTICE') == 1, 'playback backlog did not trigger a notice')
            elif scenario in ('prepare_error', 'synth_error') and count == 1:
                wait_for(lambda: (root / 'failed').exists(), 'failure waited for Qwen to finish')
            else:
                wait_for(lambda: event_count('PLAY') > plays, 'playback did not overlap Qwen')
        event(f'QDONE {count}')
        if scenario == 'disconnect' and count == 1:
            sys.exit(0)  # EOF before D: buffered tail must be discarded.
        if scenario == 'error' and count == 1:
            frame('E', 'mock failure')
        else:
            if scenario == 'mismatch' and count == 1:
                text = '[en]Correct,tail'
            if scenario == 'reconcile' and count == 1:
                text = '[zh]你好，朋友'
            if scenario == 'final_suffix' and count == 1:
                text += '世界'
            if scenario == 'empty' and count == 1:
                text = ''
            frame('D', text)
