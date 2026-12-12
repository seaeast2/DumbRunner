"""Time a registered file through loopback, including FFmpeg, model switching, and polling."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
from statistics import median
import subprocess
import tempfile
import time

from verify_http import Client, JOBS


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def run(args):
    if args.speech_backend:
        config = json.loads(args.config.read_text(encoding='utf8'))
        for role in ('text', 'speech', 'vision', 'radio'):
            if role in config:
                config[role]['path'] = str((args.config.parent / config[role]['path']).resolve())
        config['speech']['backend'] = args.speech_backend
        with tempfile.TemporaryDirectory(prefix='dr_bench_') as tmp:
            args.config = Path(tmp) / 'benchmark.json'
            args.config.write_text(json.dumps(config), encoding='utf8')
            return measure(args)
    return measure(args)


def measure(args):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    client = Client(port)
    proc = subprocess.Popen([args.exe.resolve(), 'serve', '--config', args.config.resolve(), '--port', str(port)],
                            stdout=subprocess.DEVNULL, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        for _ in range(200):
            if proc.poll() is not None:
                raise RuntimeError('server startup failed')
            try:
                client.request('GET', '/health')
                break
            except OSError:
                time.sleep(.1)
        else:
            raise TimeoutError('server not ready')
        file = args.input.read_bytes()
        result = dict(exe=sha(args.exe), input_sha256=sha(args.input), config_sha256=sha(args.config),
                      models=client.request('GET', '/v1/models')['data'], samples=[])
        prev = None
        for i in range(args.repeats + 3):
            start = time.perf_counter()
            fields = {'prompt': args.prompt} if args.prompt else {}
            job = JOBS + '/' + client.upload(JOBS, file, fields)['id']
            data = client.poll(job, 'succeeded', seconds=1800)['result']
            seconds = time.perf_counter()-start
            client.request('DELETE', job)
            if not data['answer'] or not data['evidence_ids']:
                raise ValueError('answer or evidence missing')
            fingerprint = hashlib.sha256(json.dumps({k: v for k, v in data.items() if k != 'metrics'},
                                                   sort_keys=True).encode()).hexdigest()
            if prev and fingerprint != prev:
                raise ValueError('greedy answer, observations or timestamps changed')
            prev = fingerprint
            sample = dict(seconds=seconds, frames=len(data['frames']), duration_ms=data['duration_ms'],
                          result_sha256=fingerprint, metrics=data['metrics'])
            if i == 0:
                result['cold'] = sample
            elif i > 2:
                result['samples'].append(sample)
            print(i, round(seconds, 3), 's', flush=True)
        measured = result['samples']
        result['median_seconds'] = median(s['seconds'] for s in measured)
        duration = measured[0]['duration_ms']
        if duration:
            result['seconds_per_source_minute'] = result['median_seconds'] * 60000 / duration
        out = Path(tempfile.mkdtemp(prefix='media-bench-', dir='build')) / 'measurements.json'
        out.write_text(json.dumps(result, indent=2), encoding='utf8')
        print(out, result['median_seconds'])
    finally:
        if proc.poll() is None:
            proc.terminate()
        proc.wait(timeout=15)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', required=True, type=Path)
    parser.add_argument('--config', type=Path, default=Path('configs/multimodal.json'))
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--prompt', default='')
    parser.add_argument('--speech-backend', choices=['cpu', 'auto', 'cuda', 'scalar'])
    parser.add_argument('--repeats', default=5, type=int)
    args = parser.parse_args()
    if args.repeats < 5:
        parser.error('at least 5 measured runs required')
    run(args)
