"""Cross-modal integration test. Generate files locally; feed only the pixels/PCM and a question."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import time

from PIL import Image, ImageDraw
from contextlib import nullcontext
from verify_http import JOBS, local_server

QUESTION = '“지금입니다”라고 말할 때 화면에는 무엇이 있었어?'
COLORS = {
    'red': ('#ec1414', ('빨', '붉', '적색', 'red')),
    'blue': ('#173dea', ('파란', '파랑', '푸른', '청색', 'blue')),
    'green': ('#00b82a', ('초록', '녹색', '그린', 'green')),
    'yellow': ('#ffdf04', ('노랑', '노란', '황색', 'yellow')),
}
SHAPES = {
    'circle': ('원형', '원 모양', '원입', '동그', '둥근', 'circle', '공 모양'),
    'square': ('사각', '네모', '정방', 'square', 'rectangle'),
    'triangle': ('삼각', '세모', 'triangle'),
}


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def matches(text, target):
    color, shape = target
    text = (text or '').lower()
    found_colors = {name for name, (_, words) in COLORS.items() if any(x in text for x in words)}
    found_shapes = {name for name, words in SHAPES.items() if any(x in text for x in words)}
    if text.rstrip(' .').endswith('원'):
        found_shapes.add('circle')
    return found_colors == {color} and found_shapes == {shape}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exe', type=Path, default=Path('build/multi/DumbRunner.exe'))
    ap.add_argument('--config', type=Path, default=Path('configs/multimodal.json'))
    ap.add_argument('--ffmpeg', type=Path, default=Path('.tools/ffmpeg/bin/ffmpeg.exe'))
    ap.add_argument('--voice', type=Path, default=Path('build/speech-fixtures/ko-19.wav'))
    ap.add_argument('--make-only', action='store_true')
    group = ap.add_mutually_exclusive_group()
    group.add_argument('--demo-only', action='store_true')
    group.add_argument('--images-only', action='store_true')
    ap.add_argument('--http', action='store_true', help='Reuse a local server for all examples')
    a = ap.parse_args()
    root = Path(tempfile.mkdtemp(prefix='av-test-', dir='build'))
    print(root, flush=True)
    images = {}
    for color, (rgb, _) in COLORS.items():
        for shape in SHAPES:
            img = Image.new('RGB', (320, 320), 'white')
            draw = ImageDraw.Draw(img)
            if shape == 'triangle':
                draw.polygon([(160, 45), (45, 262), (275, 262)], fill=rgb)
            elif shape == 'circle':
                draw.ellipse((50, 50, 270, 270), fill=rgb)
            else:
                draw.rectangle((50, 50, 270, 270), fill=rgb)
            path = root / f'i{len(images):02}.png'
            img.save(path)
            images[color, shape] = path
    red, blue = ('red', 'circle'), ('blue', 'square')
    variants = [(red, blue, 4, blue), (blue, red, 4, red), (red, blue, 1, red), (red, blue, None, None)]
    for i, (first, second, at, _) in enumerate(variants):
        if a.images_only:
            break
        # Feed raw RGB frames to the local H.264 encoder. No subtitles or informative filenames.
        cmd = [a.ffmpeg, '-v', 'error', '-f', 'rawvideo', '-pixel_format', 'rgb24',
               '-video_size', '320x320', '-framerate', '10', '-i', 'pipe:0']
        if at is not None:
            cmd += ['-itsoffset', str(at), '-i', a.voice, '-c:a', 'aac']
        cmd += ['-c:v', 'libopenh264', '-b:v', '1M', '-pix_fmt', 'yuv420p', root / f'v{i}.mp4']
        raw = b''.join(Image.open(images[key]).tobytes() * 30 for key in (first, second))
        subprocess.run(cmd, input=raw, check=True)
    if a.make_only:
        return
    cfg = json.loads(a.config.read_text(encoding='utf-8'))
    log = {'exe': sha(a.exe), 'models': {k: v['sha256'] for k, v in cfg.items() if isinstance(v, dict)},
           'config': cfg, 'cases': []}

    def run(path, prompt, target):
        start = time.perf_counter()
        if client:
            job = JOBS + '/' + client.upload(JOBS, path.read_bytes(), {'prompt':prompt})['id']
            r = client.poll(job, 'succeeded', seconds=600)['result']
            client.request('DELETE', job)
        else:
            p = subprocess.run([a.exe, 'analyze', '--config', a.config, '--input', path, '--prompt', prompt],
                               capture_output=True, encoding='utf-8', timeout=600)
            if p.returncode:
                raise RuntimeError(p.stderr)
            r = json.loads(p.stdout)
        elapsed = time.perf_counter() - start
        ids = set(r['evidence_ids'])
        speech = [s for s in r['speech'] if s['id'] in ids]
        frames = [s for s in r['frames'] if s['id'] in ids]
        assert len(ids) == len(speech) + len(frames), 'fabricated evidence'
        if target is None:
            ok = r['answer'] is None and not ids and not r['speech'] and bool(r['frames'])
        else:
            ok = matches(r['answer'], target) and bool(frames)
            if path.suffix == '.mp4':
                ok &= bool(speech) and all(any(s['start_ms'] <= f['pts_ms'] < s['end_ms']
                                                for s in speech) for f in frames)
        log['cases'].append(dict(file=path.name, sha256=sha(path), target=target, result=r,
                                 elapsed_seconds=elapsed, passed=ok))
        (root / 'results.json').write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding='utf-8')
        print(path.name, target, r['answer'], r['evidence_ids'], round(elapsed, 2), ok, flush=True)
        return ok

    with local_server(a.exe, a.config) if a.http else nullcontext() as client:
        demo = [] if a.images_only else [
            run(root / f'v{i}.mp4', QUESTION, target) for i, (_, _, _, target) in enumerate(variants)]
        if not a.demo_only:
            outcomes = {key: run(path, '배경을 제외하고 도형의 색과 모양을 한국어로 짧게 답하세요.', key)
                        for key, path in images.items()}
    if not a.demo_only:
        keys = list(images)
        pairs = [(keys[i], keys[(i + 4) % len(keys)]) for i in range(10)]
        count = sum(outcomes[a] and outcomes[b] for a, b in pairs)
        log['pairs'] = [dict(images=[images[x].name,images[y].name], passed=outcomes[x] and outcomes[y])
                        for x, y in pairs]
        (root / 'results.json').write_text(json.dumps(log, ensure_ascii=False, indent=2), encoding='utf-8')
        print('pairs', count, '/10')
        assert count >= 9, 'visual pair gate'
    assert all(demo), 'synchronization gate'


if __name__ == '__main__':
    main()
