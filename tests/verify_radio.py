"""Exercise the real local-only Worker parser on a private test server, without claiming a job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import time
from urllib.request import Request, urlopen
from urllib.error import HTTPError

from verify_http import Client, ROOT, CHAT


def synthetic_episode():
    """Fixed, locally authored scene with two speakers and distinct evidence blocks."""
    paragraphs = [
        '역 대합실의 오래된 시계가 저녁 여덟 시를 가리켰다. 초침이 열두 시를 지날 때마다 톱니가 헛도는 소리가 났다. '
        '벽에 붙은 폐역 안내문은 비에 젖은 우산들이 스쳐 간 자리마다 푸른 잉크가 번져 있었다. '
        '오늘 막차가 떠나면 이 역에는 더 이상 기차가 서지 않는다. 지민은 매표소 유리에 이마를 대고 승강장 끝을 살폈다.',
        '세 달 전 아버지의 장례를 마친 날, 남매는 아버지가 역무원으로 일할 때 모아 둔 물건들을 둘로 나눴다. '
        '지민은 낡은 회중시계를 챙겼고 동생 준호는 사진첩을 가져갔다. 그날 밤부터 두 사람 모두 먼저 전화를 걸지 않았다. '
        '아버지가 마지막으로 남긴 편지 한 통이 어디로 갔는지, 서로 감추고 있다는 의심을 거두지 못했다.',
        '오후 늦게 역장이 보내온 사진에는 누렇게 바랜 봉투가 찍혀 있었다. 발신인 주소가 있어야 할 자리에 남매의 이름이 나란히 적혀 있었다. '
        '낡은 유실물 보관함을 철거하다가 뒤판 틈에서 발견했다고 했다. 지민은 역장에게 봉투를 건네받자마자 준호에게 사진을 전송했다. '
        '답장은 오지 않았지만 한 시간 뒤 휴대전화 화면에서 읽지 않았다는 표시가 사라졌다.',
        '밖에서 짧은 기적이 울렸다. 안내 방송이 끝나고 철로를 따라 불빛이 움직였다. 지민은 가방에서 표를 꺼내 들었다. '
        '그때 육교 아래에서 회색 코트를 입은 사람이 두 계단씩 뛰어 내려왔다. 젖은 계단에 발을 헛디딘 준호가 난간에 매달렸다. '
        '아무 일도 없다는 듯 손을 흔드는 동생을 보자 지민의 목소리가 자기도 모르게 높아졌다.',
        '지민이 승강장 쪽으로 몸을 내밀어 외쳤다. “뛰지 마, 아직 시간 있어!”',
        '준호가 가쁜 숨을 고르며 다가왔다. 그는 누나가 쥔 봉투를 한참 내려다보다가 코트 안주머니에서 사진첩의 마지막 장을 꺼냈다. '
        '종이 귀퉁이에 붙인 투명 테이프가 들떠 있었다. 그 아래에는 아버지가 만년필로 적은 날짜와 함께 세 사람이 나란히 서 있는 사진이 보였다. '
        '지민이 아버지 손목의 시계를 알아보고 작게 웃었다. 두 사람 사이를 가득 채우던 열차 바퀴 소리가 차츰 잦아들었다.',
        '준호는 봉투의 풀칠이 뜯기지 않은 것을 확인했다. 시선을 사진에 둔 채 누나에게 조심스럽게 물었다. “우리, 이거 같이 읽을까?”',
        '지민은 천천히 고개를 끄덕였다. 두 사람은 마지막 객차에 올라 창가의 빈자리에 나란히 앉았다. '
        '열차가 움직이기 시작하자 창문에 비친 역의 노란 전등이 하나씩 사라졌다. 지민이 봉투를 뒤집어 준호 쪽으로 내밀었다. '
        '평소라면 단번에 봉투 끝을 찢었을 준호가 이번에는 손톱으로 풀칠한 자리를 조금씩 떼어 냈다.',
    ]
    return {
        'blocks': [{'id': f'b{i:02}', 'text': text} for i, text in enumerate(paragraphs, 1)],
        'characters': [{'id': 'c01', 'name': '지민'}, {'id': 'c02', 'name': '준호'}],
        'lines': [
            {'id': 'l01', 'blockId': 'b05', 'text': '뛰지 마, 아직 시간 있어!', 'sourceCharacterId': 'c01'},
            {'id': 'l02', 'blockId': 'b07', 'text': '우리, 이거 같이 읽을까?', 'sourceCharacterId': 'c02'},
        ],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exe', type=Path, required=True)
    parser.add_argument('--config', type=Path, default=ROOT / 'configs/multimodal.json')
    parser.add_argument('--worker-src', type=Path, required=True, help='Path to the local workers/video/src')
    fixtures = parser.add_mutually_exclusive_group()
    fixtures.add_argument('--source', type=Path, help='Optional local test episode input JSON')
    fixtures.add_argument('--episode', action='store_true', help='Use a longer fixed Korean scene with two lines')
    parser.add_argument('--verbose', action='store_true', help='Show raw parsed replies for synthetic inputs only')
    args = parser.parse_args()
    if args.verbose and args.source:
        parser.error('--verbose is restricted to synthetic fixtures')
    sys.path.insert(0, str(args.worker_src.resolve()))
    sys.dont_write_bytecode = True
    from ssulvideo_worker import radio_direction
    assert Path(radio_direction.__file__).resolve().is_relative_to(args.worker_src.resolve())
    print('Worker hash', hashlib.sha256(Path(radio_direction.__file__).read_bytes()).hexdigest(), flush=True)
    cfg = json.loads(args.config.read_text(encoding='utf-8'))
    model = cfg['radio']['id']
    if args.source:
        source = json.loads(args.source.read_text(encoding='utf-8'))
    elif args.episode:
        source = synthetic_episode()
    else:
        source = {'blocks': [{'id': 'b01', 'text': '지민은 기차가 들어오는 것을 보고 급히 외쳤다. "빨리 와!"'}],
                  'characters': [{'id': 'c01', 'name': '지민'}],
                  'lines': [{'id': 'l01', 'blockId': 'b01', 'text': '빨리 와!', 'sourceCharacterId': 'c01'}]}
    print('source', sum(len(b['text']) for b in source['blocks']), 'characters',
          len(source['blocks']), 'blocks', len(source['lines']), 'lines', flush=True)
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    os.environ.update(RADIO_LLM_URL=f'http://127.0.0.1:{port}/v1', RADIO_LLM_MODEL=model)
    client = Client(port)
    cmd = [args.exe.resolve(), 'serve', '--config', args.config.resolve(), '--port', str(port), '--preload', model]
    started = time.perf_counter()
    process = subprocess.Popen(cmd, stdout=subprocess.DEVNULL,
                               creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
    try:
        while time.perf_counter()-started < 900:
            if process.poll() is not None:
                raise RuntimeError('local server stopped before ready')
            try:
                client.request('GET', '/health')
                break
            except OSError:
                time.sleep(0.1)
        else:
            raise TimeoutError('local server did not start')
        # Prepare weights before the Worker's 180 second per-request timer.
        warm = Request(f'http://127.0.0.1:{port}{CHAT}', headers={'Content-Type':'application/json'},
                       data=json.dumps({'model': model, 'max_tokens': 1,
                            'messages': [{'role': 'user', 'content': 'Return a JSON object.'}]}).encode())
        with urlopen(warm, timeout=900) as response:
            assert json.load(response)['choices']
        print('cold load and first token', round(time.perf_counter()-started, 3), 'seconds', flush=True)
        def measured(prompt, data):
            start = time.perf_counter()
            try:
                obj = radio_direction.ask(prompt, data)
            except HTTPError as e:
                error = json.loads(e.read()).get('error', {})
                raise RuntimeError(f"Worker request returned {e.code} {error.get('code')}") from e
            elapsed = time.perf_counter()-start
            if args.verbose:
                print('synthetic reply', json.dumps(obj, ensure_ascii=False), flush=True)
            print('request', list(obj), round(elapsed, 3), 'seconds', flush=True)
            assert elapsed < 180
            return obj
        result = radio_direction.direct_episode(source, complete=measured)
        assert result['scenes'] and all(s['summary'].strip() for s in result['scenes'])
        assert sorted(row['id'] for row in result['lines']) == sorted(row['id'] for row in source['lines'])
        print('Worker validation passed', len(result['scenes']), 'scenes', len(result['lines']), 'lines')
    finally:
        if process.poll() is None:
            process.terminate()
        process.wait(timeout=15)


if __name__ == '__main__':
    main()
