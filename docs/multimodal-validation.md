# DumbRunner 2차 실행 안내와 검증 기록

2026-12-12 · [개발 계획과 합격 기준](multimodal-input-plan.md) · [빌드 전제 조건](../README.md#빌드) · [모델 설정](../configs/multimodal.json)

Windows x64에서 녹음·이미지·동영상을 파일 하나씩 읽는다. 분석 결과에는 답변과 함께 원본 발화, 화면 설명, 확인할 수 있는 시간과 근거 ID가 남는다. 음성·시각·텍스트 모델은 모두 로컬 C++에서 실행한다. Python은 비교 시험에서만 사용한다.

## 첫 실행

저장소 루트에서 실행한다. CPU만 있는 PC는 아래 예시의 `media-cuda`를 `media-cpu`로 바꾼다. CUDA 빌드는 [CUDA 준비 절차](../README.md#빌드)를 먼저 따른다.

```powershell
.\scripts\setup-multimodal.ps1
.\scripts\setup-sample-models.ps1
.\scripts\build.ps1 -Multimodal -BuildDir build/media-cpu
.\scripts\build.ps1 -Multimodal -Cuda -BuildDir build/media-cuda
$dr = '.\build\media-cuda\DumbRunner.exe'
& $dr inspect .\models\whisper-tiny-Q8_0.gguf
& $dr inspect .\models\mmproj-Qwen3.5-0.8B-F16.gguf
```

- 샘플 설치는 [고정 리비전 3개](multimodal-input-plan.md#roadmap)만 받는다. 합계 783,485,440바이트다. 파일이 이미 있으면 SHA-256을 대조한다. `-VerifyOnly`는 다운로드하지 않는다. 9B 라디오 모델은 선택 사항이다.
- [의존성 준비](../scripts/setup-multimodal.ps1)는 nlohmann/json 3.12.0과 cpp-httplib 0.70.0을 해시로 확인한다. [FFmpeg 준비](../scripts/setup-ffmpeg.ps1)는 8.1.4 LGPL shared SDK를 사용한다. 고정된 배포 파일이 만료되면 `setup-multimodal.ps1 -HeadersOnly`와 `setup-ffmpeg.ps1 -Latest`로 현재 8.1 계열을 준비한 뒤 시험을 다시 실행한다. 실행 파일을 옮길 때는 같은 폴더의 DLL 5개와 FFmpeg 라이선스도 함께 둔다.
- 각 모델의 배포 페이지에 표시된 라이선스는 Apache-2.0이다. 재배포 전 [Whisper 변환본](https://huggingface.co/handy-computer/whisper-tiny-gguf), [0.8B 본체와 시각 투영층](https://huggingface.co/unsloth/Qwen3.5-0.8B-GGUF), [9B 후보](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF)의 리비전과 고지 파일을 확인한다. 모델과 SDK는 Git에서 제외한다.

### 명령행

```powershell
& $dr transcribe --input .\meeting.wav --model whisper-ko --language ko --response-format verbose_json
& $dr analyze --input .\meeting.wav --prompt '다음 회의는 언제야?'
& $dr analyze --input .\question.wav --task voice_chat
& $dr analyze --input .\drawing.png --prompt '어떤 물체가 보여?'
& $dr analyze --input .\scene.mp4 --prompt '4.5초에 무엇이 보이나요?'
& $dr analyze --input .\scene.mp4 --prompt '“지금입니다”라고 말할 때 화면에는 무엇이 있었어?' --json .\result.json
& $dr analyze --input .\scene.mp4
```

`transcribe`는 영상에서도 오디오만 읽는다. 전사 `json`은 `text` 한 필드만 돌려준다. `verbose_json`의 `segments[].start`와 `end`는 **초**다. `analyze`는 질문이 있으면 `qa`, 없으면 `summary`를 사용한다. 녹음 자체가 질문일 때는 음성 파일에 `voice_chat`을 명시한다. `--json`은 새 파일을 지정한다.

분석 결과의 시간은 **밀리초**다. `evidence_ids`의 `s1`을 `speech[].id`에서 찾아 `[start_ms, end_ms)`를 재생하고 `f1`을 `frames[].id`에서 찾아 `pts_ms`의 화면을 확인한다. `requested_ms`는 사용자가 요청한 시각이다. 가변 프레임률에서는 실제로 표시 중인 프레임이 더 일찍 시작할 수 있다.

- `no_audio_track`은 트랙 자체가 없음을, `no_speech`는 인식된 발화가 없음을 뜻한다. 화면은 계속 분석한다. 발화와 화면을 연결할 수 없으면 `answer`가 `null`이고 근거는 빈 배열이며 `insufficient_evidence`의 `reason`에 이유가 있다.
- `observations`를 따로 저장할 필요 없이 `frames[].observation`에서 각 화면의 설명을 확인한다. `palette`는 원본 RGB 표본에서 자주 나타난 색이다. 단순한 두 색 그림에서 색과 모양을 함께 물으면 테두리를 제외한 색을 측정하고 모양을 시각 모델로 읽는다. 이때 `metrics.foreground_color_source`는 `rgb`다.
- 시간 질문은 한 시점의 숫자와 초 단위, 발화 동시성 질문은 “말할 때” 등 인식 가능한 표현을 사용한다. 발화 문구를 따옴표로 감싸면 일치 여부를 확인하기 쉽다. 같은 말이 여러 번 나오거나 긴 발화 속 특정 단어의 시각을 확정할 수 없으면 판단을 보류한다. 장면의 앞뒤를 비교하려면 “처음과 마지막에 무엇이 달라졌어?”라고 묻는다.
- 동영상 요약은 반복되는 화면 설명을 합친 뒤 남은 발화·화면이 4개 이내이고 표시할 내용이 1,200바이트 이내이면 원문을 시간순으로 묶는다. `summary_method=timeline`으로 표시한다. 더 긴 입력은 언어 모델에서 문맥 예산에 따라 나누고 선택된 원문을 다시 읽는다. 시각은 관찰한 프레임을 뜻하며 실제 장면이 전환된 순간과 다를 수 있다.
- `voice_chat`의 근거는 **질문을 담은 녹음 구간**이다. `evidence_scope=question`과 `unverified_answer`를 확인한다. 소형 모델이 교통수단을 지정하지 않은 이동 시간 질문에 잘못된 거리를 답한 사례가 있었다. 수치와 외부 사실은 직접 확인해야 한다. 지나치게 반복되거나 빈 답변은 `invalid_voice_reply`로 알린다. “영어로 번역해 줘” 같은 명시적 번역 요청은 대상 언어에 맞춰 처리하되 인식된 원문은 보존한다.

## 로컬 서버

기본 설정은 `configs/multimodal.json`이다. 다른 파일은 CLI와 서버 모두 `--config`로 지정한다. 모델 경로는 설정 파일 기준이다. `serve`는 루프백에서만 수신한다. 다음 예시는 PowerShell 7 기준이다.

```powershell
& $dr serve --host 127.0.0.1 --port 1234
```

다른 터미널에서 실행한다.

```powershell
$base = 'http://127.0.0.1:1234'
Invoke-RestMethod "$base/health"
Invoke-RestMethod "$base/v1/models"
$chat = @{
    model = 'qwen35-small'
    messages = @(@{ role = 'user'; content = '한국의 수도는?' })
    temperature = 0
    max_tokens = 32
} | ConvertTo-Json -Depth 5
Invoke-RestMethod "$base/v1/chat/completions" -Method Post -ContentType 'application/json' -Body ([Text.Encoding]::UTF8.GetBytes($chat))

$form = @{
    file = Get-Item .\meeting.wav
    model = 'whisper-ko'
    language = 'ko'
    response_format = 'verbose_json'
}
Invoke-RestMethod "$base/v1/audio/transcriptions" -Method Post -Form $form

$job = Invoke-RestMethod "$base/dr/v1/analyses" -Method Post -Form @{
    file = Get-Item .\scene.mp4
    prompt = '“지금입니다”라고 말할 때 화면에는 무엇이 있었어?'
}
$url = "$base/dr/v1/analyses/$($job.id)"
do {
    Start-Sleep -Milliseconds 500
    $state = Invoke-RestMethod $url
} while ($state.status -in 'queued','running')
$state | ConvertTo-Json -Depth 12
Invoke-RestMethod $url -Method Delete
```

| 경로 | 동작 |
|---|---|
| `GET /health`, `GET /v1/models` | 서버 준비 상태와 등록 목록을 확인한다. `ready`는 파일 존재 여부이며 실제 로드 시 해시와 구조를 검증한다. `resident`는 캐시에 유지 중인 모델을 가리킨다. GPU 상주량은 `resident_gpu_bytes`로 확인한다. |
| `POST /v1/chat/completions` | 선택적 system 한 건과 user 한 건, 온도 0~2, `seed`, `max_tokens` 또는 `max_completion_tokens`를 지원한다. 스트리밍·도구·이전 대화는 받지 않는다. `response_format`의 `type`이 `json_object`이면 정상 종료한 출력이 JSON 객체인지 확인한다. `finish_reason=length`이면 잘린 결과다. |
| `POST /v1/audio/transcriptions` | multipart의 `file`과 `model`이 필수다. 기본 언어는 `ko`, 기본 형식은 `json`이다. |
| `POST /dr/v1/analyses` | multipart 파일 한 개와 선택적 `prompt`, `task`, `language`를 받는다. HTTP 202로 작업 ID를 반환한다. |
| `GET /dr/v1/analyses/{id}` | `status`, `stage`, `completed`와 성공 시 `result`, 실패 시 `error`를 반환한다. `completed`는 인식한 발화 수와 처리한 화면 수의 합이다. |
| `DELETE /dr/v1/analyses/{id}` | 대기 중인 요청은 제거하고 실행 중인 요청은 안전한 경계에서 중단한다. 종료 후 같은 요청을 보내면 저장된 결과를 지운다. |

### 실행 한도와 자원

- PCM WAV, H.264 MP4와 선택적 AAC 트랙, PNG·JPEG를 시험 대상으로 삼았다. 파일은 100 MiB, 길이는 300초, 한 화면은 2,073,600픽셀과 한 변 8,192픽셀, 디코딩은 영상 18,000장과 패킷 150,000개로 제한한다. 선택한 RGB 버퍼의 총 한도는 160 MiB다. 10초마다 시작·끝·간격·장면 전환으로 6장과 요청 시각 또는 발화 재확인용 최대 2장을 고르고 중복 PTS를 제거한다. 30초 음성 창과 영상 프레임은 공통 시작 시각을 사용한다.
- HTTP는 `Content-Length`가 있는 본문을 받는다. 파일명·서버 경로·외부 URL을 열지 않는다. 업로드는 메모리에만 있고 종료 시 해제한다. 추론은 한 번에 한 건이고 대기는 기본 4건이다. 완료 기록은 최대 128건이며 기본 600초 뒤 만료된다. 기본 요청 제한은 대기 포함 1,800초, 개별 디코딩 제한은 120초다. 프로세스를 재시작하면 기록이 사라진다.
- 잘못된 입력은 400, 없는 모델이나 작업은 404, 용량 초과는 413, 미지원 형식은 415, 음성 누락이나 잘못된 모델 출력은 422, 대기열 초과는 429로 구분한다. 비동기 접수 이후의 실패는 조회 결과의 `error.status`를 확인한다. 원본과 추론 내용은 콘솔 로그에 남기지 않는다. 클라이언트가 받은 JSON에는 실제 내용이 들어 있다.
- 등록한 `text`와 `vision`은 같은 리비전이어야 한다. 0.8B 전용 투영 폭은 1,024다. `sha256`은 주 파일에 적용한다. 분할 GGUF는 두 번째 조각부터, Safetensors 인덱스는 참조하는 모든 조각에 대해 같은 폴더의 파일명을 키로 하는 `shard_sha256` 객체를 추가한다. 로드 동안 파일을 읽기 전용으로 잡고 해시 검사 중에도 취소를 확인한다. Safetensors는 시각 인코더의 지정된 텐서 배치를 지원한다.
- `backend`는 모델별로 `auto`, `cpu`, `scalar`, `cuda`를 선택한다. 기본 GPU 여유분은 512 MiB다. [상주 설정](pipelines.md)에 따라 언어 세션, 음성 인식기, 시각 인코더를 재사용한다. 시각 인코더와 0.8B 언어 세션은 함께 사용한다. 인코더는 큰 행렬 곱을 CUDA로 보내며 작은 연산과 attention은 CPU에서 처리한다. `auto`는 GPU 타일·층 수를 줄이거나 CPU로 전환할 수 있다.
- `metrics`와 `dr_metrics`의 시간은 ms, 전송량과 메모리는 바이트다. `total_ms`는 대기 시간을 제외한다. `queue_ms`, `text_load_ms`, 전처리와 모델별 로드·추론 시간을 따로 본다. `process_peak_ram_bytes`는 프로세스 시작 후 최대 작업 집합, `peak_gpu_allocated_bytes`는 동시에 사용한 언어 풀과 인코더 임시 버퍼의 최대 합이다. 드라이버와 다른 프로그램을 포함한 장치 사용량은 모델 로드 시점의 `gpu_used_at_model_load_bytes`다. `h2d_bytes`와 `d2h_bytes`는 추론 중 전송량이며 초기 가중치 적재는 별도다.

## 무엇을 확인했는가

Windows x64에서 멀티모달 빌드의 CTest를 실행해 CPU 14/14건, CUDA 15/15건이 통과했다. 이 시험은 실제 가중치가 없어도 실행된다. 아래 모델·Worker 시험은 별도로 실행했다.

### 전사와 시간축

- 평가 입력은 Windows의 Microsoft Heami Desktop으로 합성한 한국어 20건, 잡음 2건, 30초 경계 1건, 무음 5건이다. 숫자와 인명을 포함한다. [평가 도구](../tests/evaluate_speech.py)는 한글 NFC 정규화 후 공백과 문장부호를 제거하고 문자 단위 편집 거리를 계산한다. 깨끗한 발화에서 250자 중 15자 오류로 **CER 6.0%**였다. 전사 누락과 무음 오인식은 각각 0건이었다. 잡음 두 건과 30초에 걸친 문장도 정답과 일치했다.
- [독립 NumPy FP64 디코더](../tests/verify_speech_cer.py)가 같은 Q8_0 파일로 생성한 20건의 정규화 텍스트가 모두 일치했다. CER 차이는 0.00%p다. CPU 빌드와 자동 배치에서도 28건의 텍스트가 모두 같았다. CPU 실행 시 깨끗한 발화의 인식 중앙값은 2.02초, RTF 중앙값은 0.78이었다. 매번 새 프로세스를 시작한 시간까지 포함하면 2.99초와 1.04였다.
- 10ms 창에서 −50dBFS를 넘는 음량으로 추정한 발화 경계 40개의 절대오차 중앙값은 130ms였다. 별도로 25ms 단위의 파형을 눈금과 함께 읽어 [시작·끝 표시](../tests/data/ko-heami-waveform-ms.json)를 만들었다. 이 표시에 대한 CPU 결과는 중앙값 117.5ms, 최대 225ms였다. `--manual-labels`가 WAV의 해시를 대조한다. 두 값 모두 합성 음성에 대한 측정이며 실제 녹음과 사람의 청취 평가가 필요하다.
- 마지막 소리 뒤로 500ms 이상 진폭이 0.00001 미만이면 마지막 소리 이후 120ms만 남긴다. “지금입니다”의 WAV 구간은 0~985ms, 오디오를 800ms 늦춘 H.264/AAC MP4는 736~1,840ms였다. 네 경계와 자동 정답의 최대 차이가 보정 전 770ms에서 210ms로 줄었다. 코덱과 음성 인식을 포함하는 이 시험은 디코더 자체의 PTS 검산과 구분한다.

### 시각 입력과 발화 연결

| 6초짜리 합성 영상 | 기대한 변화 | 확인한 결과 |
|---|---|---|
| 빨간 원에서 파란 사각형으로 바뀌고 4초 뒤 음성이 시작 | 발화 당시의 파란 사각형 | 전사 `s1` 3,936~5,040ms와 파란 정사각형 `f5` 4,400ms |
| 동일한 음성에서 두 화면의 순서만 반전 | 빨간 원으로 바뀜 | 같은 발화와 빨간 원의 프레임 인용 |
| 화면은 그대로 두고 음성을 1초로 이동 | 빨간 원으로 바뀜 | 앞쪽 발화와 빨간 원의 프레임 인용 |
| 음성 트랙 제거 | 특정 시각을 지목할 수 없음 | 화면 관찰은 남고 `answer=null`, 인용 0건 |

[시험 스크립트](../tests/verify_multimodal.py)는 색 4개와 도형 3개의 조합으로 PNG 12장을 만든다. 색과 모양을 모두 맞힌 이미지가 12/12였고, 미리 정한 10쌍에서 두 그림을 모두 맞힌 쌍은 **10/10**이었다. 서로 다른 두 색이나 두 모양을 함께 답하면 오답으로 처리한다. 같은 이미지가 다른 쌍에도 포함되므로 20개의 독립 표본으로 볼 수 없다.

최초 모델 단독 질의에서는 노란 도형을 빨간색으로 답해 5/10에 그쳤다. 색 정보 전체를 프롬프트에 덧붙이면 색 목록만 되풀이하기도 했다. 현재는 한 색이 테두리의 80% 이상을 차지하고 주요 두 색이 표본의 95% 이상인 단순 그림에서만 전경색 측정을 쓴다. 모양이 빠지면 같은 시각 특징을 사용해 한 번 더 질문한다. 사진, 여러 물체가 섞인 화면, 자막 판독, 프레임 사이의 빠른 움직임은 이 시험으로 성능을 판단할 수 없다.

### 질문과 답변의 검증 범위

[HTTP 질의 시험](../tests/verify_queries.py)에서 8개 사례가 각각의 판정 기준을 통과했다. 실행한 CUDA 빌드의 SHA-256은 `d8f57803833d9a22e9788c22e8ac0f74b70c7b2c18e3309dbc434bf87930da55`다.

| 입력 | 확인한 동작 |
|---|---|
| 6초 무음 영상의 처음과 마지막 비교 | 0ms의 빨간 원과 5,900ms의 파란 사각형을 인용했다. 요약에서는 중복 화면을 생략하고 두 상태를 시간순으로 제시했다. |
| 같은 영상의 4.55초 화면 | 요청한 4,550ms와 그때 표시 중이던 프레임의 실제 PTS 4,500ms를 구분했다. |
| 영상 밖의 7초 또는 원본에 없는 “종료” 발화 | 두 경우 모두 `answer=null`, 빈 인용 목록, `insufficient_evidence`를 반환했다. |
| 녹음 속 회의 시간 | “오후 3시입니다.”와 그 내용을 말한 발화 `s1`을 반환했다. |
| 말로 요청한 영문 번역 | “내일 다시 만나요”에 “I will see you again tomorrow.”로 답했다. 앞부분의 요청을 받아쓸 때 “줘”를 “저원”으로 잘못 인식한 내용도 원문 전사에 남아 있다. |

녹음을 질문으로 사용하는 `voice_chat`은 인용 범위를 `evidence_scope=question`으로 표시한다. 서울에서 부산까지 걸리는 시간을 물은 시험에서 0.8B 모델이 거리와 소요 시간을 잘못 답했다. 이 항목의 자동 검사는 음성 인식 결과와 질문의 연결, `unverified_answer` 경고, 출력 반복 여부만 판정한다. 일반 지식의 정확도를 측정하려면 별도의 정답 자료가 필요하다.

### 수치 및 복구 시험

| 항목 | 확인한 내용 |
|---|---|
| Whisper | 로그 멜 최대 절대오차 5.88×10⁻⁶. 고정 토큰 접두사 4개와 어휘 51,865개의 점수에서 CPU 최대 8.72×10⁻⁵, CUDA 최대 7.39×10⁻⁵. 각 단계 상위 5개 순서 일치 |
| 음성 인코더 패딩 | 실제 발화 영역 최대 약 4.01×10⁻⁴. 4.73초 샘플의 8.12초 패딩에서 최대 0.005232가 관찰됐다. 전체 RMSE 약 1.76×10⁻⁵. 활성 구간과 패딩의 허용 오차를 별도로 기록한다. |
| 시각 인코더 | 192×128을 96×64로 조정한 뒤 24패치에서 6×1,024 특징 생성. NumPy·Pillow와 15단계를 비교했다. 11번 블록 최대 절대오차 약 0.01862, 상대 L2 약 1.22×10⁻⁵. 최종 특징 최대 절대오차 약 1.58×10⁻⁵, 상대 L2 약 8.36×10⁻⁶ |
| Safetensors | 같은 시각 GGUF의 학습 텐서 153개를 두 조각으로 변환해 15단계 출력을 대조했다. 동일 가중치의 로더 호환성 시험이다. 별도의 외부 체크포인트는 시험하지 않았다. |
| 시각 토큰과 위치 | 언어 모델 24층 CUDA와 CPU에서 같은 특징, FP32 KV로 어휘 248,320개를 비교했다. 첫 점수 최대 차이 2.20×10⁻⁵, 다음 토큰 2.44×10⁻⁵, 격자 축 교환 1.94×10⁻⁵ 이내. 세 경우 모두 상위 5개 ID와 순서가 일치했다. |
| 긴 입력과 잘못된 근거 | [고정 토큰 예산 시험](../tests/evidence_test.cpp)이 12개 원문을 3개 묶음으로 나눈다. 각 묶음에서 선택한 원문을 시간순으로 재조회하고 허위·미선택 ID, 잘린 JSON, 빈 답변을 거부한다. |
| HTTP | CLI와 같은 greedy ID, A→B→A와 20회 반복, 이미지 답변·프레임 일치, 중복 파일 및 손상 입력, 대기열 초과, 대기·실행 취소, 결과 삭제·만료 후 정상 요청을 확인했다. |
| 메모리 부족 | 실제로 메모리를 소진하지 않고 여유분을 장치 용량보다 높게 설정했다. 명시적 CUDA 요청은 503과 `out_of_memory`를 반환했고 다음 자동 배치 요청은 같은 서버에서 GPU 층 0개로 성공했다. 임시 폴더와 작업 폴더에 파일이 남지 않았다. |
| 기존 텍스트 | Qwen2, Qwen3.5, Ministral 토크나이저가 각각 138/138건을 통과했다. 9B는 CUDA 32층, 14B는 CPU 14층과 CUDA 26층으로 검사했다. CPU 기준 상위 5개 토큰과 순서가 모두 같았고 평균 절대오차는 각각 1.20×10⁻⁵, 6.38×10⁻⁵ 이내였다. 두 모델에서 채팅, 128토큰 입력과 연속 32회 디코딩 및 전송량 검사를 통과했다. |

### 썰라디오

```powershell
& $dr serve --preload local-korean-model --port 1234
```

라디오 Worker의 `RADIO_LLM_URL`은 `http://127.0.0.1:1234/v1`, `RADIO_LLM_MODEL`은 `local-korean-model`이다. 별도의 Qwen3.5-9B Q4_K_M을 [설정](../configs/multimodal.json)에 등록했다. `--preload`는 모델 로드와 해시 검사를 완료한 뒤 HTTP 수신을 시작한다. 다른 언어 모델로 교체하면 라디오 요청에서 다시 불러온다.

[Worker 시험](../tests/verify_radio.py)은 실제 `radio_direction.ask`와 `direct_episode`를 로컬에서 호출한다. Worker의 요청당 180초, 응답 최대 4,000,000바이트, 요약과 대사 ID·화자·강도·근거·검토 필드 검사를 그대로 사용했다. 별도 원격 작업을 수신하거나 결과를 업로드하지 않았다. 시험한 `radio_direction.py`의 SHA-256은 `ae66f436ab15487f3397ca8da114b6ac7b47ac1903f79b9d2025630a1e1661c5`다.

| 합성 원고 | 최초 적재와 첫 토큰 | 장면 요약 | 대사 연출 | Worker 결과 |
|---|---:|---:|---:|---|
| 34자, 1블록, 대사 1건 | 84.37초 | 28.76초 | 79.22초 | 1장면, 대사 1건 통과 |
| 1,222자, 8블록, 대사 2건 (`--episode`) | 65.40초 | 97.67초 | 92.94초 | 1장면, 대사 2건 통과. 근거 블록은 각각 `b05`, `b07` |

초기에는 필수 문자열이 누락되거나 대사가 두 건일 때 JSON 구문이 깨졌다. 라디오의 대사 연출 요청에는 필드별 자료형과 예시를 추가하고 `{"lines":[`로 출력을 시작한다. 2차 시험 당시에는 [생성 루프](../src/service/generation.cpp)가 JSON 구문을 깨는 토큰을 제외하고 같은 점수 분포에서 다시 선택했다. 대사 ID와 지시문, 근거는 모델이 생성했다. 완성된 객체에서 생성을 종료하며 길이 제한으로 잘린 결과는 Worker가 거부한다.

[3차 회귀 시험](multimodal-generation-validation.md)에서 대사 누락이 재현돼 [라디오 전용 출력 제약](../src/service/direction.h)을 추가했다. 현재 요청의 대사 수와 순서, ID, 근거 블록을 고정한다. 원고에 지정된 등록 화자는 유지하며 미등록 화자는 `null`과 검토 표시를 사용한다. 모델은 청자·의도·감정·연기 지시와 0~5 범위의 강도를 생성한다. 표의 측정값은 변경 전 결과다.

**라디오 연동은 실험용이다.** 긴 예시에서 준호가 스스로 난간을 잡은 사건을 모델이 지민이 구조한 것으로 요약했다. 형식 검사를 통과해도 원고와의 사실 일치는 별도 검토가 필요하다. 온도 0.25에서 실행마다 내용이 달라질 수 있다. 실제 회차 분량의 원고는 `--source`로 추가 검증해야 한다.

### GTX 1070에서의 전체 요청 시간

Windows x64, 논리 프로세서 4개, RAM 28,587 MiB, GeForce GTX 1070 8 GiB, CUDA 12.9, MSVC 19.38에서 같은 6초 영상을 로컬 HTTP로 측정했다. 첫 요청 후 2회 준비하고 5회의 중앙값을 구했다. 두 설정 모두 8개 프레임 중 연속해서 같은 픽셀은 재사용해 언어 모델을 3번 실행했다. 화면 인코더의 큰 행렬 곱과 언어 모델 24층은 CUDA에서 실행했다.

| 측정 항목 | CPU 전사 · 기본값 | 전사 자동 배치 |
|---|---:|---:|
| 첫 요청 | 22.85초 | 38.83초 |
| 준비 후 5회 중앙값 | 16.24초 | 16.59초 |
| 최솟값~최댓값 | 12.57~19.24초 | 14.93~34.44초 |
| 원본 1분으로 환산한 시간 | 162.42초 | 165.86초 |
| 음성 추론 RTF | 1.17 | 1.25 |
| 대기 / 음성 디코딩 / 영상 디코딩 | 0.031 / 1.71 / 7.49ms | 0.022 / 1.97 / 9.18ms |
| 음성 / 시각 / 언어 모델 로드 | 0.87 / 2.40 / 0초 | 0.93 / 2.14 / 5.28초 |
| 음성 추론 / 화면 관찰 | 1.94 / 10.31초 | 2.08 / 7.17초 |
| 관찰별 첫 토큰 지연 / 생성 속도 | 851ms / 80.0토큰/초 | 824ms / 92.3토큰/초 |
| 최대 프로세스 RAM / GPU 할당 | 1,234 / 656 MiB | 1,041 / 656 MiB |
| 요청당 CPU→GPU / GPU→CPU | 1,320.3 / 248.3 MiB | 1,459.9 / 351.5 MiB |

각 단계의 중앙값은 별도로 계산했다. 시간 이외의 결과가 매회 동일한지 해시로 확인했다. 반복 중 CPU 전사는 언어 세션을 재사용했고 GPU 전송량도 적었다. 측정 편차가 커서 0.35초 차이만으로 일반적인 속도 우위를 판단하기 어렵다. 1분 환산은 짧은 합성 파일 기준이며 실제 1분 영상을 처리한 값은 아니다.

측정 시점 실행 파일의 SHA-256은 `e4f9339d302fe8eb39c37fcb9c87245858134b6c7d6638af5d8045a62b955b05`, 입력은 `55b0ddd4b3d76e431a07b9c12277ae81c2325f436cff16a7d726f89d14561297`이다. 이후 짧은 영상 요약, 음성 질문과 라디오 JSON 처리를 수정했다.

## 시험을 다시 실행하는 법

일반 빌드는 실제 가중치가 없어도 CTest를 실행한다. FFmpeg가 있는 환경에서는 90도 회전·가변 프레임률 MP4, 무음 영상, PNG, JPEG를 생성해 복원한다. `ffprobe`에서 오디오 스트림의 시작은 778ms, 실제 톤은 AAC 지연을 거쳐 800ms였다. 1,625ms에 표시되는 프레임의 PTS는 1,500ms, 다음 프레임은 1,800ms다.

실제 모델 시험에는 Python 3.11 이상, NumPy, Pillow를 사용했다. SAPI 음성 생성을 위해 PowerShell 7과 Microsoft Heami Desktop이 필요하다. 토크나이저 대조 자료의 이름과 해시는 [검사 스크립트](../tests/verify_tokenizers.py)에서 확인한다. 각 명령은 저장소 루트에서 실행한다.

```powershell
$bin = '.\build\media-cuda'
$dr = "$bin\DumbRunner.exe"
ctest --test-dir $bin --output-on-failure
python tests/verify_http.py --exe $dr --memory-test
python tests/verify_vision.py --exe "$bin\vision_test.exe" --cuda --safetensors
& "$bin\vision_test.exe" --logits models/Qwen3.5-0.8B-Q4_K_M.gguf models/mmproj-Qwen3.5-0.8B-F16.gguf
pwsh -File scripts/make-speech-fixtures.ps1
python tests/verify_whisper.py --runner "$bin\whisper_test.exe" --backend cuda
python tests/evaluate_speech.py --runner $dr --require-targets
python tests/verify_speech_cer.py --report build/speech-evaluation.json
python tests/verify_speech_media.py --runner $dr
python tests/verify_multimodal.py --exe $dr --http
```

`verify_multimodal.py`가 출력한 `build/av-test-*` 폴더에 합성 이미지·영상과 `results.json`이 생긴다. `--demo-only`는 영상 4건만 검사한다. `--make-only`는 추론 없이 시험용 입력 파일만 만든다. `--http`를 생략하면 새 CLI 프로세스로 검사한다. 아래 명령은 가장 최근 시험 중 시연 영상이 있는 폴더를 사용한다.

```powershell
$samples = (Get-ChildItem build -Directory -Filter 'av-test-*' |
    Where-Object { Test-Path (Join-Path $_.FullName 'v0.mp4') } |
    Sort-Object LastWriteTime -Descending | Select-Object -First 1).FullName
python tests/verify_queries.py --exe $dr --samples $samples
$question = '“지금입니다”라고 말할 때 화면에는 무엇이 있었어?'
& $dr analyze --input "$samples\v0.mp4" --prompt $question
python tests/benchmark_media.py --exe $dr --input "$samples\v0.mp4" --prompt $question --speech-backend cpu
python tests/benchmark_media.py --exe $dr --input "$samples\v0.mp4" --prompt $question --speech-backend auto
python tests/verify_tokenizers.py "$bin\gguf_test.exe"
python tests/verify_models.py --exe $dr
```

- [수치 검산](../tests/verify_whisper.py)과 [인코더 검산](../tests/verify_vision.py)은 중간 계산을 비교한다. [전사 평가](../tests/evaluate_speech.py)에 `--manual-labels tests/data/ko-heami-waveform-ms.json`을 추가하면 해당 WAV의 파형 표시와 대조한다. 합성기 버전이 달라져 해시가 바뀌면 같은 표시를 재사용하지 않는다.
- [기존 실제 텍스트 회귀](../tests/verify_models.py)는 Qwen3.5-9B와 Ministral 3 14B가 모두 있어야 한다. 라디오 시험은 별도 저장소의 `workers/video/src` 경로를 `$workerSrc`에 넣고 `python tests/verify_radio.py --exe $dr --worker-src $workerSrc --episode`로 실행한다. `--source`로 로컬 시험 원고를 지정할 수도 있다.
- `build/speech-evaluation.json`, `build/speech-cer-reference.json`, `build/av-test-*/results.json`, `build/media-bench-*/measurements.json`에서 설정·해시·측정값을 확인한다. 시험용 미디어와 결과 파일은 Git에 추가하지 않는다.

## 한계

배치 1, 파일 한 개, 미리 등록한 모델 조합을 기준으로 한다. 단어별 시각, 화자 분리, 실시간 마이크·카메라, 프레임 사이의 움직임 추적은 제공하지 않는다. 0.8B 모델은 인식한 자료의 의미를 잘못 해석할 수 있다. 근거 ID 검사는 해당 자료가 실제로 존재하는지만 보장한다. 결과를 사용하기 전에 원문과 원본 화면을 확인한다.

음성 합성, 이미지·영상 생성, 범용 컴파일러와 실제 NPU 지원은 [후속 연구](multimodal-input-plan.md#generation)에 속한다. 이번 구현에는 해당 생성 API가 없다.
