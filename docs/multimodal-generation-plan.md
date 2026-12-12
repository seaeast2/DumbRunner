# DumbRunner 3차 개발 계획서 — 음성·이미지·영상 생성

2026-12-12 작성 · [2차 계획서 9절](multimodal-input-plan.md#generation) · [2차 실행·검증 기록](multimodal-validation.md) · [1차 런타임 설계](llm-runner-design.md)

**목표는 Windows x64의 DumbRunner가 한국어 대사를 WAV로, 장면 설명을 PNG로, 첫 이미지와 움직임 지시를 짧은 MP4로 직접 생성하는 것이다.** CLI와 로컬 HTTP 서버에서 같은 C++ 추론 코드를 사용한다. 썰만툴 Worker는 기존 결과와 비교해 합격한 기능부터 개별 전환한다.

아래 명령, API, 모델 별칭, 성능 목표는 개발 시점의 제안이다. 현재 지원 범위와 검증 결과는 [3차 실행·검증 기록](multimodal-generation-validation.md)에서 확인한다.

[개발 순서](#roadmap) · [음성](#speech) · [이미지](#image) · [영상](#video) · [CLI와 API](#api) · [장치와 컴파일러](#hardware) · [출시 기준](#tests)

## 1. 첫 시연과 개발 범위

첫 시연에는 **비가 갠 작은 역에서 노란 기차가 오른쪽으로 출발하는 장면**을 쓴다. 세 결과를 따로 내려받아 검사할 수 있어야 한다.

| 순서 | 입력 | 생성 결과와 확인 방법 |
|---|---|---|
| 1. 음성 | “비가 그쳤어요. 이제 출발합니다.”, 한국어 화자, 차분하게 읽으라는 지시 | `line.wav`를 들어 문장 누락과 끊김을 확인한다. 2차 `transcribe`로 발음 오류 후보를 찾는다. |
| 2. 이미지 | 비가 갠 역, 화면 왼쪽의 노란 기차, 오른쪽의 빈 선로 | `station.png`에서 색·위치·구도를 확인한다. 색 지시만 바꾼 대조군도 만든다. |
| 3. 영상 | 위 PNG와 “카메라는 고정하고 기차가 오른쪽으로 천천히 출발한다.” | `shot.mp4`의 처음·중간·끝을 비교해 기차의 외형과 진행 방향을 검증한다. 반대 방향 지시와 정지 지시를 대조한다. |
| 4. 결합 | WAV와 무음 MP4 | Worker가 음성을 얹고 필요하면 마지막 화면을 연장한다. 완성본을 2차 `analyze`로 다시 열어 발화 시각과 화면을 확인한다. |

음성은 사전 등록된 화자의 TTS, 이미지는 텍스트 기반 단일 배경, 영상은 한 장에서 시작하는 짧은 클립(I2V)부터 지원한다. 텍스트만 주어진 영상 요청은 이미지 생성 후 I2V를 호출하는 두 단계로 구성한다. 첫 이미지를 저장해 영상만 다시 시도할 수 있다. 음성 복제, 모델 학습, 실시간 스트리밍, 립싱크, 장편 영상 및 여러 장면의 자동 편집은 후속 범위다.

<a id="roadmap"></a>
## 2. 개발 순서와 완료 조건

| 단계 | 주요 작업 | 다음 단계로 넘어가는 기준 |
|---|---|---|
| 0. 기준 고정 | Worker 리비전·모델·라이브러리·입력·난수·출력을 고정한다. GTX 1070에서 쓸 수 있는 RAM·VRAM과 디스크를 측정한다. | 모델마다 독립적으로 재생할 기준 자료와 구성 요소별 필요 용량이 있다. 이미지 체크포인트의 확정 여부를 기록한다. |
| 1. 공용 생성 경로 | 모델 묶음 등록, 자원 계획, 작업 취소, 바이너리 응답, WAV·PNG·MP4 기록을 구현한다. | 모델 없이 고정 파형·색상표·프레임을 기록하고 다시 읽는다. 취소와 저장 공간 부족 시 미완성 파일이 남지 않는다. |
| 2. 음성 생성 | Qwen3-TTS의 텍스트 처리, 음성 코드 예측, 파형 복원과 `/v1/audio/speech`를 연결한다. | 한국어 한 줄과 420자 경계 시험을 통과하고 Worker가 생성된 WAV로 합성을 마친다. **첫 사용 가능 버전**이다. |
| 3. 이미지 생성 | 체크포인트 하나에 대해 텍스트 인코더, 확산 반복, VAE와 `/v1/images/generations`를 구현한다. | 고정 잡음으로 단계별 수치를 대조하고 Worker의 배경·표지·썸네일 조합을 검증한다. |
| 4. 영상 생성 | SkyReels의 첫 화면 조건, 시공간 Transformer, 영상 VAE, `/v1/videos`와 결과 조회를 구현한다. | 9프레임부터 검사한다. 지원 장치에서 1초·4초 클립을 생성하고 재생·일관성·취소 검사를 통과한다. |
| 5. 통합·최적화 | 세 모델의 순차 실행, Worker 기능별 전환·복구, CPU·CUDA 비교, 컴파일러 실험을 수행한다. | 첫 시연을 재현하고 기능별 지원 장치, 품질, 시간, 메모리와 미달 항목을 공개한다. 1·2차 회귀 시험도 통과한다. |

0단계에서 영상 모델의 가장 큰 가중치 조각과 대표 attention 한 층을 먼저 시험한다. 영상의 메모리 문제가 음성·이미지 개발을 지연시키지 않도록 기능별로 합격 여부를 관리한다. 기존 Python 모델과 ComfyUI는 기준값 생성과 비교에 사용하고, DumbRunner의 실제 생성 경로는 외부 추론 서버 없이 실행한다.

## 3. 기존 코드와 확장 위치

```text
CLI / 로컬 HTTP / 썰만툴 Worker
             ↓
  요청 검증 → 실행 큐 → 모델·장치·메모리 계획
             ├─ 합성할 문장 → 음성 코드 → 파형 → WAV
             ├─ 장면 설명 → 텍스트 조건 → 확산 → 이미지 VAE → PNG
             └─ 첫 이미지 + 동작 → 영상 조건 → 확산 → 영상 VAE → MP4
             ↓
  파일 검증 → 결과 공개 → 다운로드·삭제·만료
```

| 현재 기반 | 3차 변경안 |
|---|---|
| [서비스](../src/service/service.h)와 [서버](../apps/server/server.cpp) | `Input::Kind`에 생성 요청 세 종류를 추가한다. `Engine::execute`의 JSON 결과와 함께 바이너리 데이터 또는 서버가 관리하는 파일 핸들을 반환한다. 기존 분석 작업과 생성 작업의 ID·조회 경로는 분리한다. |
| [설정 로더](../src/service/service.cpp)와 [2차 설정](../configs/multimodal.json) | 기존 `speech`는 전사, `vision`은 시각 입력으로 유지한다. 선택 설정 `generators` 아래 `tts`, `image`, `video`를 등록한다. 기존 설정만으로도 서버가 시작돼야 한다. |
| [GGUF](../src/gguf/gguf.cpp)와 [Safetensors](../src/safetensors/safetensors.cpp) | 분할 가중치 매핑과 검증을 재사용한다. 신규 `src/model/qwen3_tts/`, `src/model/diffusion/`, `src/model/skyreels/`에서 구성 요소별 텐서명·축·자료형을 검증한다. |
| [텐서 그래프](../src/tensor/graph.h)와 [연산](../src/tensor/ops.h) | 각 단계의 마지막 사용 시점을 기준으로 임시 버퍼를 재사용한다. 음성 코드 이력, 확산 잠재값, 스케줄러 이력처럼 반복 간 유지할 상태는 요청이 소유한다. |
| [미디어](../src/media/media.h)와 [FFmpeg 연결](../src/media/ffmpeg.cmake) | `src/media/encode.*`에 음성·이미지·영상 기록을 추가한다. 현재 입력용 16 kHz 상수와 출력 표본률을 분리한다. 로컬 SDK에서 확인한 `pcm_s16le`, `png`, `libopenh264`를 첫 인코더로 시험한다. |
| [빌드](../CMakeLists.txt)와 [CLI](../apps/cli/commands.h) | `DR_GENERATION`과 `build.ps1 -Generation`을 제안한다. 미디어와 서버 의존성을 함께 선택하고 텍스트 전용 및 기존 `-Multimodal` 빌드의 동작을 유지한다. |

### 모델을 준비하는 방법

- `configs/generation.json`에 기존 서버 설정과 생성 모델 목록을 둔다. 각 모델의 명세 파일에는 저장소·고정 리비전, 각 조각의 상대 경로·크기·SHA-256, 토크나이저·전처리·스케줄러 설정, 자료형, 허용 장치, 라이선스와 출처를 기록한다. 구성 요소가 하나라도 다르면 실행 전에 해당 모델만 거부한다.
- `models/` 아래에 모델별 디렉터리를 둔다. 시험에는 소형 GGUF를 우선 검토하되 변환본의 코드북·투영층·어휘가 기준본과 대응하는지 확인한다. 2차의 Whisper와 Qwen3.5 시각 GGUF는 결과를 다시 읽는 데 사용한다. 생성 모델의 최초 수치 비교에는 고정된 원본 Safetensors를 사용한다.
- 설치 도구는 모델별 선택 다운로드, 예상 용량 표시, 이어받기, 해시 검증과 `-VerifyOnly`를 제공한다. 서버 요청으로 모델을 내려받거나 임의 경로를 열지 않는다. 모델과 개인 원고는 Git에서 제외한다.
- 기준 자료는 입력과 출력 해시, 모델 리비전, Worker 커밋, 실행 파일 해시, 정밀도와 장치, 초기 잡음·중간 텐서의 형상 및 값 일부를 묶어 보관한다. 난수 생성기가 다를 때는 저장한 초기 텐서를 양쪽에 직접 넣는다.

<a id="speech"></a>
## 4. 한국어 음성 생성

기준은 썰라디오 [radio_speech.py](https://github.com/seaeast2/GameBoxWebServer/blob/mcp/workers/video/src/ssulvideo_worker/radio_speech.py)의 [Qwen3-TTS-12Hz-1.7B-CustomVoice 고정본](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/tree/0c0e3051f131929182e2c023b9537f8b1c68adfe)이다. 본체와 `speech_tokenizer`를 함께 준비한다. 첫 화자는 한국어 `Sohee`로 정한다. [공식 모델별 지원표](https://github.com/QwenLM/Qwen3-TTS#released-models-description-and-download)에서 0.6B CustomVoice는 소형 실행 시험 후보로 두고, 연기 지시 검증에는 1.7B를 사용한다.

1. **텍스트와 화자**　Worker가 전달하는 `text`, `voice.speaker`, `voice.manner`, `instruction`, `emotion`, `intensity`를 보존한다. 말투·연기 지시·감정·강도 0~5를 기존 순서로 결합한다. 모델 리비전과 화자를 검사하고 한국어 언어 ID, 전용 어휘, 특수 토큰과 입력 임베딩을 기준 구현과 비교한다.
2. **분절**　한 구간은 최대 420자다. 끝쪽의 문장 경계, 공백, 강제 분할 순으로 찾는다. Python의 문자 수와 맞도록 유니코드 코드 포인트를 세며 UTF-8 바이트 중간에서 자르지 않는다. 분절 전후의 공백 처리, 빈 입력, 419·420·421자와 긴 무공백 문장을 시험한다.
3. **음성 코드 생성**　[모델 설정](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/blob/main/config.json)에 맞춰 Talker가 첫 코드를, Code Predictor가 같은 시점의 나머지 코드를 예측한다. 16개 코드 그룹의 순서, KV 캐시, 종료 토큰, 최대 길이와 난수 상태를 검증한다. 동일 코드 접두사로 다음 점수를 비교한 후 자유 생성을 시험한다.
4. **파형 복원**　[오디오 코덱 설정](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/blob/main/speech_tokenizer/config.json)을 읽어 코드북 조회, 잔차 합산, 시간축 합성곱과 업샘플링을 구현한다. 현재 설정은 24 kHz, 코드 한 시점당 1,920샘플이다. 모델명에서 초당 코드 수를 추정하지 않는다. 입력 길이가 다른 구간의 패딩과 끝부분을 점검한다.
5. **WAV 출력**　모델 표본률을 유지하고 구간 전체가 동일한 표본률인지 확인한다. 비어 있거나 무한대·NaN이 있는 파형을 거부하고 범위를 제한한 후 모노 PCM16 LE로 연결한다. 구간별 샘플 시작·끝과 잘린 샘플 비율을 남긴다. 기본 경로에는 임의의 무음이나 페이드를 추가하지 않는다.

**Worker 전환**　[radio_worker.py](https://github.com/seaeast2/GameBoxWebServer/blob/mcp/workers/video/src/ssulvideo_worker/radio_worker.py)의 작업 수락 조건과 실제 호출을 함께 분기한다. DumbRunner 경로에서는 등록된 화자·모델 리비전·실행 가능 여부를 확인하고 받은 WAV를 기존 `line.wav` 위치에 검증 후 저장한다. 기존 Python 경로의 설치 검사와 격리 실행은 그대로 유지한다.

<a id="image"></a>
## 5. 이미지 생성

[radio_artwork.py](https://github.com/seaeast2/GameBoxWebServer/blob/mcp/workers/video/src/ssulvideo_worker/radio_artwork.py)는 `RADIO_COMFY_CHECKPOINT`로 모델을 선택한다. **실제 체크포인트 계열과 해시는 아직 미확정이다.** 0단계에서 운영 환경의 파일명·해시·구조와 ComfyUI 버전을 기록한다. 확인 전에는 [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5)를 개발용 후보로 제안한다. 계열이 다르면 해당 모델의 인코더·노이즈 예측 방식·VAE를 다시 설계하고 운영 호환 판정을 보류한다.

| 항목 | 개발용 첫 시험 | 썰라디오 비교 시험 |
|---|---|---|
| 크기와 개수 | 512 × 512 한 장 | 1,024 × 576 한 장 |
| 조건 | 물체·색·위치가 명확한 고정 프롬프트 | 기존 표지 평균색, 작품명, 회차명으로 만든 영문 프롬프트와 기존 부정 프롬프트 |
| 샘플링 | 고정 잡음으로 한 단계부터 비교 | Euler, `normal` 스케줄, 24단계, CFG 6, denoise 1, Worker 시드 |
| 출력 | RGB PNG와 단계별 측정값 | 12,000,000바이트 이내의 배경 PNG. Worker에서 제목과 표지를 합성 |

1. [모델 구성](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/main/model_index.json)을 읽고 전용 토크나이저와 CLIP 텍스트 인코더를 연결한다. 긍정·부정 문장의 토큰, 패딩, 길이 한도와 임베딩을 각각 대조한다. 한도를 넘으면 잘리는 내용을 알린다.
2. U-Net에 필요한 Conv2d, GroupNorm, SiLU, 잔차 연결, 시간 임베딩, 교차 attention, 상하향 샘플링을 구현한다. 같은 잠재값에 두 조건을 순차 적용하고 `부정 예측 + CFG × (긍정 예측 − 부정 예측)`을 계산한다.
3. [ComfyUI 스케줄](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/samplers.py)과 [Euler 구현](https://github.com/Comfy-Org/ComfyUI/blob/master/comfy/k_diffusion/sampling.py)에 맞춰 초기 잡음 배율, sigma 배열, 모델 입력 보정과 매 단계 갱신을 검증한다. 체크포인트에 포함된 기본 스케줄러와 Worker의 실행 설정을 구분한다.
4. VAE의 잠재값 배율과 RGB 변환을 확인한다. 전체 화면 복원을 기준으로 겹치는 타일을 시험하고 경계의 색 차이와 메모리를 비교한다. 출력 파일의 크기·차원·색상 형식을 확인한 뒤 공개한다.

**Worker 전환**　배경 생성 호출만 교체한다. 한글 제목, 원본 표지와의 조합, 1,920 × 1,080 본문 PNG와 1,280 × 720 썸네일 JPEG는 기존 Worker가 만든다. 기존 작업 재개 파일에 제공자와 작업 ID를 함께 보관해 ComfyUI와 DumbRunner의 ID가 섞이지 않게 한다. 900초 대기 한도와 취소를 유지한다.

<a id="video"></a>
## 6. 이미지에서 짧은 영상 생성

기준은 [skyreels.py](https://github.com/seaeast2/GameBoxWebServer/blob/mcp/workers/video/src/ssulvideo_worker/skyreels.py)의 `skyreels-v2-i2v-540p` 버전 1과 [SkyReels-V2-I2V-1.3B-540P-Diffusers 고정본](https://huggingface.co/Skywork/SkyReels-V2-I2V-1.3B-540P-Diffusers/tree/2ebddae5eaa54f0902c00656b5f705d9aa8c47f4)이다. [Diffusers의 I2V 처리 순서](https://github.com/huggingface/diffusers/blob/main/src/diffusers/pipelines/skyreels_v2/pipeline_skyreels_v2_i2v.py)를 참고해 Worker가 설치한 버전의 중간값을 추출한다.

### 6.1 첫 화면과 프레임 수

- 입력은 첫 이미지 한 장, 공백 제거 후 1~8,000자의 동작 지시, 0~2³¹−1 시드, 목표 길이 250~4,000ms다. 16:9는 960 × 544, 9:16은 544 × 960, 1:1은 544 × 544다. 첫 이미지는 RGB로 변환하고 종횡비를 보존하면서 여백을 채운다.
- [기존 Worker](https://github.com/seaeast2/GameBoxWebServer/blob/mcp/workers/video/src/ssulvideo_worker/runner.py)의 `start.webp`는 Worker에서 RGB PNG로 변환해 보낸다. 2차 디코더가 받는 PNG·JPEG를 우선 지원하고, 패딩은 한 곳에서만 적용한다. 기준 영상과 동일한 리사이즈·반올림 규칙을 시험한다.
- 추론용 프레임은 최소 9장이고 4의 배수에 1을 더한 형태다. 출력은 목표 시간에 가장 가까운 프레임까지 자른다. Worker의 Python `round`와 일치하도록 정확히 절반인 경우 짝수로 반올림한다.

```text
N = ceil(duration_ms × 24 / 1000)
추론 프레임 = max(9, 4 × ceil((N − 1) / 4) + 1)
출력 프레임 = max(1, round_to_even(duration_ms × 24 / 1000))
```

| 요청 길이 | 250ms | 1초 | 2초 | 4초 |
|---|---:|---:|---:|---:|
| 추론 프레임 | 9 | 25 | 49 | 97 |
| 24fps 출력 프레임 | 6 | 24 | 48 | 96 |

### 6.2 모델 실행과 파일 전달

1. **조건 계산**　UMT5 텍스트 인코더, CLIP 시각 인코더, Wan VAE의 첫 화면 인코딩을 순차 실행한다. 토큰·마스크·이미지 특징·첫 프레임 조건과 시간축 패딩을 대조한다. 조건을 보존하고 사용이 끝난 가중치를 해제한다.
2. **영상 확산**　시공간 패치 배치, 위치 인코딩, self/cross attention과 조건 주입을 구현한다. Worker와 같은 UniPC, `flow_shift=5`, 30단계, guidance 5를 사용한다. 첫 단계·중간·마지막의 잠재값과 스케줄러 이력을 비교한다. 프롬프트가 같아도 새 요청에서 이전 이력을 지운다.
3. **복원**　FP32 VAE부터 시작해 공간 타일과 시간 분할을 따로 검증한다. 시간축 합성곱의 이전 상태와 경계 프레임을 보존한다. 복원된 프레임은 순서대로 인코더에 전달해 전체 FP32 영상을 메모리에 쌓지 않는다.
4. **출력**　독립 실행 결과는 무음 H.264, YUV420p, 24fps MP4다. 색 범위와 PTS를 검사한다. Worker 연동 시에는 무손실 RGB 프레임을 길이가 명시된 묶음으로 받아 기존 `libx264` 경로에 공급한다. 이렇게 하면 원본을 두 번 손실 압축하지 않고 원본·미리보기 인코딩 조건을 유지할 수 있다.
5. **인계**　Worker가 `original.mp4`, `preview.mp4`, `preview.meta.json`을 관리한다. 원본 크기 256 MiB 한도, SHA-256, 실제 모델 리비전·정밀도·프레임 수·장치·피크 VRAM·시간을 확인한다. 3,600초 제한과 단계별 진행 보고를 유지한다. 등록된 영상 프로필과 실제 추론 조건이 다르면 작업을 수락하지 않는다.

<a id="api"></a>
## 7. CLI와 로컬 HTTP 계약

아래는 구현 후 사용할 예시다. `tts-ko`, `sd15-dev`, `skyreels-i2v`는 등록된 모델과 실행 설정을 선택한다. CLI는 지정한 경로에 파일을 쓰고 표준 출력에는 메타데이터 JSON을 남긴다. 같은 옵션을 HTTP로 보내도 생성 과정은 동일하다.

```powershell
.\scripts\build.ps1 -Generation -Cuda -BuildDir build/generation-cuda
$dr = '.\build\generation-cuda\DumbRunner.exe'
$cfg = '.\configs\generation.json'
& $dr speak --config $cfg --model tts-ko --voice Sohee --language ko --input '비가 그쳤어요. 이제 출발합니다.' --instructions '차분하게 읽어 주세요.' --output .\line.wav
& $dr image --config $cfg --model sd15-dev --prompt 'A yellow train on the left, empty track to the right, small station after rain' --size 512x512 --seed 42 --output .\station.png
& $dr video --config $cfg --model skyreels-i2v --image .\station.png --prompt 'The train slowly moves to the right. Fixed camera.' --size 960x544 --duration-ms 2000 --seed 42 --output .\shot.mp4
& $dr serve --config $cfg --host 127.0.0.1 --port 1234
```

`/v1` 경로는 2차 계획서의 이름을 유지하고 지원할 필드만 명시한다. 전체 OpenAI API 호환 여부는 별도 클라이언트 시험으로 판단한다. 장시간 작업과 Worker 재개는 DumbRunner 전용 작업 경로를 공통으로 사용한다.

| 경로 | 요청 | 성공 응답 |
|---|---|---|
| `GET /v1/models` | 기존 목록 조회 | 기존 필드를 유지하고 생성 기능, 리비전, 허용 크기·화자·정밀도, 준비 상태와 미지원 사유를 추가한다. 파일 존재와 실행 검증 여부를 구분한다. |
| `POST /v1/audio/speech` | JSON의 `model`, `input`, `voice`, 선택적 `instructions`, `language=ko`, `response_format=wav` | 200, `audio/wav` 바이트 |
| `POST /v1/images/generations` | JSON의 `model`, `prompt`, `size`, 선택적 `negative_prompt`, `seed`, `n=1` | 200, `data[0].b64_json`에 PNG 한 장 |
| `POST /v1/videos` | multipart의 `model`, `input_reference` 파일 한 개, `prompt`, `duration_ms`, `size`, `seed` | 202, 작업 `id`와 `status`. `GET /v1/videos/{id}`로 조회하고 `GET /v1/videos/{id}/content`로 MP4를 받는다. |
| `POST /dr/v1/generations` | `kind=speech/image/video`와 같은 입력 필드. 영상에 한해 `output_format=rgb24` 선택 가능 | 202, 작업 ID. Worker는 이 경로로 작업을 등록하고 ID를 저장한다. |
| `GET /dr/v1/generations/{id}` | 작업 ID | 상태, 실행 단계, 완료량·전체량, 오류 또는 결과의 형식·크기·해시·시드·실제 장치와 측정값 |
| `GET /dr/v1/generations/{id}/content` | 완료된 작업 ID | WAV·PNG·MP4 바이너리 또는 RGB24 프레임 묶음. RGB24는 조회 메타데이터의 폭·높이·장수·fps, 행 패딩 없는 바이트 순서와 총 길이를 검증한다. |
| `DELETE /dr/v1/generations/{id}`, `DELETE /v1/videos/{id}` | 작업 ID | 대기·실행 중이면 취소를 요청하고 종료된 작업은 결과를 지운다. 두 영상 경로는 동일 작업을 가리킨다. |

### 작업 수명과 장애 처리

- `queued → running → succeeded / failed / cancelled`를 유지한다. 모델 접근은 한 번에 한 건, 대기 기본 4건이다. 단계는 적재·조건 계산·음성 코드 생성 또는 확산·복원·기록·검증으로 나눈다. 대기 시간을 포함한 기한을 기능별로 설정하고, Worker의 남은 제한 시간 안에 끝낼 수 없는 작업은 받기 전에 알린다.
- 원격 URL·서버 경로·임의 체크포인트를 요청으로 받지 않는다. 크기·시간·토큰·예상 출력 바이트·디스크 여유를 먼저 검사한다. 2차의 100 MiB **업로드** 한도와 **생성 결과** 한도를 분리한다. 960 × 544 RGB24 96장은 150,405,120바이트다. 파일을 스트리밍하고 결과 전체를 JSON에 보관하지 않는다.
- CLI는 출력 경로와 같은 디렉터리에 임시 기록 후 검증해 확정한다. 기존 파일 교체에는 `--overwrite`가 필요하다. 서버는 전용 임시 폴더와 임의 ID를 사용하고 쓰는 중인 파일은 공개하지 않는다. 생성 결과는 기본 600초 후 만료시키고 다운로드 중에는 삭제를 늦춘다. 실패·취소·재시작 때 남은 임시 파일을 정리한다.
- Worker가 재접속하면 저장한 ID로 조회한다. 진행 중에는 같은 요청을 새로 등록하지 않는다. 서버 재시작이나 만료로 결과가 없으면 Worker가 보관한 원본과 해시부터 확인한다. 모델과 시드가 같아도 재생성은 별도 시도로 기록한다.
- 400은 잘못된 필드, 404는 없는 모델·작업, 409는 미완료 결과 조회, 413은 크기 초과, 415는 형식 오류, 422는 지원하지 않는 조합, 429는 대기열 초과, 503은 장치·메모리 부족, 507은 저장 공간 부족으로 구분한다. 비동기 실패는 조회 결과의 `error`에 상태 코드·단계·재시도 가능 여부를 넣는다.
- 코드 그룹·노이즈 제거 단계·VAE 타일·프레임 기록 경계에서 취소를 확인한다. 장치 동기화와 버퍼 회수 후 다음 작업을 실행한다. 로그에는 원고·프롬프트·원본·생성 파일 내용 대신 요청 ID, 단계, 비용과 오류 코드만 남긴다.

<a id="hardware"></a>
## 8. GTX 1070과 컴파일러 연구

[2차 측정 환경](multimodal-validation.md)은 GTX 1070 8 GiB, 시스템 RAM 28,587 MiB, CUDA 12.9다. [GTX 1070은 CC 6.1](https://developer.nvidia.com/cuda/gpus/legacy)이며 [현재 빌드](../CMakeLists.txt)는 `sm_61`을 대상으로 한다. 기존 [영상 Worker의 검사](https://github.com/seaeast2/GameBoxWebServer/blob/mcp/workers/video/src/ssulvideo_worker/skyreels.py#L108-L120)는 네이티브 BF16을 요구한다. **GTX 1070 영상 생성은 검증 전까지 실험 기능으로 둔다.**

[Worker의 파일 목록](https://github.com/seaeast2/GameBoxWebServer/blob/mcp/workers/video/src/ssulvideo_worker/skyreels.py#L19-L55)을 합산하면 영상 배포본은 28개 파일, 32,044,052,933바이트다. 이 중 가중치 파일은 텍스트 인코더 21.16 GiB, Transformer 5.83 GiB, 이미지 인코더 2.35 GiB, VAE 0.47 GiB다. 파일의 저장 용량과 실행 시 최대 메모리는 별도로 측정한다.

| 우선순위 | 실험과 결정 기준 |
|---|---|
| 1. 사전 계산 | 단계별로 상주 가중치, 변환용 복사본, KV·조건·잠재값, attention 임시 공간, VAE 타일, 인코딩 버퍼와 여유분을 합산한다. GPU 기본 여유분은 512 MiB다. 가용량에 이미 반영된 할당을 중복 차감하지 않는다. |
| 2. 순차 실행 | 유휴 LLM을 내리고 필요한 구성 요소만 매핑한다. 텍스트 인코더는 CPU에서 층 단위로 읽는 방식을 우선 검토한다. 전체 가중치를 FP32로 한꺼번에 풀지 않는다. 디스크 읽기와 페이지 교체 비용까지 기록한다. |
| 3. 정밀도 | 기준 장치에서 Worker의 BF16과 FP32 VAE 결과를 확보한다. GTX 1070에서는 BF16 저장값을 블록별로 FP32로 확장해 검산하고, 범위 검사를 통과한 층부터 FP16 저장과 FP32 누산을 시험한다. INT8·INT4는 구성 요소별로 오차와 속도를 다시 측정한다. |
| 4. 공간·시간 절감 | attention을 블록으로 나눌 때 전체 키에 걸친 softmax 정규화를 유지한다. VAE는 겹침 영역을 비교한다. 반복마다 CUDA 버퍼를 다시 할당·복사하는 비용을 측정하고 가중치·작업 공간의 재사용 효과를 검증한다. |
| 5. 지원 판정 | `auto`는 타일 축소, 층별 CPU 이동을 허용한다. 명시한 장치, 모델, 해상도, 길이, 단계 수는 임의로 변경하지 않는다. 실패 시 필요한 용량과 가용량을 반환한다. 저해상도 실험과 정상 프로필 성적을 분리한다. |

**빌드와 Worker 등록**　네이티브 BF16 비교 장치는 기존 Python Worker로 먼저 검증한다. C++에서 별도 GPU 아키텍처를 지원할 때는 CMake의 `sm_61` 고정 옵션과 커널별 실행 검사를 함께 확장한다. [runner.py](https://github.com/seaeast2/GameBoxWebServer/blob/mcp/workers/video/src/ssulvideo_worker/runner.py#L322-L338)는 라디오 전용 모드에서도 영상용 슬롯을 먼저 확인한다. 음성·배경·영상의 등록 조건을 분리해 영상 지원 여부가 라디오 시작을 막지 않게 한다. 정밀도를 변경한 영상 경로는 새 프로필과 서버 검증 규칙을 마련한 뒤 등록한다.

**컴파일러 실험**　[현재 QLinear·LoopIR](../src/compiler/ir.h)와 [코드 생성기](../src/compiler/codegen.cpp)를 출발점으로 삼는다. 전체 요청에서 가장 오래 걸리는 GEMM 또는 Conv1d 한 개를 골라 형상, 축 간격, 타일, 저장·누산 자료형을 IR에 추가한다. 같은 입력으로 스칼라, 수작업 AVX2, 생성 AVX2, CUDA를 비교한다. 가상 NPU에서는 SRAM·DMA·누산 오차를 점검한다. 수치 기준을 만족하고 전송을 포함한 전체 지연이 줄어든 경우에만 기본 경로에 채택한다.

<a id="tests"></a>
## 9. 검증과 출시 판단

아래 숫자는 **0단계에서 기준 구현으로 난이도를 확인할 초기 목표**다. 평가 입력과 판정 규칙을 먼저 고정한다. 수치 일치, 사람이 판단하는 품질, Worker 전환 가능 여부를 각각 기록한다.

| 시험 | 입력과 합격 기준 |
|---|---|
| 연산·로더 | 가중치 없이 작은 고정 텐서로 검사한다. FP32 단위 연산은 `절대오차 ≤ 1e-5 + 1e-4 × 기준값의 절댓값`을 시작점으로 둔다. 잘못된 조각·형상·해시를 거부한다. 실제 모델은 고정 입력에서 층별 최대 오차와 상대 L2, 최초 불일치 지점을 기록한다. |
| 음성 | 숫자·고유명사·대화·긴 문장을 포함한 한국어 30건과 분절 경계 5건을 쓴다. WAV 재생 35/35, 문장 누락·중복 0건을 목표로 한다. 동일 전사기로 구한 CER이 기준 합성보다 2%p 넘게 나빠지면 원인을 조사한다. 10쌍을 순서를 섞어 듣고 8쌍 이상에서 발음과 연기 지시가 기준과 동등 이상이어야 한다. |
| 이미지 | 고정 잡음으로 첫 단계·중간·최종 잠재값과 VAE를 비교한다. 색·개수·위치 중 한 조건만 바꾼 10쌍 중 8쌍 이상에서 두 결과 모두 조건을 만족해야 한다. 배경 10장 모두 PNG 복원과 Worker 표지·썸네일 합성에 성공해야 한다. |
| 영상 | 세 화면비와 네 길이의 조합 12건 모두 목표 크기·장수·단조 증가 PTS·무음·재생을 확인한다. 독립된 동작 지시 10건 중 8건 이상에서 주 피사체 유지, 움직임 방향, 심한 깜박임·경계 단절 없음에 모두 합격해야 한다. 정지 화면 반복은 이동 지시에서 실패다. |
| CLI·HTTP·복구 | 같은 설정에서 비압축 PCM·RGB 및 메타데이터를 비교한다. 잘린 입력, 중복 요청, 취소, 기한 초과, 메모리·디스크 부족, 서버 재시작, 만료와 다운로드 경합을 재현한다. 작은 시험 작업 20회 후 파일·GPU 할당 누적이 없고 다음 정상 요청이 성공해야 한다. |
| 1·2차 회귀 | 텍스트 전용 및 멀티모달 CPU·CUDA CTest, [채팅·전사·작업 관리](../tests/verify_http.py), [음성·영상 입력](../tests/verify_multimodal.py), [질의](../tests/verify_queries.py), [라디오 연출](../tests/verify_radio.py)을 다시 실행한다. 생성 전후 같은 greedy 요청의 토큰 ID를 대조한다. |

### 측정과 단계별 전환

- [2차 벤치마크](../tests/benchmark_media.py)의 기록 형식을 확장한다. 첫 요청, 준비 2회, 반복 5회 이상의 중앙값과 범위, 대기·로드·추론·인코딩 시간, 최대 RAM·VRAM, CPU↔GPU 전송량을 보고한다. 음성은 생성 시간 ÷ WAV 길이(RTF), 이미지는 초/장, 영상은 초/클립과 출력 1초당 처리 시간을 기록한다. 완료하지 못한 시험에는 마지막 단계와 중단 원인을 남긴다.
- 직접 생성 결과를 기준 Worker와 같은 입력으로 비교한다. 2차 전사와 시각 분석은 오류 후보를 찾는 데 쓰고, 발음과 동작은 사람이 원본을 보고 듣는 평가를 포함한다. 다른 모델로 만든 결과는 품질 비교 자료로만 분류한다.
- **개발 완료**는 해당 모델이 C++에서 끝까지 실행되고 결과 파일·재현 절차·회귀 기록이 있는 상태다. **Worker 전환 가능**은 여기에 같은 리비전·프로필, 품질, 시간·크기 한도, 취소·복구, 기존 합성 절차와의 호환이 확인된 상태다. 지원하지 못한 장치와 시험하지 못한 기능은 따로 표시한다.
- 음성, 배경, 영상별로 기존 실행기와 DumbRunner 중 하나를 선택할 수 있게 한다. 실제 업로드 없이 저장된 시험 요청으로 검증한 후 기능별로 전환한다. 장애가 나면 해당 기능의 신규 요청만 기존 실행기로 되돌리고 진행 중인 작업은 중복 생성·업로드를 막기 위해 상태부터 확인한다.
- 최종 산출물은 생성 코드와 설정 예시, 선택 설치 도구, 모델별 기준 자료 생성기, CTest와 실제 모델 비교 스크립트, 장치별 측정표와 사용법을 담은 `docs/multimodal-generation-validation.md`다. 배포 전에 선택한 모델·변환본·FFmpeg 코덱의 사용 및 재배포 조건을 기록한다.
