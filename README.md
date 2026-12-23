# DumbRunner

Windows x64와 Linux x86-64용 C++20 로컬 추론 러너입니다. 기본 빌드는 GGUF 텍스트 생성과 컴파일러 실험을 지원합니다. Windows 멀티모달 빌드는 Whisper 음성 인식, Qwen3.5 이미지·영상 분석, 로컬 HTTP 서버를 추가합니다. CPU에서는 스칼라 C++ 또는 AVX2를, GTX 1070에서는 CUDA를 사용합니다.

[아키텍처 안내](docs/dumrunner-architecture-guide.md)에서 모델 상주와 요청 처리 흐름을 살펴볼 수 있습니다. Linux에서는 GGUF 텍스트 CLI, 로컬 HTTP 서버, 음성 전사와 이미지·영상 분석을 지원합니다. 멀티모달 기능은 [Ubuntu·Linux 이식 개발 계획](docs/linux-porting-plan.md)을 참고하세요.

## Linux에서 GGUF 실행

Ubuntu 26.04.1, GCC 15.2, CMake, Ninja, ICU 78, OpenSSL 3 환경에서 검증했습니다. 빌드에는 `libicu-dev`와 `libssl-dev`가 필요합니다. CPU 전용 빌드는 다음과 같습니다.

```bash
cmake -S . -B build/linux-cpu -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux-cpu
ctest --test-dir build/linux-cpu --output-on-failure
dr=./build/linux-cpu/DumbRunner
```

CUDA 13.5와 RTX 5060에서 검증한 GPU 빌드입니다. 다른 GPU에서는 장치에 맞게 아키텍처를 지정하세요.

```bash
cmake -S . -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release -DDR_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build build/linux
ctest --test-dir build/linux --output-on-failure
dr=./build/linux/DumbRunner
```

선택한 빌드로 실행합니다. `auto`는 가용 VRAM에 맞춰 GPU에 올릴 층 수를 정합니다.

```bash
model="$HOME/ai/models/qwen2.5-coder-7b-instruct-q4_k_m.gguf"
"$dr" doctor
"$dr" run "$model" --backend auto --ctx 512 --threads 6 --chat \
  --prompt '대한민국의 수도는 어디인가요? 도시 이름만 답하세요.' --max-new 16
```

Qwen2.5-Coder 7B Instruct(Q4_K_M, Q6_K, Q8_0)와 Qwen3.5 9B(Q6_K)에서 위 질문에 대한 응답과 EOS 종료를 확인했습니다. Qwen3-Coder 30B A3B(`qwen3moe`)와 Gemma 4 12B(`gemma4`)는 현재 모델 실행기가 지원하지 않습니다. 아래 PowerShell 절차는 Windows용입니다.

## CUDA 입력 처리와 접두어 캐시

모든 층이 GPU에 올라가고 활성화가 F32일 때, 텍스트 입력을 최대 8토큰씩 묶어 가중치를 읽습니다. 추가 작업 메모리가 부족하거나 이미지 입력, 혼합 배치, I8 활성화를 사용할 때는 기존 순차 경로를 사용합니다. CLI에서 `--chunk 1`로 순차 처리를 강제해 비교할 수 있습니다.

HTTP 텍스트 요청에서 `dr_session`을 지정하면 CPU와 CUDA 모두 같은 세션의 일치하는 입력 앞부분을 재사용할 수 있습니다. 모델마다 호스트 메모리에 최대 128 MiB 한 건을 보관합니다. 다른 세션이나 범위 없는 요청으로 바뀌면 기존 항목은 유지되지 않습니다. `dr_metrics.reused_tokens`와 `prefix_bytes`로 적중 여부와 크기를 확인합니다. 클라이언트는 대화마다 고유한 세션 식별자를 사용해야 합니다.

[측정 결과와 재현 방법](docs/cuda-prefill.md)

## Linux 텍스트 서버

`curl`과 `sha256sum`으로 Windows와 같은 버전의 헤더를 준비합니다. 재빌드할 때는 기존 헤더의 해시만 검사합니다. 테스트는 Python 3과 루프백 포트를 사용합니다.

```bash
./scripts/setup-server.sh
cmake -S . -B build-server -G Ninja -DCMAKE_BUILD_TYPE=Release -DDR_SERVER=ON
cmake --build build-server -j4
ctest --test-dir build-server --output-on-failure
./build-server/DumbRunner serve --config configs/text.json --host 127.0.0.1 --port 1234
```

`configs/text.json` 예시입니다. 상대 경로는 설정 파일의 위치를 기준으로 해석합니다. 해당 모델과 일치하는 SHA-256을 확인하세요.

```json
{
  "text": {
    "id": "qwen25-coder-7b",
    "path": "../models/qwen2.5-coder-7b-instruct-q4_k_m.gguf",
    "sha256": "46caa6175bbef0b12ffe552f702fb3949cb72c11acc29fdc935e10640b57f5a9",
    "backend": "cpu",
    "context": 8192
  },
  "threads": 6
}
```

`/health`, `/v1/models`, `/v1/chat/completions`와 텍스트 스트리밍을 사용합니다. Linux에서는 해시를 확인한 파일을 `/proc/self/fd`로 매핑합니다. 파일 잠금은 협조적이므로 사용 중인 모델을 덮어쓰지 마세요. 서버를 중지한 후 파일을 교체하세요.

## Ubuntu 멀티모달 입력

Ubuntu 26.04에서 FFmpeg 8 개발 패키지와 테스트용 H.264 인코더를 준비합니다. 기본 텍스트 빌드는 FFmpeg에 의존하지 않습니다.

```bash
sudo apt install pkg-config ffmpeg libavformat-dev libavcodec-dev libavutil-dev libswscale-dev libswresample-dev
./scripts/setup-server.sh
cmake -S . -B build-media -G Ninja -DCMAKE_BUILD_TYPE=Release -DDR_SERVER=ON -DDR_MEDIA=ON
cmake --build build-media -j4
ctest --test-dir build-media --output-on-failure
./build-media/DumbRunner serve --config configs/multimodal.json
```

CUDA는 구성 시 `-DDR_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120`처럼 장치에 맞춰 추가합니다. `scripts/setup-sample-models.ps1`에 등록된 Whisper Tiny Q8_0, Qwen3.5 0.8B Q4_K_M, 같은 리비전의 mmproj F16을 `models/`에 준비하세요. Linux 서버의 음성·비전 인코더는 단일 GGUF를 사용합니다. 모델 파일은 해시를 확인한 뒤 열린 파일 디스크립터로 로드합니다. WAV 음성 전사는 `/v1/audio/transcriptions`, PNG·JPEG·H.264 MP4 분석은 `/dr/v1/analyses`에서 처리합니다. 생성 모델은 Linux에서 지원하지 않습니다.

## 백그라운드 모델 연결

`serve`를 로컬 백그라운드 프로세스로 실행한 뒤 다른 프로그램에서 `POST /dr/v1/pipelines`를 호출합니다. 실행 순서를 직접 지정하거나 내부 LLM에 목표를 전달할 수 있습니다. [모델 상주 설정, 자동 구성, 결과 전달 예시](docs/pipelines.md)를 참고하세요.

## 음성·이미지·영상 생성

`-Generation`은 기존 멀티모달 기능에 한국어 TTS, Stable Diffusion 1.5, SkyReels V2 I2V의 C++ 추론 경로를 추가합니다. 가중치는 필요한 기능만 설치합니다. [실행·검증 기록](docs/multimodal-generation-validation.md)에서 실제 장치별 검증 상태와 Worker 전환 조건을 먼저 확인하세요.

GTX 1070에서 SkyReels를 실행할 때는 [최적화 계획](docs/multimodal-generation-optimization-plan.md)과 [블록·영상 실측 및 복구 방법](docs/multimodal-generation-optimization-validation.md)을 참고하세요. 기본 CUDA 경로가 FP32 활성값을 GPU에 유지합니다. 이전 계산 경로는 실행 전에 `$env:DR_SKY_PATH='legacy'`로 선택합니다.

```powershell
.\scripts\setup-multimodal.ps1
.\scripts\setup-generation.ps1 -Model tts-ko
.\scripts\build.ps1 -Generation -BuildDir build/generation-cpu
$dr = '.\build\generation-cpu\DumbRunner.exe'
& $dr speak --model tts-ko --voice Sohee --input '비가 그쳤어요. 이제 출발합니다.' --instructions '차분하게 읽어 주세요.' --output line.wav
& $dr serve --config configs/generation.json
```

## 음성·영상으로 시작하기

아래 명령은 저장소 루트에서 실행합니다. 샘플 설치 스크립트가 [소형 GGUF 3개](docs/multimodal-input-plan.md#roadmap)를 `models/`에 준비하고 [설정 파일](configs/multimodal.json)의 해시로 검사합니다. 모델 경로는 설정 파일이 있는 폴더를 기준으로 해석합니다. 썰라디오 전용 별칭은 별도의 Qwen3.5-9B를 사용합니다.

```powershell
# 최초 한 번. 로컬 FFmpeg SDK와 HTTP·JSON 헤더 준비
.\scripts\setup-multimodal.ps1
.\scripts\setup-sample-models.ps1
# CPU 전용. CUDA를 쓸 때는 아래 빌드 절차에 따라 먼저 setup-cuda.ps1 실행
.\scripts\build.ps1 -Multimodal -BuildDir build/media-cpu
.\scripts\build.ps1 -Multimodal -Cuda -BuildDir build/media-cuda
$dr = '.\build\media-cuda\DumbRunner.exe'
& $dr transcribe --input .\meeting.wav --language ko --response-format verbose_json
& $dr analyze --input .\meeting.wav --prompt '회의 시간은 언제인가요?'
& $dr analyze --input .\question.wav --task voice_chat
& $dr analyze --input .\photo.png --prompt '무엇이 보이나요?'
& $dr analyze --input .\scene.mp4 --prompt '“지금입니다”라고 말할 때 화면에는 무엇이 있었어?' --json .\result.json
& $dr serve --host 127.0.0.1 --port 1234
```

질문을 생략하면 요약을 요청합니다. 원본을 인용하는 구간과 프레임은 밀리초 단위이며 전사 API의 `segments`는 초 단위입니다. 음성 자체를 질문으로 쓸 때만 `voice_chat`을 선택합니다. 새 결과 파일을 지정하세요. 출력에는 전사와 화면 설명이 포함되므로 공유할 때 주의합니다.

HTTP만 추가하려면 `scripts/setup-multimodal.ps1 -HeadersOnly`와 `scripts/build.ps1 -Server`를 사용합니다. 미디어 라이브러리 없이 인코더·Safetensors 검사만 추가하려면 `-Encoders`로 빌드합니다. 자세한 입력 제한, API 사용법과 검증 상태는 [멀티모달 실행 안내](docs/multimodal-validation.md)에 있습니다.

## 빌드

Visual Studio 2022의 C++ 데스크톱 개발 도구, CMake, Ninja, Windows 10 SDK가 있는 x64 Windows에서 저장소 루트의 PowerShell로 실행합니다. 스크립트는 설치된 MSVC 14.38을 우선 선택합니다. CUDA 빌드에는 Pascal을 지원하는 NVIDIA 드라이버가 필요합니다.

```powershell
# CPU 전용 빌드와 테스트
.\scripts\build.ps1
.\build\ninja-cpu\DumbRunner.exe doctor

# 최초 한 번. 공식 배포 ZIP의 SHA-256 확인 후 .tools\cuda에 12.9 도구 설치
.\scripts\setup-cuda.ps1

# GTX 1070용 빌드와 테스트
.\scripts\build.ps1 -Cuda -BuildDir build/release
$exe = '.\build\release\DumbRunner.exe'
& $exe doctor
```

CUDA 커널은 `nvcc -arch=sm_61`로 컴파일하고 런타임을 정적으로 링크합니다. 전역 CUDA 설치와 Visual Studio CUDA 통합은 필요 없습니다. [NVIDIA 지원 안내](https://developer.nvidia.com/blog/?p=102958)에 따라 Pascal용은 12.9를 사용합니다. `.tools`와 `build`, `models`는 Git에서 제외합니다. CPU 전용 빌드에는 CUDA가 필요 없습니다.

## 두 모델로 시작하기

아래 예시는 질문 하나를 처리하고 종료합니다. `--chat`을 빼면 일반 텍스트 이어쓰기를 합니다. `--ctx`는 입력과 생성에 쓸 문맥의 최대 크기입니다. 가중치와 KV는 실행 시작 시 한 번 배치합니다.

```powershell
$exe = '.\build\release\DumbRunner.exe'
$q = '.\models\Qwen3.5-9B-Q4_K_M.gguf'
$m = '.\models\Ministral-3-14B-Instruct-2512-Q5_K_M.gguf'

& $exe inspect $q
& $exe plan $q --backend cuda --ctx 8192
& $exe run $q --backend cuda --ctx 8192 --chat --prompt '대한민국의 수도는 어디인가요?' --max-new 32

& $exe inspect $m
& $exe plan $m --backend hybrid --ctx 8192
& $exe run $m --backend hybrid --gpu-layers auto --threads 4 --ctx 8192 --chunk 8 --chat --prompt '대한민국의 수도는 어디인가요?' --max-new 32
```

- `--backend cuda`는 전 층의 GPU 상주를 요청합니다. 가용 메모리가 부족하면 실패합니다. `--backend hybrid --gpu-layers auto`는 CUDA 초기화 후 남은 공간에서 기본 512 MiB를 남기고 뒤쪽 층부터 GPU에 배치합니다. 실제 배치 수는 다른 앱과 문맥 길이에 따라 달라집니다. `--gpu-layers 12`처럼 직접 지정할 수도 있습니다.
- CPU 앞층과 GPU 뒷층은 같은 토큰을 순서대로 계산합니다. 긴 프롬프트에서만 두 청크를 번갈아 사용해 CPU와 GPU 작업을 겹칩니다. 각 장치에서 청크 안의 토큰을 순서대로 계산하므로 긴 프롬프트 처리 속도에는 한계가 있습니다.
- `--ids 1,42,123 --dump-logits --max-new 1`로 토크나이저를 건너뛰고 가장 높은 점수 5개를 봅니다. `--logits-file`은 생성 단계별 전체 점수를 little-endian FP32로 이어 씁니다. `--json`은 실행 통계를 저장합니다. 출력 경로에는 새 파일명을 지정합니다.
- `--kv f32`는 기본 FP16보다 KV 용량을 두 배 사용합니다. 순환 상태는 항상 FP32입니다. `--activation i8x32`는 입력을 32개 단위로 양자화하므로 기본 FP32 입력과 결과가 달라질 수 있습니다. `--thinking`은 Qwen3.5 대화에서 생각 구간을 열어 둡니다.
- 긴 모델의 첫 실행은 디스크 읽기와 GPU 전송에 시간이 걸립니다. `prepare_ms`와 첫 토큰 시간은 분리됩니다. `--verbose`로 프롬프트 ID를 확인할 수 있습니다.

## 컴파일러와 성능 측정

```powershell
& $exe bench kernel $q --op blk.0.ffn_gate.weight --activation i8x32 --compare scalar,avx2,generated,interpreter --strict-backend
& $exe bench npu --config configs/npu.ini
& $exe bench ffn $q --layer 0 --repeats 5
& $exe bench model $q --backend cuda --ctx 8192 --prefill 128 --decode 64 --warmup 2 --repeats 5
& $exe run $q --backend generated --activation i8x32 --threads 4 --prompt 'Seoul is' --max-new 8
& $exe run $m --backend generated --gpu-layers auto --activation i8x32 --chat --prompt '서울은 어디에 있나요?' --max-new 16
```

[연산과 루프 IR](src/compiler/ir.h) → [코드 생성기](src/compiler/codegen.cpp) → `build/ninja-cuda/generated.cpp` → MSVC 순으로 빌드합니다. `--tile 1|2|4`로 행 묶음을 바꿉니다. 코드 생성 대상은 Q8_0·Q4_0·Q4_K·Q5_K·Q6_K와 I8x32 입력입니다. `--strict-backend`는 지원되지 않는 연산에서 실패합니다. `generated_gemv`와 `fallbacks`로 실제 생성 코드 사용 횟수를 확인합니다.

CPU 백엔드에 `--gpu-layers`를 함께 주면 앞쪽 층에서 선택한 CPU 커널을 쓰고 뒤쪽 층을 CUDA로 실행합니다. 같은 GPU 층 수와 활성화 형식에서 `--backend avx2`와 `--backend generated`를 비교할 수 있습니다.

가상 NPU는 타일별 데이터 이동, 정수 내적, 블록별 스케일과 SRAM 사용량을 검증합니다. 물리 NPU에서 측정한 속도는 제공하지 않습니다. `bench ffn`은 한 층의 FFN 채널을 나눠 CPU와 GPU에서 동시에 계산하고 합산 오차와 시간을 비교합니다. 일반 생성에서는 연속 층 분할을 사용합니다.

## 재현과 범위

```powershell
ctest --test-dir build/release --output-on-failure
# 선택 검증. Python 3.11 이상, 두 모델 필요. 결과는 build/verify-*/ 에 보관
python tests/verify_models.py --exe build/release/DumbRunner.exe
# 선택 검증. NumPy와 Qwen2.5-0.5B-Instruct Q8_0 사용
python tests/verify_qwen2.py --runner build/release/DumbRunner.exe --model build/reference/qwen2.5-0.5b-instruct-q8_0.gguf --backend cuda
# 같은 참조 모델로 스레드 수, 수치 오차와 청크 분할을 비교
python tests/evaluate.py --quality --prefill 12 --decode 4
python tests/evaluate.py --hybrid --prefill 32 --decode 8
```

[토크나이저 비교](tests/verify_tokenizers.py)는 별도 공식 tokenizer.json 3개와 Python tokenizers 0.23.3을 사용합니다. Python은 추가 검증에만 필요합니다. [설계서](docs/llm-runner-design.md)는 최초 계획이며 위 명령이 현재 구현의 기준입니다. 두 모델의 실제 배치, 응답과 시간은 [실행 검증 기록](docs/validation.md)에 있습니다.

기본 `run` 명령은 배치 1, 텍스트, 한 번의 대화 또는 이어쓰기, greedy 선택을 지원합니다. 임의의 Jinja 템플릿, 도구 호출, 모델 학습은 지원하지 않습니다. 모델별 채팅 형식은 [토크나이저 구현](src/gguf/tokenizer.cpp)에서 처리합니다. 기본 시스템 문구가 필요한 경우 `--system`으로 명시합니다.
