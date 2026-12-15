# DumbRunner Ubuntu·Linux 이식 개발 계획

2026-12-16 작성 · [기준 소스 `9bfe1cf`](https://github.com/seaeast2/DumbRunner/commit/9bfe1cf0e66800a06822ea49419db09080f1cde0) · **설계 단계**

첫 배포 목표는 **Ubuntu 24.04 LTS x86-64에서 다른 프로그램이 백그라운드로 실행할 수 있는 CPU 추론 서버**다. GGUF 모델 두 개를 메모리에 유지하고 HTTP 요청 한 건으로 A의 출력을 B에 전달할 수 있어야 한다. 명시적 파이프라인과 내부 LLM의 자동 계획을 모두 포함한다. 이어서 미디어 분석, 생성, CUDA를 검증해 지원 범위를 넓힌다.

현재 [CMakeLists.txt](../CMakeLists.txt)는 Windows x64와 MSVC 이외의 구성을 거부한다. 이 문서의 Linux 명령과 판정 기준은 구현 후 사용할 목표다. Linux 빌드나 장치 검증을 완료한 상태가 아니다.

## 1. 지원 범위와 배포 순서

| 단계 | 우선 검증 환경 | 사용자에게 제공할 기능 | 다음 단계로 넘어가는 기준 |
| --- | --- | --- | --- |
| 0. 기준선 | 기존 Windows x64, MSVC | 같은 입력으로 비교할 테스트와 기록 | 설정, 가중치 해시, 토큰 ID, 응답 예시 확보 |
| 1. CPU CLI | Ubuntu 24.04 x86-64, GCC 13, C++20, CMake 3.24 이상, Ninja | `doctor`, `inspect`, `plan`, `run`, CPU 벤치마크 | 모델 없는 CTest와 소형 GGUF 추론 통과 |
| 2. CPU 서버 | 1단계 환경과 `DR_SERVER=ON` | 여러 모델 상주, 채팅, 스트리밍, 직접·자동 파이프라인 | 서버 재시작 없이 모델 전환·취소·복구 통과. **첫 배포** |
| 3. 분석 | `DR_MODELS=ON` 단독 빌드, 이후 `DR_MEDIA=ON`과 `DR_SERVER=ON` | Whisper 전사, 이미지·영상 분석, 업로드 연결 | 한국어 음성·이미지·회전 영상의 CLI와 HTTP 대조 |
| 4. 생성 | `DR_GENERATION=ON` | TTS, 이미지, 영상 생성과 결과 전달 | 합성 테스트와 실제 가중치 검증을 구분해 모델별로 공개 |
| 5. CUDA | 별도 NVIDIA 장비, `DR_CUDA=ON` | GPU 및 혼합 배치, VRAM 예산, 생성 가속 | GPU 상주·해제·수치 대조 통과. 장치별 지원표 작성 |

1단계가 끝나면 CUDA 텍스트 경로를 병행할 수 있다. CUDA 미디어 생성의 최종 판정에는 4단계가 필요하다. Ubuntu 검증 후 Debian 12 x86-64에서 CPU 빌드를 재현하고 Clang 빌드를 추가한다. ARM64, 다른 GPU 계열, 여러 GPU 분산 실행은 후속 조사 대상으로 둔다. Windows와 Linux는 같은 모델 코드, 설정 형식, [HTTP API](pipelines.md)를 공유한다.

## 2. 운영체제 의존성을 분리하는 경계

새 디렉터리 `src/platform/`에 공통 C++ 인터페이스와 Windows·Linux 구현을 둔다. CMake가 대상 구현만 선택한다. 기존 Windows 동작을 먼저 공통 인터페이스 뒤로 옮기고 같은 테스트를 통과한 다음 Linux 구현을 추가한다. 아래 명칭은 제안이며 파일이 아직 생성되지는 않았다.

| 경계 | 현재 의존 위치 | Linux에서 구현할 일 |
| --- | --- | --- |
| 파일 열기와 매핑 | [GGUF](../src/gguf/gguf.cpp), [Safetensors](../src/safetensors/safetensors.cpp) | 파일 설명자, 크기, 읽기 전용 `mmap`을 한 객체가 소유한다. `fstat`으로 종류와 길이를 검사하고 마지막 텐서 뷰가 사라질 때 해제한다. 분할 파일과 4 GiB 초과 오프셋을 검사한다. |
| 인자·문자열·경로 | [CLI 진입점](../apps/cli/main.cpp), [명령 처리](../apps/cli/commands.h), [토크나이저](../src/gguf/tokenizer.cpp) | Windows의 `wmain`과 Linux의 `main`에서 UTF-8 인자로 변환한 뒤 명령 처리를 공유한다. ICU의 정규식과 정규화를 명시적으로 링크한다. 한국어·공백 경로와 대소문자, UTF-8 토큰 조각을 검사한다. |
| 장치와 수치 연산 | [CPU 기능 검사](../src/backends/cpu/cpu.cpp), [Session](../src/runtime/session.cpp) | OS의 AVX 상태 저장 지원과 AVX2·FMA·F16C를 확인한다. DirectX의 FP32→FP16 변환을 이식 가능한 함수로 분리하고 부호 있는 0, 반올림 경계, 비정규수, 무한대와 NaN을 시험한다. |
| 메모리와 통계 | [세션](../src/runtime/session.cpp), [분석](../src/service/analysis.cpp), [텐서 통계](../src/tensor/ops.cpp), [생성](../src/service/synthesis.cpp) | 호스트 가용 RAM과 적용되는 cgroup 메모리 제한 중 작은 여유량을 기준으로 삼는다. 프로세스 RSS·최대 RSS·I/O를 바이트 단위로 기록한다. 측정할 수 없는 값은 0과 구별한다. |
| 해시·난수·출력 | [서비스](../src/service/service.cpp), [서버](../apps/server/server.cpp), [생성](../src/service/synthesis.cpp) | Linux에서 SHA-256은 OpenSSL EVP, 작업 ID와 임시 이름은 OS 난수로 생성한다. 모델 검증과 출력 공개 규칙은 아래 절의 테스트로 고정한다. |
| 환경 변수와 종료 | [CLI](../apps/cli/commands.h), [SkyReels](../src/model/skyreels/transformer.cpp), [GPU 실행](../src/tensor/sky_cuda.cpp) | `getenv_s`, `_dupenv_s` 호출을 공통 읽기 함수로 옮긴다. SIGINT·SIGTERM은 종료 요청만 전달하고 워커가 작업 취소와 자원 정리를 맡는다. |

### 파일 검증과 수명

Windows 코드는 읽기 핸들로 가중치 파일의 쓰기와 이름 변경을 제한한다. Linux의 일반적인 로컬 파일 시스템에서 [`flock`](https://man7.org/linux/man-pages/man2/flock.2.html)은 협조하는 프로세스 사이의 잠금이다. 매핑된 파일이 잘리면 [`mmap` 접근 시 SIGBUS](https://man7.org/linux/man-pages/man2/mmap.2.html)가 발생할 수 있다. 이 차이를 첫 서버 배포의 주요 위험으로 관리한다.

1. 모델 디렉터리를 기준으로 실제 파일을 열고, 분할 파일은 같은 디렉터리의 일반 파일만 허용한다. 심볼릭 링크와 디렉터리 밖 참조를 거부한다. 검증한 파일 설명자를 로더에 전달해 해시 검사 후 경로를 다시 여는 구간을 없앤다.
2. 배포 모델은 읽기 전용의 버전별 디렉터리에 설치한다. 업데이트는 새 버전을 검증한 뒤 교체하며 사용 중인 파일을 덮어쓰지 않는다. 변경 가능성을 배제할 수 없는 저장소에서는 서버 전용 복사본을 만들고 해시를 확인한 뒤 매핑한다. 안전한 복사본을 확보하지 못하면 로드를 거부한다.
3. 생성 모델의 요청 간 검증 생략은 파일 불변성을 보장할 때만 켠다. 초기 Linux 구현은 재검증을 기본으로 두고, 모델 상주와 해시 검증 캐시의 적중 여부를 따로 기록한다. 파일 교체, 잘림, 해시 불일치, 임시 공간 부족을 실패 테스트에 넣는다.
4. 서버 전용 임시 디렉터리는 소유자만 접근하도록 만들고 포트별 잠금으로 중복 실행을 감지한다. 취소·실패 시 중간 파일을 지우고 다운로드 중인 최종 파일은 마지막 사용자가 놓을 때까지 유지한다. CLI 출력은 대상 디렉터리에 임시 파일을 만든 뒤 공개한다. 덮어쓰기 금지에는 [`renameat2`의 `RENAME_NOREPLACE`](https://man7.org/linux/man-pages/man2/rename.2.html)를 사용하고 지원하지 않는 파일 시스템에서 기존 파일이 덮어써지지 않는지 검증한다.

## 3. 구현 순서와 완료 조건

### 0–1단계 · 빌드와 CPU

- [Windows 빌드](../scripts/build.ps1)로 기본·서버·생성 구성을 각각 검증한다. 커밋, 컴파일러, 백엔드, 모델 SHA-256, 문맥 길이, 입력과 기대 출력을 기록한다. 저장소에는 작은 테스트 데이터와 재현 명령만 둔다.
- 최상위 플랫폼 제한을 지원 대상별 검사로 바꾼다. MSVC 플래그와 `bcrypt`, `psapi`, `ws2_32`는 Windows에 한정한다. Linux는 `Threads::Threads`, ICU의 `uc`·`i18n`, OpenSSL의 `Crypto`를 필요한 타깃에 연결한다. 기본 CLI에도 해시 계산이 있으므로 서버 없이 링크되는지 확인한다.
- AVX2 파일과 빌드 중 생성하는 `generated.cpp`, `projection_avx2.cpp`에만 필요한 SIMD 옵션을 준다. 실행 파일 전체에 `-march=native`를 적용하지 않는다. GCC에서 스칼라 경로와 최적화 경로를 분리하고 비지원 CPU에서 잘못된 명령어가 실행되지 않는지 확인한다.
- GGUF 파일 매핑, 분할 파일명, UTF-8, FP16 변환, 메모리 통계를 이식한다. [런타임 테스트](../tests/runtime_test.cpp)와 [토크나이저 대조](../tests/verify_tokenizers.py)에서 동일한 입력 ID를 확인한다. 짧은 고정 프롬프트의 greedy 토큰이 다르면 처음 달라진 토큰과 로짓 차이를 기록하고 원인을 확인한다.
- 기존 PowerShell 빌드를 유지하고 공통 옵션을 `CMakePresets.json`으로 옮긴다. Linux용 의존성 준비 스크립트와 CI를 추가한다. 테스트 코드의 `wmain`, 환경 변수 설정, Windows 전용 해시 함수도 각 기능과 함께 이식해 테스트 실행 파일까지 빌드한다.

### 2단계 · 백그라운드 서버와 파이프라인

- [의존성 준비 스크립트](../scripts/setup-multimodal.ps1)의 JSON·HTTP 헤더 버전과 SHA-256을 두 OS가 공유하는 목록으로 옮긴다. 일치하는 헤더가 있으면 오프라인 빌드도 허용한다.
- [서버](../apps/server/server.cpp)의 루프백 바인딩, 요청 크기·대기열 제한, 작업 ID, 타임아웃, 취소, 결과 만료를 유지한다. [모델 캐시](../src/service/service.cpp)와 [단계 연결](../src/service/transfer.cpp)은 기존 로직을 공유한다. 서버 한 개가 추론 워커 하나를 사용하는 구조도 유지한다.
- 호출 프로그램이 자식 프로세스로 시작하고 `GET /health`를 기다리는 방식을 먼저 제공한다. 장기 실행용으로 선택적인 systemd 사용자 서비스 예시를 추가한다. 절대 설정 경로, 작업 디렉터리, 임시 경로를 명시하고 종료 후 같은 포트에서 재시작한다.
- 두 언어 모델을 미리 올린 뒤 A → B → A를 실행한다. 마지막 A의 `text_load_ms`가 0인지 확인한다. 상주 한도가 2일 때 C를 요청하면 B가 해제돼야 한다. 직접 호출과 파이프라인의 최종 토큰을 비교하고, 자동 계획은 미리보기·실행·잘못된 참조·취소를 각각 검사한다.

### 3–4단계 · 미디어와 생성

- [FFmpeg 빌드](../src/media/ffmpeg.cmake)의 Windows DLL 복사와 Linux 라이브러리 탐색을 분리한다. Linux는 `pkg-config`로 `libavformat`, `libavcodec`, `libavutil`, `libswscale`, `libswresample`을 찾는다. 기존 SDK와 같은 FFmpeg 8.1을 첫 비교 대상으로 삼고 배포판 기본 버전은 별도 시험한다.
- [인코더](../src/media/encode.cpp)가 찾는 `png`와 `libopenh264`를 실제 실행 환경에서 검사한다. 분석만 가능한 환경과 생성 가능한 환경을 구분해 진단한다. 회전, 가변 프레임 간격, 음성 시작 지연, 무음, 손상 입력을 재검증한다.
- [TTS](../src/model/qwen3_tts/text.cpp), [이미지](../src/model/diffusion/tokenizer.cpp), [영상](../src/model/skyreels/text.cpp)의 Windows 문자 분류·정규화와 환경 변수 처리를 포팅한다. 한글 조합형·분해형, 이모지, 공백, 대소문자별 토큰 ID를 대조한다. Windows 전용 페이지 미리 읽기는 성능 측정 전까지 비활성화한다.
- [생성 HTTP 테스트](../tests/verify_generation.py)의 파일 잠금 가정은 운영체제별로 나눈다. 공통 기준은 검증하지 않은 파일을 사용하지 않는 것이다. 테스트용 생성기로 PNG → MP4의 입력 해시, 최종 다운로드와 실패 정리를 검증한다. 실제 가중치로는 WAV 샘플 수, PNG 크기, MP4 프레임 수와 출력 품질을 따로 기록한다.

### 5단계 · CUDA와 배포

- Linux에서는 CUDA 옵션을 켠 경우에만 툴킷을 탐색한다. [일반 커널](../src/backends/cuda/kernels.cu)과 [영상 커널](../src/backends/cuda/sky.cu)을 CMake CUDA 타깃으로 빌드한다. Windows 전용 `.obj`, `/MD`, `nvcc.exe` 경로를 분리한다. 선택적 cuBLAS 비교는 라이브러리가 없어도 기본 커널이 동작해야 한다.
- 첫 GPU 비교 대상은 기존 GTX 1070의 `sm_61`과 CUDA 12.9 계열이다. [NVIDIA의 12.9 Update 1 검증표](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-installation-guide-linux/index.html)는 x86-64 Ubuntu 24.04의 범위를 24.04.2까지로 명시한다. 실제 시험한 Ubuntu 패치 버전, 커널, 드라이버, GCC, CUDA 조합을 기록하고 다른 조합은 별도로 판정한다.
- `resident_vram_mib`와 `reserve_mib`를 각각 조절해 두 세션의 공존, GPU 세션 해제, `cuda`의 예산 초과 거부, `auto`의 CPU 전환을 재현한다. 모델별 GPU 바이트의 합과 서버의 `memory.resident_gpu_bytes`를 비교한다. 장치 전체 사용량과 생성 중 임시 할당량은 별도 지표로 남긴다.

## 4. 검증과 릴리스

이식 후 저장소 루트에서 실행할 첫 CPU 서버 검증 예시다. C++ 빌드와 CTest 이후의 Python 검사는 테스트 도구와 [샘플 모델](../configs/multimodal.json)을 준비한 환경에서 실행한다.

```bash
cmake -S . -B build/linux-server -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON -DDR_SERVER=ON
cmake --build build/linux-server --parallel 4
ctest --test-dir build/linux-server --output-on-failure
dr=./build/linux-server/DumbRunner
"$dr" doctor
"$dr" bench npu --config configs/npu.ini
python3 tests/verify_http.py --exe "$dr" --skip-models
python3 tests/verify_pipeline.py --exe "$dr"
```

| 검증 시점 | 필수 확인 사항 |
| --- | --- |
| 변경마다 | Windows MSVC와 Ubuntu GCC에서 기본·서버 빌드, CTest, 모델 없는 HTTP 오류 처리, 문서에 적은 명령 및 필수 테스트 등록 여부 |
| 미디어·생성 변경마다 | 두 플랫폼에서 해당 기능 빌드, FFmpeg 샘플, 합성 생성기, 업로드와 중간 파일 정리. 생략한 검사는 사유와 함께 표시 |
| 실모델 검증 장비 | [파이프라인](../tests/verify_pipeline.py)의 `--planner`로 자동 계획을 검증하고 서로 다른 두 GGUF로 상주를 확인한다. GPU 장비에서는 `verify_pipeline.py --cuda`와 [`verify_http.py --memory-test`](../tests/verify_http.py)를 실행한다. |
| 배포 후보마다 | 깨끗한 Ubuntu 환경에서 설치·시작·종료·재시작, 한글 경로, 낮은 RAM·VRAM, 포트 충돌, 출력 공간 부족, 장시간 반복 시 파일 설명자와 메모리 증가 여부 확인 |

배포물에는 실행 파일, 설정 예시, 의존성·라이선스 목록, 체크섬, 검증한 기능표를 포함한다. 모델 파일은 별도로 관리한다. 실패한 기능은 해당 빌드 옵션에서 제외하고 이전 실행 파일과 설정으로 복구할 수 있도록 버전별로 보존한다. 첫 배포의 승인 기준은 2단계까지의 CPU 서버 동작과 기존 Windows 회귀 검사의 통과다.
