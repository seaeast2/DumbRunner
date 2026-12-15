# DumbRunner 구조 안내: 요청 하나가 결과가 되기까지

**기준:** [`4f42377`](https://github.com/seaeast2/DumbRunner/commit/4f4237780e19408c3dc7889b4954b67f8f03a488)의 소스와 검증 기록. 이 안내서를 작성하면서 모델이나 GPU를 새로 실행하지 않았다.

DumbRunner는 Windows x64에서 **이미 학습된 모델을 실행하는 C++ 프로그램**이다. 로컬 명령으로 텍스트를 생성하거나, 빌드 옵션에 따라 음성을 받아쓰고 이미지·동영상을 분석하거나 생성할 수 있다. 모델마다 실행 코드가 따로 있다. 이름에 등장하는 “컴파일러”는 모델 전체를 임의로 받아 컴파일하는 제품 기능이 아니라, 일부 연산에서 쓰는 **커널 코드 생성 실험**이다.

처음 읽는다면 [1절](#1-프로그램에-들어오는-두-가지-길)에서 `run`과 `serve`를 구분하고, NPU 컴파일러와 연결되는 부분이 궁금하면 [4절](#4-컴파일러와-가상-npu는-어디까지-하는가)을 먼저 보면 된다.

## 1. 프로그램에 들어오는 두 가지 길

```mermaid
flowchart TD
    A["터미널: DumbRunner run"] --> T["텍스트 실행: 모델 + Session"]
    B["터미널: transcribe · analyze · speak · image · video"] --> E["서비스 Engine"]
    C["로컬 HTTP 요청<br/>브라우저·Worker·로컬 클라이언트"] --> Q["서버: 입력 확인과 요청 큐"]
    Q --> E
    E -->|"채팅"| T
    E -->|"미디어 분석"| M["FFmpeg 입력 해석 → 음성·시각 모델"]
    E -->|"미디어 생성"| G["음성·이미지·영상 모델 → 인코딩"]
    T --> R["텍스트 또는 응답"]
    M --> R
    G --> F["WAV · PNG · MP4 또는 Worker용 RGB24"]
```

- **명령 시작점:** [`apps/cli/main.cpp`](../apps/cli/main.cpp)의 `wmain`은 [`commands.h`](../apps/cli/commands.h)의 `run_cli`로 넘긴다. `run`은 명령에 지정한 GGUF를 직접 열고 모델과 세션을 구성한다.
- **서버 시작점:** `serve`는 설정에서 모델 이름·경로·장치 옵션을 읽고 [루프백 HTTP 서버](../apps/server/server.cpp)를 시작한다. 서버는 요청을 접수해 큐에 넣고 [`Engine::execute`](../src/service/service.cpp)에서 채팅·분석·생성을 구분한다. `/health`는 서버 응답 여부를, `/v1/models`는 모델별 상태를 볼 때 쓴다. 둘은 같은 검사가 아니다.
- **빌드에 따라 쓸 수 있는 기능이 다르다.** 기본 빌드는 텍스트/CPU 실행부터 시작한다. CUDA는 선택이며, 이미지·음성 입력과 서버·미디어 생성은 [CMake 옵션](../CMakeLists.txt)에 따라 포함된다. `doctor`로 현재 빌드와 장치부터 확인한다.

## 2. 텍스트 모델: 입력을 한 번 읽고 토큰을 하나씩 만든다

```mermaid
flowchart LR
    A["GGUF 파일"] --> B["ModelIndex<br/>가중치와 모델 정보 읽기"]
    B --> C["Model<br/>지원 아키텍처와 텐서 모양 확인"]
    P["입력 문자열"] --> K["Tokenizer<br/>문자열을 토큰 ID로"]
    C --> S["Session<br/>레이어 배치, 작업 버퍼, KV 등 상태"]
    K --> S
    S --> F["prefill<br/>입력 토큰을 먼저 처리"]
    F --> D["decode<br/>다음 토큰을 선택하고 반복"]
    D --> O["토큰을 다시 문자로"]
    D -.-> S
```

| 코드 | 하는 일 |
| --- | --- |
| [`src/gguf/`](../src/gguf/gguf.h), [토크나이저](../src/gguf/tokenizer.cpp) | GGUF를 읽고 입력 문자를 모델의 토큰 ID로 바꾼다. 양자화된 GGUF는 학습된 가중치를 저장한 파일이다. |
| [`model.cpp`](../src/model/model.cpp) | 지원하는 모델 아키텍처를 고르고 가중치 이름·형상을 확인한 뒤 레이어에 연결한다. GGUF라는 확장자가 같아도 모든 모델이 실행되는 것은 아니다. |
| [`session.cpp`](../src/runtime/session.cpp) | 레이어 순서대로 연산을 실행한다. `plan()`이 장치 배치와 작업 공간을 계산하고, 세션은 KV 캐시 등 이전 토큰을 처리한 상태를 보관한다. |
| [`generation.cpp`](../src/service/generation.cpp) | 입력을 먼저 처리한 뒤 토큰을 선택하고, 종료 토큰이나 길이 한도까지 반복한다. CLI와 서버가 이 생성 루프를 공유한다. |

CPU와 CUDA는 모델 파일의 종류가 아니라 **연산을 실행할 경로**다. 텍스트의 혼합 실행은 일반 생성에서 앞쪽 연속 레이어를 CPU, 뒤쪽 레이어를 GPU에 배치할 수 있다. `bench ffn`이 한 층의 FFN 채널을 나눠 두 장치에서 비교하는 실험과는 별개다. `bench model`에서는 prefill과 decode를 나눠 본다. 프롬프트가 긴 경우와 출력 토큰이 많은 경우의 비용이 다르기 때문이다.

## 3. 음성·영상: 분석과 생성은 서로 다른 길이다

| 요청 | 실행 흐름 |
| --- | --- |
| `transcribe` | FFmpeg로 입력 음성을 읽고 Whisper로 받아쓴다. |
| `analyze` | 이미지나 영상 프레임을 해석한다. 시각 인코더가 만든 벡터를 언어 모델 입력에 연결한다. 요청 방식에 따라 음성·화면을 함께 다룬다. |
| `speak` | 텍스트를 Qwen3-TTS 경로로 실행해 음성 샘플을 만들고 WAV로 저장한다. |
| `image` | Stable Diffusion 1.5 경로에서 이미지 생성 후 PNG로 저장한다. |
| `video` | 시작 이미지·프롬프트를 SkyReels 조건으로 바꾼 뒤 잠재표현을 단계적으로 갱신하고 화면으로 디코딩한다. |

분석은 [`analysis.cpp`](../src/service/analysis.cpp), 생성은 [`synthesis.cpp`](../src/service/synthesis.cpp)에서 갈라진다. `Engine`이 텍스트 모델을 메모리에 유지하는 경로가 있지만, 모델을 바꾸거나 멀티미디어 생성으로 넘어갈 때는 이를 비우는 경우가 있다. 따라서 같은 요청을 반복한 시간과 모델을 처음 읽은 시간을 같이 비교하면 안 된다.

### 영상 요청 한 건

```mermaid
flowchart TD
    A["입력 이미지 + 문장 + 길이 + seed"] --> B["설정·모델 검증<br/>장치와 메모리 예산 확인"]
    B --> C["조건 만들기<br/>UMT5 문장 · CLIP 이미지 · VAE 시작 잠재값"]
    C --> D["SkyReels 확산<br/>잠재표현을 여러 단계 갱신"]
    D --> E["VAE 디코더<br/>잠재표현 → RGB 프레임"]
    E --> F["요청에 필요한 프레임만 출력<br/>MP4 또는 Worker용 RGB24"]
    F --> G["파일 크기·프레임 수 확인, 해시 기록"]
```

[SkyReels `video.cpp`](../src/model/skyreels/video.cpp)의 `condition → diffuse → decode_vae`를 먼저 보면 확산 모델 세부 코드를 몰라도 큰 흐름을 따라갈 수 있다. 모델이 처리하는 프레임 수와 실제 내보내는 프레임 수는 다를 수 있다. 검증 기록의 544×544, 250 ms 사례는 **9장 추론·6장 출력**이다.

## 4. 컴파일러와 가상 NPU는 어디까지 하는가?

여기서는 세 가지를 분리하면 이해하기 쉽다. 이름에 “GPU”나 “그래프”가 붙었다고 모두 같은 기능은 아니다.

```mermaid
flowchart TD
    Q["QLinear: 양자화 선형 연산"] --> L["LoopIR: 블록과 행 묶음 표현"]
    L --> A["실험 1: 빌드 때 C++ 생성<br/>MSVC → CPU AVX2"]
    Q --> N["실험 2: 가상 NPU용 타일 명령 생성<br/>CPU에서 모의 실행"]
    P["Qwen 시각 인코더의 노드"] --> G["별도 경로: Graph의 버퍼 수명 계획<br/>등록된 커널을 순서대로 실행"]
    S["실제 CUDA 경로"] --> K["별도 .cu 커널<br/>빌드 때 nvcc로 컴파일"]
```

**① CPU 커널 코드 생성.** [`ir.h`](../src/compiler/ir.h)의 `QLinear`는 양자화된 가중치로 선형 연산을 한다는 표현이다. `LoopIR`는 반복에 필요한 블록 수, 행 묶음 같은 정보를 담는다. [`codegen.cpp`](../src/compiler/codegen.cpp)와 [CMake](../CMakeLists.txt)는 지원하는 형식용 C++ 코드를 빌드 중에 생성하고 MSVC로 컴파일한다. 실행 중 모델 전체를 CPU 기계어로 바꾸는 JIT가 아니다. `--backend generated` 비교에서는 `generated_gemv`와 `fallbacks`를 함께 봐야 실제 생성 코드가 쓰였는지 알 수 있다. CUDA 커널은 [별도 소스](../src/backends/cuda/kernels.cu)에서 온다.

**② 가상 NPU 타일링.** [`compile_npu`](../src/compiler/ir.cpp)는 Q8_0·Q4_0 선형 연산을 타일로 나누고, 내부 메모리에 데이터를 올린 뒤 정수 내적·스케일 누적을 하고 결과를 내보내는 명령 목록을 만든다. [`npu.ini`](../configs/npu.ini)는 가상의 타일 크기와 SRAM 한도를 정의한다. [단위 테스트](../tests/compiler_test.cpp)의 한 입력은 작업 공간 **3,200바이트**, 모델이 계산한 DMA **2,176바이트**를 기대하며, SRAM을 3,199바이트로 줄이면 거부하는지도 확인한다. 이 수치는 **시뮬레이터의 규칙과 용량 계산을 검산한 것**이며 물리 NPU의 실측 전송량·지연이 아니다.

**③ 실제 시각 모델의 버퍼 계획.** [`vision.cpp`](../src/model/qwen35_vision/vision.cpp)는 `tensor::Graph`에 노드를 의존 순서대로 등록한다. [`Graph::plan()`](../src/tensor/graph.cpp)은 각 중간값을 마지막으로 읽는 노드를 찾아, 그 커널이 끝난 뒤 버퍼 영역을 재사용한다. 노드들은 모델 코드에서 직접 만든다. 같은 파일에 `linear + residual` 노드가 있지만, 코드가 그 노드를 명시적으로 만들기 때문에 임의의 모델 그래프에서 융합 패턴을 자동으로 찾는 패스의 증거는 아니다.

NPU JD에 맞춰 보면 **②는 타일·메모리 크기·데이터 이동량의 기능 시뮬레이션**, **③은 중간 텐서 수명과 작업 메모리 계획**의 예다. 둘을 실제 NPU에서 모델을 끝까지 컴파일하고 실행한 경험과는 분리해서 봐야 한다.

## 5. Worker는 모델 실행기와 별개다

```mermaid
flowchart LR
    A["GameBox 원격 작업 큐"] <-->|"작업 받기 · 결과 보고"| B["GameBox Worker"]
    B --> C["DumbRunner 공급자 어댑터"]
    C <-->|"로컬 HTTP · 상태 · 파일"| D["DumbRunner 서버"]
    D --> E["로컬 모델과 CPU·GPU"]
```

[Worker 패치](../integrations/worker/worker.patch)가 작업 슬롯을 보고하고 기존 서비스 큐와 연결한다. [`dr_client.py`](../integrations/worker/dr_client.py)는 로컬 서버에 생성을 요청하고 결과·해시를 확인하는 어댑터다. 로컬 DumbRunner 서버가 원격 큐에 직접 접속하는 구조는 아니다. 영상 Worker 경로에서는 서버가 지원하는 RGB24 출력과 Worker의 원본·미리보기 인코딩도 구분한다.

**모델 준비와 운영 자격은 별개다.** 이 기준 커밋의 패치는 FP32 영상 프로필의 `DR_VIDEO_PROFILE_QUALIFIED`를 `False`로 유지한다. 패치가 적용된 Worker는 로컬 서버에서 영상 모델이 준비되어 있어도 새 FP32 영상 작업을 요청하지 않는다. 자동으로 BF16으로 바꾸지도 않는다. 이는 저장소 패치의 동작이며 현재 배포된 Worker에 적용되어 있다는 뜻은 아니다. [검증·보류 근거](multimodal-generation-optimization-validation.md)

## 6. 성능 기록에서 무엇을 봐야 하나?

| 질문 | 먼저 볼 값 |
| --- | --- |
| 텍스트가 느린가? | 첫 토큰까지의 시간, 이후 토큰 지연, 실제 GPU 층 수, H2D/D2H, CPU/GPU 계산 횟수 |
| 영상이 느린가? | 모델 파일 검증, 문장·이미지 조건 처리, 확산, VAE, 인코딩을 나눠 본 시간 |
| 기다리는 시간인가? | 서버의 `queue_ms`와 실행 시간, Worker 쪽의 원본·미리보기 생성 시간 |
| 품질이 좋아졌나? | 디코딩·시간 기준, 반복 재현성, 움직임 품질을 별개로 판단 |

예를 들어 보관된 최종 로컬 Worker 재시험은 GTX 1070에서 250 ms 한 건의 **서버 1,219.44초 / Worker 1,222.53초**를 기록했다. 확산 자체는 410.13초였다. 이 한 건에서 Worker 쪽 추가 시간은 3.09초라, MP4 포장만 빨라져도 전체가 크게 개선되기는 어렵다. 이 시험은 원격 작업 수신·업로드를 하지 않았다. 별도의 같은 서버 동작 대조는 **0/3**이라, 파일이 재생되고 빠르게 나왔다는 사실이 움직임을 검증하지는 않는다. 다른 GPU나 길이에 대한 예측으로 사용하지 않는다. [원본 측정과 제한](multimodal-generation-optimization-validation.md)

## 7. 처음 실행한다면

Windows 빌드 후 저장소 루트에서 실행한다. 아래 경로는 [README](../README.md)의 `build/ninja-cpu`를 예로 든 것이다.

```powershell
$exe = '.\build\ninja-cpu\DumbRunner.exe'
& $exe doctor
& $exe bench npu --config configs/npu.ini
ctest --test-dir build/ninja-cpu --output-on-failure
```

`bench npu`는 가상 장치와 테스트 데이터를 사용한다. 물리 NPU나 모델 다운로드 없이 **타일, SRAM, 모의 DMA, 참조 계산과의 일치**를 읽어볼 수 있어서 컴파일러 쪽을 처음 익히기에 적합하다. 테스트 대상이 있으면 [CMake 테스트 목록](../CMakeLists.txt)에서 `compiler`, `runtime`, `tensor` 등 어떤 빌드로 어떤 검사가 생성되는지 확인한다. 생성용 테스트 바이너리에는 합성 모델을 쓰는 경로도 있으므로, HTTP 테스트 통과를 실제 모델 품질 검증으로 해석하지 않는다.
