# DumbRunner 구조 안내 — 요청 하나가 결과가 되기까지

[기준 커밋 `9bfe1cf`](https://github.com/seaeast2/DumbRunner/commit/9bfe1cf0e66800a06822ea49419db09080f1cde0)의 소스와 기존 검증 기록을 바탕으로 작성했다. Ubuntu를 시작으로 Linux를 지원하기 위한 작업은 [이식 계획](linux-porting-plan.md)에 정리했다.

DumbRunner는 Windows x64에서 **이미 학습된 모델을 실행하는 C++ 프로그램**이다. 로컬 명령으로 텍스트를 생성하거나, 빌드 옵션에 따라 음성을 받아쓰고 이미지·동영상을 분석하거나 생성할 수 있다. 모델마다 실행 코드가 따로 있다. 이름에 등장하는 “컴파일러”는 모델 전체를 임의로 받아 컴파일하는 제품 기능이 아니라, 일부 연산에서 쓰는 **커널 코드 생성 실험**이다.

다른 프로그램에서 DumbRunner를 백그라운드로 쓰려면 [서버의 모델 상주 방식](#여러-모델을-메모리에-유지하는-방법)과 [파이프라인 실행 흐름](#한-요청에서-여러-모델을-연결하는-방법)을 먼저 보면 된다. 커널 코드 생성과 가상 NPU는 [4절](#4-컴파일러와-가상-npu는-어디까지-하는가)에서 다룬다.

## 1. 프로그램에 들어오는 두 가지 길

```mermaid
flowchart TD
    A["터미널: DumbRunner run"] --> T["텍스트 실행: 모델 + Session"]
    B["터미널: transcribe · analyze · speak · image · video"] --> E["서비스 Engine"]
    C["호출 프로그램 · Worker<br/>루프백 HTTP"] --> Q["입력 확인 → 공용 큐 → 추론 워커 1개"]
    Q -->|"단일 작업"| E
    Q -->|"파이프라인"| P["run_pipeline<br/>직접 지정 또는 내부 LLM 계획"]
    P -->|"단계마다 호출"| E
    E -->|"채팅"| T
    E -->|"미디어 분석"| M["FFmpeg 입력 해석 → 음성·시각 모델"]
    E -->|"미디어 생성"| G["음성·이미지·영상 모델 → 인코딩"]
    T --> R["텍스트 또는 응답"]
    M --> R
    G --> F["WAV · PNG · MP4 또는 Worker용 RGB24"]
```

- [`apps/cli/main.cpp`](../apps/cli/main.cpp)의 `wmain`은 [`commands.h`](../apps/cli/commands.h)의 `run_cli`로 넘긴다. `run`은 명령에 지정한 GGUF를 직접 열고 모델과 세션을 구성한다. 명령이 끝나면 세션도 사라진다.
- `serve`는 설정에서 모델 이름·경로·장치 옵션을 읽고 [루프백 HTTP 서버](../apps/server/server.cpp)를 시작한다. 호출 프로그램은 별도 UI 없이 서버를 계속 띄워 두고 요청 사이에 [`Engine`](../src/service/service.h)을 재사용한다. `GET /health`로 서버 응답 여부를, `GET /v1/models`로 모델별 상태를 확인한다.
- **빌드에 따라 쓸 수 있는 기능이 다르다.** 기본 빌드는 텍스트/CPU 실행부터 시작한다. CUDA는 선택이며, 이미지·음성 입력과 서버·미디어 생성은 [CMake 옵션](../CMakeLists.txt)에 따라 포함된다. `doctor`로 현재 빌드와 장치부터 확인한다.

### 여러 모델을 메모리에 유지하는 방법

**서버 한 개가 여러 모델을 메모리에 유지하고 한 번에 한 작업을 실행한다.** HTTP 스레드는 요청을 접수하고 상태 조회와 취소를 처리한다. [`Queue::run`](../apps/server/server.cpp)의 추론 워커 하나가 모델을 사용한다. 긴 영상 작업이 진행 중이면 이미 상주한 언어 모델로 보낸 새 채팅도 큐에서 기다린다.

설정의 `text`와 `radio` 외에 `languages` 배열로 언어 모델을 추가할 수 있다. `serve --preload A,B`는 등록한 두 언어 모델 ID를 순서대로 미리 읽는다. 이후 요청에서 [`Engine::find`와 `load`](../src/service/service.cpp)는 해당 모델이 있으면 최근 사용 목록의 끝으로 옮기고 세션을 재사용한다. 없으면 파일을 검증한 뒤 새 세션을 만든다. 각 언어 모델에는 별도의 토크나이저와 KV 캐시가 있다. 대화 입력은 요청마다 초기화하며, 지원하는 CPU 세션에서는 명시한 범위 안에서 일치하는 입력 접두부를 재사용할 수 있다.

| 설정과 기본값 | 적용 범위 |
| --- | --- |
| `max_resident_models = 4` | 유지하는 언어 세션, Whisper 인식기, 시각 인코더의 합계다. 1~64개로 지정한다. |
| `resident_vram_mib = 0` | 모든 언어 세션의 GPU 가중치, KV 등 상태, 작업 공간을 합친 상한이다. 0이면 별도 상한을 두지 않는다. |
| `reserve_mib = 512` | GPU 배치를 계산할 때 장치에 남겨 둘 여유 공간이다. 생성 단계가 쓰는 임시 메모리도 별도로 고려한다. |

예를 들어 두 모델을 함께 올릴 메모리가 있고 상주 한도가 2개라면 A → B → A → C 순서에서 세 번째 요청은 A를 재사용한다. 네 번째 요청에서는 가장 오래 사용하지 않은 B를 내리고 C를 올린다. 이런 교체 방식을 LRU라고 한다. **상주 여부와 GPU 점유량**은 따로 확인한다. `resident: true`인 CPU 모델은 `resident_gpu_bytes`가 0일 수 있다.

[`plan()`](../src/runtime/session.cpp)은 남은 언어 세션 예산과 실제 GPU 여유 공간을 함께 검사한다. `auto`는 일부 또는 전체 레이어를 CPU에 배치할 수 있다. `cuda`에서 GPU 예산을 초과하면 GPU 메모리를 쓰는 세션 중 가장 오래 사용하지 않은 세션을 해제하고 다시 시도한다. 더 해제할 수 없으면 메모리 오류를 반환한다.

### 한 요청에서 여러 모델을 연결하는 방법

`POST /dr/v1/pipelines`는 하나의 작업 ID를 반환한다. [`run_pipeline`](../src/service/transfer.cpp)은 그 작업 안에서 각 단계를 순서대로 [`Engine::execute`](../src/service/service.cpp)에 전달한다. 단계 사이에 다른 큐 작업이 끼어들지 않는다.

```mermaid
flowchart TD
    A["호출 프로그램"] -->|"steps 직접 지정 · 최대 16단계"| B["순서와 참조 검사"]
    A -->|"planner + goal"| C["내부 LLM이 모델·지시문·옵션 선택"]
    C --> D["서버가 ID와 입력 연결 생성 · 최대 8단계<br/>모델·옵션·참조 검사"]
    D -->|"plan_only = true"| P["계획만 반환"]
    B --> E["단계 실행 예시 · chat"]
    D -->|"바로 실행"| E
    E -->|"텍스트"| F["image"]
    E -.->|"직접 지정 시 같은 텍스트 재사용 가능"| G["video"]
    F -->|"PNG"| G
    G --> H["최종 응답과 MP4"]
```

- **직접 지정**은 앞 단계의 ID를 사용한다. 예를 들어 `chat`의 ID가 `scene`이면 `image`의 `prompt`에 `{"$from":"scene"}`을 넣는다. 생성된 그림의 ID가 `still`이면 `video` 단계의 `file`에 `"still"`을 지정한다. 같은 결과를 여러 번 참조해도 실행은 순차적이다.
- **자동 구성**에서는 `PlanPrefix`가 LLM의 출력을 등록된 모델과 호출 형식으로 제한한다. `expand_plan`이 최근 텍스트와 미디어의 참조를 만들고 `check_plan`이 형식과 파라미터를 확인한다. 같은 호출이 반복되면 첫 반복 직전까지만 사용한다. 계획 검사 실패 시 한 번 더 생성한다. 형식이 맞아도 목표가 누락될 수 있으므로 비용이 큰 작업은 `plan_only`로 확인한 뒤 반환된 `result`를 직접 지정 요청으로 보내면 된다.
- **결과 전달**에서 텍스트는 메모리에서 치환하고 미디어는 서버 전용 임시 파일에서 읽는다. GPU 텐서를 직접 공유하지 않는다. 중간 결과는 해당 작업 안에서만 유효하며 실패·취소 시 후속 단계도 중단한다.

`GET /dr/v1/pipelines/{id}`에서 계획 중에는 `step=0`, 실행 중에는 1부터 시작하는 단계 번호와 `stage`를 확인한다. 성공 시 `result`에는 마지막 단계의 응답이 들어간다. 최종 생성 파일은 같은 경로의 `/content`에서 받고 `DELETE`로 실행을 취소하거나 완료 결과를 지운다. [API 예시와 테스트 방법](pipelines.md)에 실제 요청 본문과 입력 제한을 정리했다.

## 2. 텍스트 모델은 입력을 한 번 읽고 토큰을 하나씩 만든다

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

[`analysis.cpp`](../src/service/analysis.cpp)는 음성 인식기와 시각 인코더를 언어 세션과 같은 목록에 보관한다. [`synthesis.cpp`](../src/service/synthesis.cpp)에서 TTS·이미지·영상 생성에 쓰는 GPU 가중치와 임시 버퍼는 단계별로 할당하고 해제한다. 공간이 충분하면 생성 중에도 기존 언어 세션이 유지된다. 생성 파일의 검증 정보를 재사용하는 경우에도 생성 모델 전체가 VRAM에 계속 남는다는 뜻은 아니다.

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
| 모델을 다시 읽었나? | 채팅의 `dr_metrics.text_load_ms`, `/v1/models`의 모델별 `resident`, `memory.resident_gpu_bytes`와 `memory.evictions`의 변화 |
| 파이프라인 어디에서 시간이 걸리나? | 상태 조회에서 `step`과 `stage`가 바뀌는 시각을 기록한다. 마지막 단계의 `queue_ms`에는 최초 접수 후 앞 단계가 실행된 시간도 들어간다. 전체 소요 시간은 호출 측에서 별도로 잰다. |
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
