# DumbRunner 개발 설계서

> **구현 현황** · 아래 본문은 초기 설계다. 현재 빌드 명령은 [README](../README.md)에 있다. 실제 목표 모델은 Qwen3.5-9B Q4_K_M과 Ministral 3 14B Instruct 2512 Q5_K_M으로 변경했다. Qwen2.5-0.5B Q8_0은 독립 계산과 대조할 참조 모델로 유지한다. 실측 조건과 결과는 [실행 검증 기록](validation.md)에 정리한다.

Windows x64에서 C++로 GGUF 모델을 읽고, CPU와 GTX 1070을 함께 써서 다음 토큰을 생성하는 프로그램을 만든다. 같은 프로그램에서 수작업 커널과 직접 만든 컴파일러의 출력 코드를 교체하고, **같은 계산을 얼마나 정확하고 빠르게 수행하는지** 측정한다.

> **첫 목표**는 작은 모델에 고정된 토큰 ID를 넣고 CPU에서 다음 토큰의 점수를 재현하는 것이다. **용량 목표**는 약 15.7 GB인 Qwen2.5-14B Q8_0을 RAM과 VRAM에 나눠 올려 생성하는 것이다. **연구 목표**는 직접 생성한 AVX2 커널 하나가 실제 문장 생성 시간에 미치는 영향을 설명하는 것이다.

이 문서는 구현 전 계획이다. 모델과 수치는 설계 예시이며, 아래 명령과 인터페이스는 앞으로 만들 기능이다. 러너는 llama.cpp, ggml, Ollama를 링크하거나 호출하지 않는다. 공개 포맷과 참조 구현은 호환성 확인에 사용하고, 외부 구현으로 정답을 만들 때도 테스트 준비 단계로 한정한다.

[추론 원리](#inference) · [개발 환경과 모델](#target) · [프로그램 구조](#structure) · [GGUF 로딩](#loader) · [메모리 예산](#budget) · [동시 실행](#parallel) · [커널](#kernels) · [컴파일러](#compiler) · [검증](#validation) · [개발 순서](#plan)

<a id="inference"></a>
## 1. 러너가 한 토큰을 만드는 과정

학습을 마친 모델에는 이미 결정된 숫자 배열인 **가중치**가 들어 있다. 러너는 사용자가 입력한 문장을 숫자 ID의 열로 바꾸고, 가중치로 계산한 다음 토큰의 점수들을 얻는다. 토큰은 단어 전체일 수도, 한글 한 글자의 일부 바이트일 수도 있다.

모델 이름의 **14B**는 파라미터가 약 140억 개라는 뜻이다. 파라미터 하나를 4바이트 실수(FP32)로 저장하면 단순 계산으로 약 56 GB가 필요하다. **양자화**는 여러 숫자가 하나의 배율을 공유하게 하고 각 숫자를 적은 비트로 저장해 용량을 줄인다. 이때 원래 값을 근사하므로 정확도도 검사해야 한다.

```text
문자열 → 토크나이저 → 토큰 ID → 임베딩 → Transformer 층 0 … L-1
                                             ↓
문자열 ← 바이트 복원 ← 선택한 ID ← 점수(logits) ← 최종 정규화와 출력 행렬
                            └── 다음 스텝의 입력으로 사용
```

예를 들어 입력이 세 토큰 `[a, b, c]`로 나뉘고 모델이 `d`, `e` 순서로 생성한다고 하자.

| 시점 | 이번에 계산할 입력과 위치 | 각 층의 KV 캐시에 남는 위치 | 마지막 위치의 점수로 선택 |
|---|---|---|---|
| 프롬프트 처리(prefill) | `a@0, b@1, c@2` | 0, 1, 2 | `d` |
| 생성(decode) 1회 | `d@3` | 0, 1, 2, 3 | `e` |
| 생성 2회 | `e@4` | 0, 1, 2, 3, 4 | 다음 ID |

첫 출력은 prefill의 마지막 점수에서 바로 얻는다. 이후에는 새 토큰 하나만 넣는다. 과거 토큰이 각 층에서 만든 **키와 값(K, V)** 을 캐싱해 두면 앞부분을 다시 계산할 필요가 없다. 다만 새 질문에 해당하는 Q가 과거 K, V를 읽으므로 문맥이 길어질수록 읽는 양도 커진다.

### 한 층 안에서 하는 계산

아래는 Qwen2 계열의 한 위치에 대한 의사 코드다. `h`는 토큰의 현재 상태를 표현하는 길이 `D`의 벡터다. `W × x`는 행렬의 각 행과 벡터의 내적이다. 이 연산을 여러 입력에 묶어서 하면 행렬 곱(GEMM), 한 입력에 하면 행렬·벡터 곱(GEMV)이 된다.

```text
h = token_embd[token_id]
for layer in layers:
    u = RMSNorm(h, layer.attn_norm, eps)
    q = RoPE(Wq × u + bq, position)
    k = RoPE(Wk × u + bk, position)
    v = Wv × u + bv
    KV[layer, position] = (k, v)
    a = Attention(q, KV[layer, 0..position])
    h = h + Wo × a
    u = RMSNorm(h, layer.ffn_norm, eps)
    h = h + Wdown × (SiLU(Wgate × u) ⊙ (Wup × u))
logits = Woutput × RMSNorm(h, output_norm, eps)
next_id = argmax(logits)
```

- **RMSNorm**은 `x / sqrt(mean(x²) + eps)`에 학습된 채널별 가중치를 곱한다. `⊙`는 같은 위치끼리 곱한다는 뜻이다. 입력을 더하는 두 곳은 잔차 연결이다.
- **RoPE**는 Q와 K의 성분 쌍을 위치에 따라 회전한다. Qwen2의 일반적인 GGUF에서는 헤드의 앞 절반과 뒤 절반을 짝짓는다. 회전한 K를 저장하고 과거 K는 재회전하지 않는다.
- **Attention**은 헤드별로 `softmax(QKᵀ / sqrt(head_dim)) × V`를 계산한 후 결과를 이어 붙인다. 미래 위치는 제외하고 softmax 지수 계산 전 최댓값을 뺀다. GQA에서는 Q 헤드 여러 개가 같은 K, V 헤드를 공유한다. 14B에서는 연속된 Q 헤드 5개가 한 그룹이다.
- **출력과 종료**는 처음에 최고 점수 ID를 고르는 greedy 방식으로 고정한다. 동점이면 작은 ID를 고른다. 종료 토큰, 생성 한도 또는 문맥 한도에서 멈춘다. 세션을 바꾸면 KV 유효 길이와 위치를 초기화한다.

처음에는 토큰을 순서대로 처리하는 함수 하나로 prefill과 decode를 모두 구현한다. 결과를 확인한 뒤 prefill을 묶어 계산한다. [Qwen2 수식과 구조](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2/modeling_qwen2.py)와 [GGUF Qwen2 그래프](https://github.com/ggml-org/llama.cpp/blob/master/src/models/qwen2.cpp), [RoPE 유형](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model.cpp)을 대조할 수 있다.

<a id="target"></a>
## 2. 이 PC의 개발 환경과 모델 선택

### 확인한 환경

| 항목 | 2026-12-12 확인값 | 설계에 반영할 점 |
|---|---|---|
| OS와 RAM | Windows 10 Pro x64 빌드 19045, 약 27.92 GiB | 64비트 전용, OS와 다른 앱의 메모리 사용량을 별도 고려 |
| CPU | Xeon E3-1225 v3, 4코어 4스레드, AVX2·FMA 사용 가능, AVX-512F 미지원 | 일반 C++ 경로와 AVX2 경로 유지. 1·2·3·4스레드 실측 |
| GPU | GeForce GTX 1070, 8,192 MiB, compute capability 6.1, 드라이버 582.78 | `sm_61` 네이티브 코드와 정수 내적 사용. 조회 시 여유 VRAM은 7,062 MiB |
| 도구 | VS 2022 Community, MSVC 14.38 및 14.44, CMake 4.3.2 | CPU부터 빌드 가능하도록 구성. PATH에서 `nvcc` 미검출 |
| NPU | 사용할 장치와 SDK 미지정 | 가상 장치에서 연산과 메모리 배치를 검증하고 실기기 성능 평가는 보류 |

[CPU 사양](https://www.intel.com/content/www/us/en/products/sku/75461/intel-xeon-processor-e31225-v3-8m-cache-3-20-ghz/specifications.html)과 별개로 실행 시에도 CPUID와 OS의 AVX 상태 저장 지원(XGETBV)을 확인한다. FMA와 F16C는 각각 검사하고, 지원되지 않는 기능에는 대체 경로를 둔다. `/arch:AVX2`는 해당 커널 번역 단위에만 적용한다.

### CUDA 빌드에서 먼저 확인할 것

[NVIDIA의 지원 안내](https://developer.nvidia.com/blog/?p=102958)에 따르면 CUDA 13.0부터 7.5 미만 GPU용 오프라인 코드 생성을 지원하지 않는다. GTX 1070용은 [CUDA Toolkit 12.9 Update 1](https://developer.nvidia.com/cuda-12-9-1-download-archive)과 [Windows 지원표](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-installation-guide-microsoft-windows/index.html)에 맞는 MSVC 19.3x 계열(설치된 도구 집합 14.38)을 우선 사용한다. `nvidia-smi`의 CUDA 표시는 설치된 컴파일러 버전을 보증하지 않는다.

```powershell
# CMake 프로젝트를 작성한 다음 CPU 빌드부터 확인
cmake -S . -B build/cpu -G "Visual Studio 17 2022" -A x64 -DDR_CUDA=OFF
cmake --build build/cpu --config Release
ctest --test-dir build/cpu -C Release --output-on-failure

# Toolkit과 Visual Studio 통합 설치 후 별도 빌드
nvcc --version
nvcc --list-gpu-code | Select-String sm_61
cmake -S . -B build/cuda -G "Visual Studio 17 2022" -A x64 -T "v143,version=14.38,cuda=12.9" -DDR_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=61-real
cmake --build build/cuda --config Release
ctest --test-dir build/cuda -C Release --output-on-failure
```

C++20을 기준으로 `project(... LANGUAGES CXX)`에서 시작하고 옵션이 켜질 때만 `enable_language(CUDA)`를 호출한다. [도구 집합 선택](https://cmake.org/cmake/help/latest/variable/CMAKE_GENERATOR_TOOLSET.html)과 [GPU 아키텍처](https://cmake.org/cmake/help/latest/prop_tgt/CUDA_ARCHITECTURES.html)는 빌드 기록에 남긴다. 첫 CUDA 테스트는 장치 조회, 작은 벡터 덧셈, CPU 결과 대조까지다. `--use_fast_math`는 오차와 속도를 따로 측정할 때만 켠다.

### 작은 모델에서 큰 모델로

CPU의 **SIMD**는 명령 하나로 여러 숫자를 처리한다. 이 PC에서는 256비트 AVX2 레지스터 하나에 FP32 값 8개가 들어간다. **CUDA**는 NVIDIA GPU의 많은 스레드에 연산을 나눠 주는 프로그래밍 환경이다. 두 장치는 같은 행렬 곱도 서로 다른 코드로 실행한다. **NPU**는 신경망 연산용 장치이며 지원하는 명령과 메모리 구조는 제품에 따라 다르다.

첫 구현은 동일한 `qwen2` 구조를 쓰는 두 모델로 제한한다. Q8_0은 가중치 32개에 스케일 하나를 쓰므로 비트 분해가 필요한 Q4보다 참조 계산을 만들기 쉽다. Q4_0은 이후 컴파일러의 비트 연산 최적화 실험에 쓴다.

| 용도 | 공식 배포 파일 | 구성 | 확인할 차이 |
|---|---|---|---|
| 작은 모델 | [Qwen2.5-0.5B-Instruct Q8_0](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/tree/main) 단일 파일 약 676 MB | [24층, D=896, Q/KV=14/2](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/config.json) | 원본 설정은 임베딩과 출력 가중치를 공유 |
| 8 GiB 초과 | [Qwen2.5-14B-Instruct Q8_0](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct-GGUF/tree/main) 4개 조각 합 약 15.71 GB(14.63 GiB) | [48층, D=5120, Q/KV=40/8](https://huggingface.co/Qwen/Qwen2.5-14B-Instruct/blob/main/config.json) | 독립 출력 행렬, 분할 GGUF 처리 필요 |

저장소에는 여러 양자화 버전이 함께 있다. 작은 모델은 `qwen2.5-0.5b-instruct-q8_0.gguf`, 큰 모델은 `qwen2.5-14b-instruct-q8_0-00001-of-00004.gguf`부터 `00004`까지 같은 리비전으로 준비한다. 파일마다 SHA-256을 기록한다. 내려받기 전에는 모델 이용 조건과 디스크 여유를 확인한다. 실제 텐서 타입, 어휘 크기와 공유 여부는 `inspect` 결과로 최종 결정한다.

<a id="structure"></a>
## 3. 프로그램을 어떻게 나눌까

CLI 한 개와 C++ 라이브러리로 시작한다. 모델의 의미, 장치 배치, 곱셈을 수행할 기계어를 만드는 일을 분리하면 커널 실험 중에 토크나이저나 생성 루프를 고칠 필요가 없다.

| 제안 경로 | 책임 | 주요 결과물 |
|---|---|---|
| `src/gguf/` | Win32 읽기 전용 매핑, 메타데이터와 텐서 검증 | `MappedFile`, `TensorView`, `ModelIndex` |
| `src/model/` | Qwen2 구조, 토크나이저, 한 층의 연산 순서 | `ModelConfig`, `Graph` |
| `src/runtime/` | 메모리 예산, 장치 배치, 전송, KV 수명, 생성을 제어 | `ExecutionPlan`, `Session` |
| `src/backends/{scalar,avx2,cuda}/` | 동일한 연산 계약에 대한 각 장치 구현 | 커널 목록과 지원 조건 |
| `src/compiler/` | 중간 표현, 변환, C++ 코드 생성, 가상 NPU 명령 생성 | 생성 커널과 변환 기록 |
| `apps/cli/`, `tests/`, `bench/` | 모델 조사, 생성, 정답 비교, 속도 측정 | 실행 파일, 테스트 데이터, JSON 결과 |

`Model`은 읽기 전용 가중치와 매핑을 소유한다. `Session`은 요청별 위치, KV 캐시, 임시 버퍼를 소유한다. `ExecutionPlan`에는 각 연산의 실행 장치와 커널, 버퍼 범위, 복사와 대기 순서를 명시한다. 추론 중에는 매 토큰마다 메모리를 다시 할당하거나 커널을 컴파일하지 않는다.

<a id="loader"></a>
## 4. GGUF에서 계산 가능한 모델 만들기

1. **파일 열기.** `CreateFileW → CreateFileMappingW(PAGE_READONLY) → MapViewOfFile(FILE_MAP_READ)` 순으로 매핑한다. 핸들과 뷰는 RAII로 관리한다. 매핑된 범위는 CPU가 직접 읽을 수 있다. GPU에 상주시킬 가중치에는 별도 할당과 전송이 필요하다.
2. **헤더와 메타데이터.** 첫 범위는 리틀엔디언 GGUF v3이다. 매직 `GGUF`, 버전, 64비트 텐서 수와 KV 쌍 수, 타입이 붙은 키와 값을 읽는다. 문자열은 길이를 따르며 널 종결을 가정하지 않는다. 정수 오버플로, 잘린 배열, 중복 키, 비정상 차원과 범위를 거부한다.
3. **모델 설정.** `general.architecture=qwen2`를 확인한다. `qwen2.block_count`, `embedding_length`, `feed_forward_length`, `attention.head_count`, `attention.head_count_kv`, `attention.layer_norm_rms_epsilon`, `rope.freq_base`, `context_length`를 읽는다. 뒤의 키들도 `qwen2.` 접두사를 붙인다. 지원하지 않는 RoPE 변형과 모델은 명확한 오류로 중단한다.
4. **텐서 인덱스.** 이름, 차원, 타입, 상대 오프셋을 기록한다. `data_start = align_up(tensor_info_end, general.alignment 또는 32)`이고 실제 위치는 `data_start + offset`이다. 정렬값, 블록 배수, 오프셋 정렬, 파일 경계와 영역 중복을 검사한다. 디스크 구조체를 포인터로 강제 변환하지 않는다.
5. **크기 계산.** GGUF의 빠르게 변하는 첫 차원 `ne[0]`을 한 행의 입력 길이로 쓴다. `bytes = (ne[0] / block_elements) × block_bytes × product(ne[1..])`로 계산한다. 블록이 행을 넘어가면 거부한다. F32는 1개당 4 B, F16은 2 B, Q8_0은 32개당 34 B, Q4_0은 32개당 18 B다. 파일명과 관계없이 텐서별 타입으로 계산한다.
6. **분할 파일.** 각 파일을 별도로 매핑하고 각자의 `data_start`를 사용한다. 첫 파일의 공통 메타데이터와 `split.count`, `split.no`(0부터), `split.tensors.count`를 대조한다. 조각 누락·중복, 중복 텐서, 총 개수 불일치를 거부한다. 하나의 인덱스에 파일 번호와 범위를 담는다.
7. **그래프 연결.** `token_embd.weight`, `blk.i.attn_{q,k,v}.weight/bias`, `attn_output`, 두 norm, `ffn_{gate,up,down}`, `output_norm.weight`, `output.weight`의 존재와 형상을 검증한다. 출력 가중치를 공유하는 모델에서만 생략된 출력을 임베딩으로 연결한다. 장치가 다르면 복제 비용을 예산에 넣는다.

`inspect`는 **모델을 실행하지 않고** 아키텍처, 층별 바이트, 텐서 타입별 개수, 예상 KV 용량, 미지원 기능을 출력한다. 처음 보는 타입도 이름과 위치를 보고하되, 크기를 모르는 타입으로 실행 계획을 확정하지 않는다. 4 GiB를 넘는 경로는 작은 모의 헤더와 큰 논리 오프셋으로도 테스트한다.

근거는 [GGUF 사양](https://github.com/ggml-org/ggml/blob/master/docs/gguf.md), [분할 키와 텐서명](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-arch.cpp), [분할 로딩 참조](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-model-loader.cpp), [Windows 파일 매핑](https://learn.microsoft.com/en-us/windows/win32/memory/creating-a-file-view)이다.

### 토크나이저는 별도로 검증한다

먼저 `--ids`로 직접 숫자를 입력한다. 그다음 `tokenizer.ggml.model`, `pre`, `tokens`, `merges`, 특수 토큰 ID를 읽고 Qwen2의 UTF-8 전처리와 바이트 단위 BPE를 구현한다. BPE는 병합 순위가 높은 바이트 조합부터 어휘의 토큰으로 합치는 방식이다. 출력은 완전한 UTF-8 문자가 모였을 때 표시한다.

일반 텍스트와 채팅 입력을 분리한다. 초기 채팅은 도구 호출 없는 Qwen2.5 템플릿 한 가지로 제한한다. 한글, 이모지, 연속 공백, 줄바꿈과 대화 종료 표식을 포함한 입력에서 [공식 토크나이저 설정](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/tokenizer_config.json)과 동일한 ID 열을 얻는지 확인한다. [GGUF 토크나이저 구현](https://github.com/ggml-org/llama.cpp/blob/master/src/llama-vocab.cpp)도 대조한다.

<a id="budget"></a>
## 5. 8 GiB가 넘는 모델을 올리는 계산

**한 번 배치한 가중치를 같은 장치에 계속 둔다.** CPU는 RAM에 있는 앞쪽 층을, GPU는 VRAM에 있는 뒤쪽 층을 맡는다. 층별 K, V도 그 층을 실행하는 장치에 둔다. 경계에서는 현재 토큰의 상태 벡터만 복사한다. 이렇게 하면 토큰마다 수 GB의 가중치를 PCIe로 전송할 일이 없다.

### 예시 계산 · Qwen2.5-14B Q8_0, 한 요청, 문맥 4,096

`D=5120`, `head_dim=5120/40=128`, KV 폭 `K=8×128=1024`, FFN 폭 `F=13824`다. 아래 추정은 큰 행렬을 Q8_0, norm과 bias를 F32, KV를 FP16으로 둔다. 참조 경로에서 KV를 FP32로 바꾸면 KV 예산은 두 배다. `MiB=2²⁰ B`, `GiB=2³⁰ B`로 계산한다.

```text
층당 행렬 원소 = 2D² + 2DK + 3DF = 275,251,200
층당 가중치   ≈ 275,251,200 × 34/32 B + norm과 bias ≈ 279 MiB
출력 행렬     ≈ 152,064 × 5,120 × 34/32 B ≈ 789 MiB

전체 KV 바이트 = 요청 수 × 층 수 × 문맥 길이 × KV 헤드 수 × 헤드 차원 × (K 원소 바이트 + V 원소 바이트)
               = 1 × 48 × 4,096 × 8 × 128 × (2 + 2)
               = 768 MiB  (층당 16 MiB, 토큰당 전체 192 KiB)
```

| 항목 | CPU · 층 0~32 | GPU · 층 33~47 |
|---|---:|---:|
| 층 가중치와 입출력 | 33층 + 임베딩 ≈ 9,995 MiB | 15층 + 최종 norm과 출력 ≈ 4,974 MiB |
| KV 캐시 | 528 MiB | 240 MiB |
| 임시 공간과 여유분 | 아래 별도 산정 | 임시 512 + 여유 1,024 MiB |
| 계획에 넣을 합 | 약 10,523 MiB + 기타 | **약 6,750 MiB** |

이 배치에서 CPU의 계산 대상은 약 10.28 GiB다. 여기에 토크나이저, 스레드별 작업 공간, 페이지 고정 전송 버퍼, 추가 재배열본, OS와 다른 앱을 고려한다. 전체 파일의 가상 주소 매핑 크기와 물리 메모리 점유량은 다르다. GPU로 올린 부분의 파일 캐시도 일시적으로 남을 수 있다. 초기화 피크, 작업 집합, 페이지 폴트와 디스크 읽기를 함께 기록한다.

### 자동 배치 절차

1. CUDA 초기화와 작은 준비 실행 후 `cudaMemGetInfo`로 여유량을 다시 읽는다. 예를 들어 이때 6,800 MiB가 남으면 위 가정에서 GPU 15층이 들어간다. 사전에 조회한 7,062 MiB는 고정 예산으로 쓰지 않는다.
2. 출력부, 고정 버퍼, 작업 공간 최고치, 재배열 시 복사본, 여유분을 먼저 뺀다. 끝 층부터 실제 가중치와 해당 층의 KV를 더한다. 호스트 예산도 함께 검사한다. 작업 공간은 청크 크기와 커널별로 재계산한다.
3. 할당에 실패하면 이번 계획의 자원을 정리하고 GPU 층 수를 줄여 다시 계획한다. 필요시 출력부를 CPU로 돌리고 추가 전송을 명시한다. 요청한 문맥을 담을 수 없으면 필요한 용량과 가능한 대안을 출력한다.
4. `--gpu-layers 0`, 강제 지정, `auto`를 모두 제공한다. 가장 많이 올릴 수 있는 배치와 인접한 배치들의 실제 처리량을 비교한다. 메모리 절약을 위해 이전 KV를 조용히 덮어쓰지 않는다.

<a id="parallel"></a>
## 6. CPU와 GPU가 실제로 동시에 일하게 하는 법

### A. 먼저 연속된 층을 분할한다

```text
CPU 임베딩 → AVX2 0~32층 → [FP32 20 KiB 복사] → CUDA 33~47층 → 출력과 argmax
    ↑                                                          │
    └───────────────────── 다음 토큰 ID 4 B ─────────────────────┘
```

14B에서 `5120 × 4 B = 20 KiB`다. GPU에서 greedy 선택까지 끝내면 ID 하나만 돌려받는다. 검증을 위해 전체 점수를 받으면 약 594 KiB가 필요하다. 한 요청의 decode에서는 뒷층이 앞층의 결과를 기다리고 다음 토큰은 출력에 의존한다. 따라서 이 방식은 용량 문제를 해결하지만 지연 시간은 대략 `CPU 시간 + 전송 + GPU 시간 + 선택·동기화`다.

**속도를 가늠하는 방법.** 위 배치에서 CPU는 토큰마다 33개 층의 가중치 약 9 GiB를 읽는다. 임베딩은 선택한 한 행만 읽는다. 가령 실제 커널의 가중치 읽기 처리량이 20 GiB/s라면 CPU 층만 약 0.45초가 걸린다. 여기에 GPU 등 나머지 시간이 더해진다. 20 GiB/s는 산술 예시다. 실제로는 `bench kernel`에서 캐시보다 큰 행렬로 먼저 측정한다. SIMD로 내적 명령 수를 줄여도 메모리에서 값을 기다리는 시간이 길다면 효과가 작을 수 있다.

### B. 긴 프롬프트는 여러 조각으로 겹쳐 처리한다

프롬프트는 이미 모든 ID가 주어져 있다. 128토큰씩 나누면 CPU가 다음 조각의 앞층을 계산하는 동안 GPU는 이전 조각의 뒷층을 계산할 수 있다.

```text
진행 순서 →     1           2           3           4
CPU 앞층        조각 0      조각 1      조각 2      대기
GPU 뒷층        대기        조각 0      조각 1      조각 2
```

- 조각마다 절대 위치를 유지한다. 각 장치에서 조각 순서대로 KV를 갱신하고 같은 조각 안에서도 미래 토큰을 가린다. 마지막 조각의 마지막 위치에서 첫 ID를 뽑는다.
- 14B 경계 버퍼 하나는 `128 × 5120 × 4 = 2.5 MiB`다. 호스트에 페이지 고정 버퍼 두 개, GPU에도 대응 버퍼를 준비한다. 비동기 전송과 CUDA 이벤트로 복사 완료 후 호스트 버퍼를, 소비 완료 후 장치 버퍼를 재사용한다.
- 32·64·128토큰을 비교한다. [CUDA 비동기 전송 지침](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-c-best-practices-guide/index.html#asynchronous-and-overlapping-transfers-with-computation)을 따르고 CPU 작업과 GPU 작업의 실제 시간 구간을 기록한다. 두 장치가 모두 바쁘더라도 전체 시간이 줄어야 채택한다.

### C. 단일 요청의 decode에서도 동시 연산을 실험한다

첫 실험은 한 층의 FFN으로 제한한다. 중간 차원 `F`를 32의 배수 경계에서 A와 B로 자른다. 같은 인덱스의 gate·up 행과 down 열을 같은 장치에 둔다. 두 장치에 동일한 정규화 입력 `u`를 제공한다.

```text
CPU: yA = Wdown[:, A] × (SiLU(Wgate[A, :] × u) ⊙ (Wup[A, :] × u))
GPU: yB = Wdown[:, B] × (SiLU(Wgate[B, :] × u) ⊙ (Wup[B, :] × u))
합산: h = h + (yA + yB)
```

잔차는 한 번만 더한다. 부분 결과를 합치기 전까지 양쪽은 독립이다. CPU 비율 0%, 12.5%, 25%, 50%, 100%를 같은 층에서 비교한다. 예상 시간은 `max(Tcpu, Tgpu) + 겹치지 않은 복사·동기화·합산 비용`이다. 작은 전송도 매 층 반복하면 느려질 수 있다. 전체 모델에서는 메모리 예산이 같은 연속 분할과 비교한다.

<a id="kernels"></a>
## 7. 같은 내적을 세 가지 방법으로 구현한다

커널은 한 가지 계산을 수행하는 작은 함수다. 첫 공통 계약은 `W[M,K] × x[K] → y[M]`이다. 각 행의 가중치를 블록 단위로 읽고, 블록마다 스케일을 적용해 FP32로 더한다. 전체 가중치를 FP32로 풀어 저장하지 않는다.

### 7.1 순수 C++ 기준값

[블록 정의](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)와 [역양자화 참조](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-quants.c)를 기준으로 다음 두 경로를 따로 둔다.

- **가중치만 양자화한 경로**는 Q8_0의 FP16 스케일 `dw`와 부호 있는 8비트 값 32개를 읽는다. `sum((float(dw) × wq[i]) × x[i])`로 원래 FP32 입력을 사용한다.
- **입력도 양자화한 경로**는 입력 32개당 `dx = max(abs(x)) / 127`로 두고 최근접 짝수 반올림과 `[-127,127]` 제한으로 `xq`를 만든다. 모두 0이면 스케일과 정수도 0으로 둔다. 처음에는 `dx`를 FP32로 보관하는 내부 형식 `ActI8x32`를 쓴다. 블록 기여도는 `dw × dx × sum(int32(wq[i]) × int32(xq[i]))`다. 입력 양자화는 행마다 반복하지 않고 공유한다.

입력을 양자화하면 오차가 생긴다. 이 오차는 동일한 정수 입력을 처리한 두 커널의 차이와 별도로 측정한다. 파일의 Q8_0과 내부 활성화 형식도 별도 타입으로 관리한다.

### 7.2 AVX2와 CUDA

| 단계 | CPU AVX2 | GTX 1070 CUDA |
|---|---|---|
| Q8_0 × FP32 | 부호 확장 후 FP32 변환, 곱·합산 | 한 워프가 한 행을 나눠 읽고 FP32 부분합을 합침 |
| Q8_0 × ActI8x32 | 두 부호 있는 바이트 배열을 각각 int16으로 부호 확장, `_mm256_madd_epi16`으로 int32 쌍별 합산 | 부호 있는 8비트 4개씩 묶어 signed `__dp4a` 사용 |
| 병렬화 | 고정 작업자 풀, 연속된 출력 행 단위 분배, 스레드별 임시 버퍼 | 인접 스레드가 연속 주소를 읽도록 배치, 워프 셔플로 합산 |
| 다음 실험 | 입력 재사용, 여러 행 동시 계산, 타일 크기 | 스케일과 데이터 재배열, prefill GEMM, GPU 구간의 CUDA Graph |

첫 CPU 경로는 부호 확장과 일반 곱셈으로 검증한다. [AVX2 명령](https://clang.llvm.org/doxygen/avx2intrin_8h.html)의 `maddubs`는 첫 피연산자가 unsigned라 signed Q8 두 개에 그대로 적용할 수 없다. [Pascal DP4A](https://developer.nvidia.com/blog/?p=7311)의 [signed 오버로드](https://docs.nvidia.com/cuda/archive/12.9.1/cuda-math-api/cuda_math_api/group__CUDA__MATH__INTRINSIC__INT.html)는 한 명령이 네 쌍을 처리한다. 실제 처리 시간은 메모리 접근과 명령 의존성에 따라 달라진다.

GPU는 먼저 단일 GEMV를 검증한 뒤 RMSNorm, RoPE, KV 쓰기와 attention, SiLU·잔차, 출력 선택까지 **한 층 전체가 GPU 안에서** 끝나도록 확장한다. 그래프 캡처는 반복 실행의 커널 호출 비용이 측정된 뒤, 주소를 고정하고 위치와 유효 길이를 매번 갱신할 수 있는 GPU 구간에 적용한다.

### 7.3 Q4_0을 추가할 때 놓치기 쉬운 세 가지

Q4_0 한 블록은 FP16 스케일 `dw` 2 B와 `qs` 16 B다. `dw`는 음수도 가능하다. 바이트 `qs[j]`의 하위 4비트가 원소 `j`, 상위 4비트가 `j+16`이다.

1. **읽기 크기.** `_mm_loadu_si128`으로 16 B를 읽고 하위와 상위 니블을 분리해 256비트 벡터로 합친다. `_mm256_loadu_si256`은 32 B를 읽으므로 한 블록의 데이터 범위를 넘는다. 텐서 시작이 정렬돼도 18 B 간격의 블록과 그 안의 데이터는 별도다.
2. **CPU 부호 보정.** 니블 `u`의 범위는 0~15이고 실제 정수는 `u-8`이다. `maddubs(u,xq)`와 `madd_epi16(...,ones)`로 합산한 뒤 `8 × sum(xq)`를 뺀다. 이때 쌍별 절댓값은 최대 `2×15×128=3840`이라 int16 포화가 발생하지 않는다.
3. **GPU 부호 보정.** 각 바이트에서 8을 뺀 signed 값 네 개와 대응하는 입력 네 개를 묶어 signed `__dp4a`를 32개당 8번 적용한다. 이미 뺀 보정값을 다시 빼지 않는다. 정렬이 보장되지 않는 주소는 바이트 단위로 읽거나 별도 배치로 바꾼다.

**손으로 검산할 수 있는 단위 테스트**로 `dw=0.5`, `qs[0]=0xF0`, 나머지 `0x88`, `dx=0.25`, `xq[0]=2`, `xq[16]=-3`, 나머지 0을 쓴다. 정수합은 `(-8)×2 + 7×(-3) = -37`, 최종 기여도는 **-4.625**다. 스칼라, AVX2, CUDA, 생성 커널이 모두 이 값을 내야 한다.

<a id="compiler"></a>
## 8. 직접 만드는 최적화 컴파일러

첫 컴파일러의 입력은 **한 개의 양자화 행렬·벡터 곱**으로 잡는다. 출력은 AVX2 인트린식이 들어간 C++ 파일이다. 반복문을 나누고 벡터 연산을 선택하는 일은 직접 구현하며, 생성한 C++를 기계어로 바꾸는 마지막 단계는 MSVC에 맡긴다. 이 과정을 빌드 전에 수행하는 방식을 AOT 컴파일이라고 한다.

```text
Qwen2의 Linear 연산
  → 연산 IR        어떤 값을 계산할까?  shape, 타입, 양자화, 누산 규칙
  → 루프 IR        어떤 순서로 계산할까?  행, 블록, 32개 원소, 합산
  → 대상별 변환    AVX2 벡터화 / 가상 NPU 타일과 데이터 이동
  → 결과물         generated.cpp / 가상 명령 목록
  → 러너의 커널 목록에 등록 → 정답 비교 → 실제 모델 벤치마크
```

IR은 컴파일러가 코드를 분석하고 바꾸기 위해 사용하는 중간 표현이다. 첫 버전은 C++ 구조체로 충분하다. 모델 파일을 읽는 코드와 커널의 구현 세부 사항이 IR에 섞이지 않게 한다.

### 8.1 첫 AVX2 컴파일 실험

```text
연산    y[M] = QLinear(W: Q8_0[M,K], x: ActI8x32[K], accum: i32, out: f32)
조건    K % 32 == 0, W와 x의 블록 크기 일치, 출력은 입력과 겹치지 않음
루프    행 m → 블록 b → 원소 i=0..31 → 정수합 → 블록 스케일 적용 → 행 합산
변환 1  i 루프를 16개씩 두 묶음으로 분리하고 signed 확장과 madd를 선택
변환 2  m 루프를 1·2·4행씩 묶고 같은 x를 여러 행에서 재사용
변환 3  독립된 출력 행을 작업자에게 할당하고 남는 행은 별도로 처리
```

1. 루프 IR을 그대로 실행하는 해석기부터 만들고 스칼라 커널과 대조한다. 정수 폭, 부호, 스케일을 곱하는 위치, 반올림과 합산 순서를 IR에 남긴다.
2. 변환을 하나씩 켜고 끌 수 있게 한다. 중간 IR, 생성 소스, 컴파일 옵션과 디스어셈블리를 보관해 의도한 벡터 명령이 생겼는지 확인한다.
3. `KernelKey`에는 연산, 형상, 타입과 배치, ISA, 수치 정책, 변환 버전을 넣는다. `supports → prepare → run` 순으로 지원 검사, 사전 재배열, 반복 실행을 분리한다. 기존 커널과 생성 커널에 같은 입력과 출력 버퍼 계약을 적용한다.
4. 지원하지 않는 형상은 일반 실행에서 기존 커널로 돌리고 이유를 남긴다. 성능 시험의 `--strict-backend`는 비교 대상으로 지정한 연산이 대체 실행되면 실패시킨다. 생성 커널이 처리한 호출 수와 전체 시간 비중도 출력한다.
5. 작은 모델에서 `attn_q` 하나만 바꾼 뒤 모든 Linear로 확대한다. 예를 들어 전체 시간의 40%를 쓰는 구간을 두 배 빠르게 만들면 다른 비용이 같을 때 전체 향상은 `1 / (0.6 + 0.4/2) = 1.25배`다. 전송과 재배열 비용까지 포함해 이 예상과 비교한다.

### 8.2 NPU를 위한 두 번째 출력 경로

실제 NPU 제품을 정하기 전에는 장치 특성을 설정 파일로 받는 **기능 시뮬레이터**를 만든다. 행렬 연산기 크기, 지원 타입, 로컬 SRAM 크기, DMA 정렬, 누산 폭을 바꿔 가며 같은 IR을 시험한다.

- 가상 장치 예시로 INT8 곱셈, INT32 누산, 256 KiB SRAM, 16×16 타일을 가정한다. 우선 입력을 묶을 수 있는 prefill의 `X[T,K] × Wᵀ[K,M]`에 적용한다.
- 컴파일러는 `LoadTile → MatMulI8 → ScaleAccumulate → StoreTile` 명령을 만든다. Q8_0은 K 방향 32개마다 스케일이 다르므로 16개짜리 정수 부분합 두 개를 합친 직후 블록별 스케일을 적용한다. K 전체에 스케일 하나를 적용하면 결과가 달라진다.
- 예를 들어 `T=16, M=64, K타일=32`에서 입력 512 B, 가중치 2,048 B, INT32 부분합과 FP32 출력은 각각 4,096 B다. 스케일, 패딩, 이중 버퍼와 동시에 살아 있는 다른 값을 더해 용량을 검증한다. 넘으면 타일을 줄이거나 해당 계획을 거부한다.
- 해석기와의 수치 일치, SRAM 최고 사용량, 외부 메모리 전송량, 명령 수를 비교한다. 실제 NPU가 정해지면 공개 SDK가 허용하는 그래프·커널 표현으로 변환하고, 지원하지 않는 연산은 CPU에 배치한다. 장치 간 복사까지 포함한 실측 전에는 NPU 속도 향상을 주장하지 않는다.

<a id="validation"></a>
## 9. 정답과 성능을 검증하는 기준

### 정확도

| 시험 | 방법 | 통과 기준 |
|---|---|---|
| 파일 | 잘린 헤더, 넘치는 오프셋, 잘못된 블록 길이, 빠진 조각 | 범위를 벗어나기 전에 해당 파일과 원인을 보고 |
| 내적 | 0, 최댓값·최솟값, 음수 스케일, 마지막 블록, 무작위 입력 | 같은 양자화 입력의 정수 부분합은 정확히 일치. `-4.625` 예제 통과 |
| 한 층 | 작은 고정 가중치와 입력을 독립적인 계산으로 검산 | Q/K/V, RoPE, attention, FFN에서 최초 오차 위치를 출력 |
| 생성 | 예시 ID `[1,42,123]`로 시작해 여러 위치의 점수 비교 | 매번 전체 접두사를 다시 계산한 경우와 KV 재사용 결과를 대조. 미래 ID를 바꿔도 과거 점수는 유지 |
| 모델 호환성 | 테스트 준비 시 같은 GGUF와 ID를 독립 구현에 넣어 기준값 저장 | 토큰 ID, 위치, 상위 점수와 오차를 확인. 한 위치만으로 통과시키지 않음 |
| 혼합 실행 | 작은 모델의 CPU 전용, GPU 전용, 여러 층 경계, 청크 경계 전후 비교 | 같은 연산 정책의 허용 오차 통과, 세션 초기화·문맥 한도·할당 실패 처리 확인 |
| 컴파일러 | IR 해석기, 수작업과 생성 코드를 같은 입력으로 대조 | 변환 단계별 수치 검사 통과, 대상 커널의 실제 실행 확인 |

FP32의 작은 연산부터 `|실험값-기준값| ≤ atol + rtol × |기준값|`을 적용한다. 예비 기준은 `atol=1e-5, rtol=1e-4`로 두고 오차 분포와 합산 길이를 근거로 조정한다. NaN과 무한대는 실패다. 전체 모델은 고정 ID 열을 양쪽에 똑같이 넣어 위치별 최대·평균 절대오차, 상위 5개 ID와 1·2위 점수 차이를 기록한다. 생성한 ID가 한 번 달라진 뒤 서로 다른 문장을 계속 비교하면 원인을 찾기 어렵다.

FP16 KV, 입력 양자화, 빠른 수학 옵션은 한 번에 하나씩 켠다. 각각 고정한 평가 문장의 평균 음의 로그우도와 greedy 일치율 변화를 기록한다. 이런 근사 연산의 품질 변화와 동등한 코드 변환의 오차를 분리한다.

### 성능

- 같은 모델 해시, 입력 ID, 문맥, 배치 1, 스레드 수, 층 배치, 전력 설정에서 비교한다. 예시로 입력 128·512토큰과 고정 후속 ID 64개를 쓴다. 실제 자유 생성도 별도로 시험한다.
- 모델 로드, 컴파일, 가중치 재배열, 첫 토큰까지 걸린 시간(TTFT), prefill 토큰/초, decode 토큰/초, 토큰 간 지연을 분리한다. 첫 생성 토큰은 prefill에 속하므로 N개 출력의 decode 속도는 `(N-1)/(마지막 출력 시각-첫 출력 시각)`이다.
- 시작 비용을 재는 실행과 준비된 실행을 분리한다. 준비 2회 뒤 5회 이상 반복해 처리량 중앙값을 구한다. 토큰별 지연은 전체 표본의 p50과 p95를 기록한다. CPU 구간은 `steady_clock`, GPU 구간은 CUDA 이벤트, 전체는 마지막 GPU 결과를 받은 시점까지 측정한다.
- JSON에 커밋, 도구 버전, 모델·입력 해시, 수치 정책, 실제 커널별 호출 수, 변환 목록, RAM·VRAM 최고치, PCIe 전송량과 위 지표를 저장한다. 겹친 CPU와 GPU 시간을 단순 합산하지 않는다.
- 같은 정확도 기준을 통과한 상태에서 수작업 커널과 생성 커널의 차이가 반복 측정의 변동폭보다 큰지 본다. 커널만 빨라지고 생성 속도가 그대로라면 작업 비중, 메모리 읽기, 대기와 전송부터 조사한다.

<a id="plan"></a>
## 10. 구현 순서와 완료 조건

| 순서 | 구현할 범위 | 다음 단계로 넘어갈 조건 |
|---|---|---|
| 0 | CMake, CTest, CLI, `doctor` | CUDA 없이 빌드하고 CPU 기능과 메모리 출력 |
| 1 | GGUF 단일 파일, `inspect`, Q8_0 스칼라 내적 | 0.5B의 모든 텐서 크기 검증, 한 행 계산과 손상 파일 테스트 통과 |
| 2 | Qwen2 한 층과 전체 순전파, KV, greedy | 고정 ID의 여러 위치 점수와 외부 기준값 대조, KV 재사용 검증 |
| 3 | 토크나이저, 채팅 템플릿, AVX2와 작업자 풀 | 한국어 입력으로 생성하고 CPU 1~4스레드 기준 성능 저장 |
| 4 | CUDA 단일 커널과 GPU 상주 층 | 0.5B를 CPU, GPU, 혼합 배치로 실행하고 수치 대조 |
| 5 | 분할 GGUF, 메모리 계획, 14B 실행 | 실제 텐서 합이 8 GiB를 넘는 모델로 128토큰 입력과 32회 decode 시험. 가중치 반복 전송 여부와 최고 점유량 기록 |
| 6 | 청크 prefill과 FFN 분할 실험 | 겹치는 시간 구간을 확인하고 직렬 실행 대비 지연과 처리량 보고 |
| 7 | IR 해석기, AVX2 코드 생성, Q4_0 확장 | 동일 입력에서 스칼라·수작업·생성 코드의 수치와 전체 성능 보고 |
| 8 | 가상 NPU와 메모리 계획 | 타일별 정답과 SRAM 한도 검증, 실기기에서 확인할 항목 정리 |

컴파일러 실험은 3단계에서 이미 시작할 수 있다. 이때부터 `bench kernel`로 한 행렬을 반복 실행하면 14B 전체를 매번 돌릴 필요가 없다.

### 완성 후 사용할 CLI 예시

```powershell
$small = "models/qwen2.5-0.5b-instruct-q8_0.gguf"
$large = "models/qwen2.5-14b-instruct-q8_0-00001-of-00004.gguf"

.\DumbRunner.exe doctor
.\DumbRunner.exe inspect $small
.\DumbRunner.exe run $small --ids 1,42,123 --backend scalar --dump-logits --max-new 1
.\DumbRunner.exe run $small --prompt "안녕하세요" --chat --backend avx2 --threads 4
.\DumbRunner.exe plan $large --ctx 4096 --kv f16 --gpu-layers auto
.\DumbRunner.exe run $large --backend hybrid --gpu-layers auto --ctx 4096 --kv f16 --prompt "서울은" --max-new 32
.\DumbRunner.exe bench kernel $small --op blk.0.attn_q.weight --compare scalar,avx2,generated --activation i8x32 --strict-backend
```

**첫 작업 단위**는 `doctor`, `inspect`, Q8_0 한 블록의 내적 테스트다. 예를 들어 스케일이 `0.5`이고 정수 가중치가 `[2,-4,0,…]`, FP32 입력이 `[3,1,0,…]`라면 결과는 `0.5 × (2×3 - 4×1) = 1`이다. 이 테스트에서 시작해 실제 `blk.0.attn_q.weight`의 첫 행까지 읽어 계산하면 파일의 바이트가 추론에 쓰이는 과정을 직접 확인할 수 있다.
