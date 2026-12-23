# CUDA 텍스트 입력 처리 비교

2026-12-23 · Ubuntu · RTX 5060 · CUDA 13.5 · Qwen3.5-9B-Q5_K_M.gguf

기준은 DumbRunner `159a34e`다. 후보는 F32 활성화와 기존 누산 순서를 유지하면서 8토큰이 양자화 가중치 디코딩을 공유한다. Q4_K·Q5_K·Q6_K의 전체 타일은 4개 출력 행에서 입력 활성화를 재사용한다. KV와 반복 상태는 층별로 토큰 순서에 맞게 갱신한다. 이 모델의 GPU 작업 공간은 7.09 MiB에서 8.25 MiB로 늘었다. 작업 공간 확보가 어려우면 순차 방식으로 돌아간다.

## 측정

동일한 파일 SHA-256 `dc2a39aef291f91a9116ad214058da0d86eb648743a124bd8c333787c4b9c91c`, 문맥 16,384, CPU 스레드 4개, GPU 전체 층, 순번 i에 대해 ID 42 + 17i, 입력 256개와 이후 32개를 사용했다. 모델 로딩을 제외하고 워밍업 1회 뒤 3회 중앙값을 기록했다. 입력 처리 시간은 첫 로짓 계산까지이며, 출력 단계는 고정 토큰을 한 번에 하나씩 처리한다. 실제 답변 생성이나 Thinking은 포함하지 않는다.

| 구현 | 입력 토큰/초 | 출력 토큰/초 | 입력 처리 |
|---|---:|---:|---:|
| DumbRunner 기존 | 43.83 | 38.43 | 5841 ms |
| DumbRunner 후보 | 151.09 | 38.96 | 1694 ms |
| llama.cpp 6606b17dd | 2701.98 | 66.04 | 95 ms |

별도로 llama-bench 표준 실행 평균은 pp256 2771.94, tg32 66.01 토큰/초였다. 표의 llama.cpp 수치는 [동일 토큰 비교 도구](../tests/compare_llama.cpp)로 얻었다. 구현마다 커널·정밀도·메모리 관리가 다르다. llama.cpp는 256토큰 입력 배치와 자동 Flash Attention 설정을 사용했다. DumbRunner는 입력 처리에서 약 3.45배 빨라졌지만 llama.cpp와 여전히 큰 차이가 있고 단일 토큰 생성 속도 변화는 작다.

## 동작 검증

- 변경 전후 한국어 수도 질문에서 파리와 EOS가 일치했다. 26토큰 질문과 263토큰 고정 입력에서 각각 로짓 파일이 바이트 단위로 일치했다. 후자는 EOS 중단 없이 16개를 생성해 부분 타일과 여러 청크를 검사했다.
- CPU CTest 7/7, CUDA 및 미디어 CTest 16/16 통과. 작은 모델에서 CPU·혼합·GPU 상태 저장 및 복원, 여러 양자화 형식에서 타일과 단일 벡터 계산 결과를 검사했다.
- HTTP로 232토큰을 보내고 같은 범위에서 반복했을 때 128토큰을 재사용했다. 첫 출력 전 시간이 1551 ms에서 694 ms로 줄었다. 다른 범위, 범위 미지정 및 앞부분이 다른 입력에서는 재사용 0이었다. 캐시 크기는 56,885,760바이트였다. 요청마다 앞부분이 바뀌거나 클라이언트가 캐시를 끄면 이 효과는 없다.
- DumbAgent 3b99239의 고정 문서 시험은 기본과 선택형 경로 각각 4/4, 선택형의 합성 수익 시험은 2/2 통과했다. 같은 날 기존 러너로 기록한 승인 대기 제외 중앙값과 비교하면 기본 25.780 → 14.128초, 선택형 22.305 → 8.331초다. 날짜별 실제 검색 속도나 일반 질문 전체에 대한 추정치는 아니다. 기존 앱의 Thinking 상한과 도구 정책을 변경하지 않았다.

## 재현

DumbRunner 저장소에서 CUDA 빌드 경로와 GGUF 경로를 지정한다. 비교 프로그램은 llama.cpp가 빌드된 경우에만 별도로 컴파일한다.

```bash
model="$HOME/ai/models/Qwen3.5-9B-Q5_K_M.gguf"
build=build/linux
ctest --test-dir "$build" --output-on-failure
"$build/DumbRunner" bench model "$model" --backend cuda --ctx 16384 --prefill 256 --decode 32 --warmup 1 --repeats 3
ref="$HOME/ai/llama.cpp"
out=build/llama-ref
cmake -S "$ref" -B "$out" -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120
cmake --build "$out" --target llama-bench
g++ -std=c++17 -O2 -I"$ref/include" -I"$ref/ggml/include" tests/compare_llama.cpp -L"$out/bin" -Wl,-rpath,"$PWD/$out/bin" -lllama -o "$out/compare"
"$out/compare" "$model"
"$out/bin/llama-bench" -m "$model" -p 256 -n 32 -r 3 -ngl 99 -t 4 -o json
```
