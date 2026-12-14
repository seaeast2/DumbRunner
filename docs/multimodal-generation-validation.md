# DumbRunner 3차 생성 실행·검증 기록

[개발 계획](multimodal-generation-plan.md) · [2차 입력 검증](multimodal-validation.md) · [모델 설정](../configs/generation.json)

**현재 판정은 로컬 실험용이다.** 세 모델을 기존 실행기에서 개별 전환하는 스위치를 제공한다. 아래에서 실제 가중치를 사용한 결과와 고정 입력으로 파일·Worker 처리를 시험한 결과를 구분한다. 기존 Worker의 기본 제공자와 시간 제한은 유지한다.

## 2026-12-12 개발 장치 실측

Windows x64, 시스템 RAM 28,587 MiB, GTX 1070 8 GiB, CUDA 12.9, `sm_61`, CPU 스레드 4개와 기본 GPU 여유분 512 MiB를 사용했다. 처음 모델을 준비할 때 D 드라이브에는 약 121 GiB가 남아 있었다. 세 저장소 설치량 합계는 40,830,877,824바이트다. SkyReels의 가중치만 보면 텍스트 인코더 21.16 GiB, Transformer 5.83 GiB, 이미지 인코더 2.35 GiB, VAE 0.47 GiB다. 구성 요소별로 파일을 매핑하고 다음 단계 전에 해제한다.

아래는 시드 42의 단건 확인 결과다. 같은 컴퓨터에서 다른 빌드와 가중치 설치가 진행됐다. 이때의 시간은 반복 측정 중앙값이나 운영 처리량을 나타내지 않는다.

| 경로 | 관찰 결과 | 판정 범위 |
|---|---|---|
| Qwen3-TTS CPU | 독립 실행 111.63초, 코드 34시점, PCM 65,280개 | 24 kHz 모노 2.72초, 클리핑 없음 |
| Qwen3-TTS CUDA | 가중치 캐시 사용 시 독립 실행 185.71초, GPU 선형 연산 25,875회, GPU 버퍼 최대 3,153,125,376바이트 | CPU와 다른 PCM 22개, 최대 1 LSB, 상대 L2 8.29×10⁻⁶ |
| 초기 통합 음성 CLI | CPU·CUDA 혼합, 적재 68.09초 포함 338.66초, RTF 124.51, 파일 130,604바이트 | Whisper 전사 “비가 그쳤어요. 이제 출발합니다.”, 원문과 일치 |
| SD 1.5 축소 비교 | 128×128, 같은 잡음, Euler 1단계, CFG 6, Python FP32 497.26초 | 최적화 후 U-Net 양·음 조건 최대 절대오차 4.83×10⁻⁶ 이하, RGB 바이트 평균 절대오차 0.00128 |
| SD 1.5 초기 전체 CLI | 512×512, Euler 24단계, 900초 기한 초과 | 완성 파일 미공개, Worker 시간 기준 미달 |
| SD 1.5 전체 HTTP | 512×512, 24단계, CPU·CUDA 혼합, 1,331.36초 | 512,402바이트, PNG 무손실 왕복 통과. Worker 시간 기준 미달 |
| SD 1.5 색상 대조 HTTP | 같은 실행 파일·시드·크기·설정으로 `yellow`만 `red`로 변경, 970.40초 | 빨간 열차 확인, PNG 571,797바이트. Worker 시간 기준 미달 |
| SkyReels 사전 점검 | 텍스트 최대 조각 4,999,880,704바이트 매핑·페이지 접근 3.91초, 토큰 ID 대조 통과 | 544×544 9장 기준 attention [3468, 12, 128] CPU 36.84초, CUDA 2.42초, 최대 절대오차 5.36×10⁻⁶, 상대 L2 2.72×10⁻⁶ |
| SkyReels I2V 전체 HTTP | 544×544, FP32, 30단계, 9장 복원 후 6장 출력. 총 7,303.50초, 출력 1초당 29,214.01초 | 무음 H.264 24fps 250ms MP4, 106,968바이트. Worker 시간 기준 및 고정 카메라·동작 평가 미달 |
| 컴파일러 실험 | Talker BF16 가중치, FP32 누산, 1×2048 입력과 6144×2048 행렬 | 스칼라 36.53 ms, 수작업 AVX2 2.69 ms, 생성 AVX2 1.86 ms, 가상 NPU 13.52 ms, 최초 전송 포함 CUDA 270.22 ms |

초기 CLI WAV의 SHA-256은 `6eea4f603178fd3708cd83e9ca3a5b1efbb2504927e03f15ca91a0f07a8b20cc`다. 실행 파일은 `ef1b670ba68955b724f32dcf9df8c18da26bfc815356166bd3d7f38e02d84938`였고 이후 GPU 캐시와 커널을 변경했다. 원본 음성의 CPU·CUDA 차이는 PCM16으로 변환한 뒤 비교했다. 이 한 문장만으로 화자의 연기 품질을 판정하지 않는다.

음성 기준은 qwen-tts 0.1.1, PyTorch 2.7.1+cpu, Transformers 4.57.3에서 FP32로 실행했다. 처음 두 시점의 코드 접두사를 고정한 2×33,792개 점수의 상대 L2는 2.45×10⁻⁶, 최대 절대오차는 1.47×10⁻⁴였다. 단위 허용오차를 처음 넘긴 위치는 0부터 센 인덱스 64였다. 같은 코드 41시점으로 복원한 78,720개 파형 샘플은 상대 L2 2.66×10⁻⁶, 최대 절대오차 3.05×10⁻⁶였으며 모두 허용오차 안에 들었다. 두 비교 모두 모델 단위 상대 L2 기준 0.001을 통과했다. 난수 구현이 달라 시드 42로 자유 생성한 길이는 Python 3.28초, C++ 2.72초였다.

SD 비교에는 PyTorch 2.7.1+cpu, Transformers 4.57.3과 Diffusers 0.35.2를 썼다. CUDA 합성곱 및 attention 변경 후 부정·긍정 CLIP 임베딩의 상대 L2는 각각 1.81×10⁻⁶, 2.05×10⁻⁶였다. 잠재값과 VAE의 상대 L2는 2.01×10⁻⁵, 1.64×10⁻⁵였다. 단위 연산 허용오차를 적용하면 부정 CLIP 1개, 잠재값 88개, 복원값 2,034개가 한계를 초과한다. 첫 위치는 부정 CLIP 인덱스 41,491이다. 축소 시험의 수치 오차와 전체 해상도에서의 지시 충실도는 따로 평가한다.

가상 NPU의 해당 투영은 SRAM 24,640바이트, DMA 25,272,320바이트를 썼다. 전체 요청의 반복 측정에서 속도 개선을 확인하기 전까지 생성한 AVX2 코드는 시험 전용이다.

SD의 전체 실행에는 실험용 설정에서 이미지 기한을 7,200초로 늘렸다. Worker와 기본 설정은 900초를 유지한다. 직접 링크한 시험용 실행 파일 SHA-256은 `f70573cac5975ac655699670b350dccb20b86dc7fd7b35167e55a879b7a6fba7`, PNG는 `f0a9153375c7ad8044d708bdba80b551608084112c046b1e398443d0a25e8bc3`이다. 적재 38.67초, 조건 계산 92.04초, 확산 1,135.80초, VAE 52.38초, PNG 기록 8.52초였다. 프로세스 최대 RAM 3,634,552,832바이트, GPU 버퍼 최대 3,515,213,824바이트, 호스트에서 GPU로 59,276,997,672바이트, 반대로 52,073,742,216바이트를 전송했다. 노란색 열차와 오른쪽의 빈 선로는 보이지만 열차가 화면을 가로질렀으며 역 건물은 분명하지 않았다. 이 사례를 색·위치 대조 시험의 합격으로 세지 않는다.

색상 대조 PNG의 SHA-256은 `b5a2d374282df5ee5e43d99adea9be6e4f1f01355835f493f2dffc3c1aacf4ac`다. 두 이미지 모두 요청에 따라 열차 색이 달라졌으나 열차가 왼쪽에만 머물지 않았다. 색 이외에 전선·수목·열차 형상도 달라졌다. 대조군 생성 전후의 greedy 채팅 토큰 ID는 일치했다.

### 실제 영상의 단계별 측정

위 SD 1.5 PNG와 `The train slowly moves to the right. Fixed camera.`를 입력으로 썼다. 기한은 실험용 설정에서만 14,400초로 늘렸다. 기본 3,600초 이내에는 끝나지 않았다. HTTP 벽시계 시간은 7,305.28초였다. 서버를 재시작하지 않고 영상 생성 전후에 실행한 greedy 채팅의 토큰 ID는 모두 `[22836, 154735, 159951]`였다.

| 구간 | 초 |
|---|---:|
| 대기 | 0.64 |
| 가중치 검사와 적재 | 703.53 |
| UMT5 텍스트 조건 | 1,251.61 |
| CLIP 이미지 조건 | 251.36 |
| 첫 장과 패딩의 VAE 인코딩 | 233.88 |
| UniPC 확산 30회 | 4,489.26 |
| VAE 복원과 프레임 전달 | 361.76 |
| 영상 기록 | 2.68 |

영상 기록은 복원 중 프레임을 받을 때마다 진행하므로 두 구간이 일부 겹친다. CPU·CUDA 혼합 실행에서 프로세스 최대 RAM 13,983,023,104바이트, 추론기 GPU 버퍼 최대 6,220,421,504바이트, 호스트→GPU 전송 647,491,846,032바이트, GPU→호스트 전송 423,244,570,624바이트였다. 작업 시작 시 RAM 추정치 5,670,563,840바이트보다 프로세스 최고 작업 집합이 컸다. 파일 매핑과 이전 실행을 포함한 프로세스의 최고 사용량이므로 다른 장치의 메모리 보장값으로 쓰지 않는다.

실행 파일 SHA-256은 `8092326e57f19679f99720ab5007e043b61e827a456d78f8ccddfbcc4511391c`, MP4는 `bb4c2e7cb73a4f017c7908d592305db8faa934fe796a2d1a5fceb25819a24a0d`다. 초기 잠재값의 형상은 시간·높이·너비·채널 순으로 3×68×68×16이다. NumPy로 재현한 초기 잡음 앞 8개와의 최대 절대오차는 0이다. 당시 실행 파일에는 동작 지시 해시가 없어 비교 상태는 `settings_only`다. 벤치마크에 기록된 첫 이미지 해시는 확인했다. 확산 1·15·30단계의 표본은 기록했으나 Python 전체 모델과 대조하지 않았다.

FFprobe에서 H.264 단일 스트림, YUV420P 제한 범위, 24fps, 6장의 PTS가 각각 0부터 1/24초씩 증가함을 확인했다. 여섯 장의 디코딩된 휘도 해시는 서로 다르고 처음과 끝의 픽셀당 평균 절대 휘도 차이는 20.32였다. 첫 장·가운데·마지막을 비교하면 노란 열차와 오른쪽 선로가 유지되지만 가까운 창문과 문 모양이 변하고 나무와 배경도 움직인다. 고정 카메라로 천천히 오른쪽으로 출발한다는 지시를 충족했다고 판정하기 어렵다.

### 빌드와 회귀 시험

| Release 빌드 | CPU CTest | CUDA CTest |
|---|---:|---:|
| 텍스트 전용 | 4/4 | 5/5 |
| 기존 멀티모달 입력 | 14/14 | 15/15 |
| 생성 포함 | 20/20 | 21/21 |

중간 멀티모달 CUDA 빌드에서 `tensor` 시험이 한 차례 `invalid tensor shape or buffer`로 실패했다. 위 표에는 재빌드 후 결과를 적었다. 최종 멀티모달 CUDA와 생성 CUDA에서 각각 `ctest -R '^tensor$' --repeat until-fail:10`을 추가 실행해 10회씩 통과했다.

CUDA 시험은 2,560채널 U-Net 잔차 결합, Wan의 시간축 합성곱과 앞 프레임이 없는 경우, 업샘플링·다운샘플링, 전체 키에 걸친 attention 정규화와 GPU에 중간값을 유지하는 GELU 투영을 포함한다. 생성 HTTP 시험은 잘못된 모델, 중복 필드, 해시가 바뀐 명세와 가중치, 시간 초과, 큐 포화, 취소·삭제·만료, 뒤이은 20건 및 정상 요청을 검사한다. 별도 프로세스를 강제 종료한 뒤 같은 포트에서 시작해 미완성 파일 정리도 확인했다.

고정 입력 시험용 실행 파일로 같은 서버에서 WAV → PNG → MP4의 순차 실행을 확인했다. 고정 이미지 20장과 영상 21개를 HTTP로 받아 파일과 평가표를 점검했다. 세 화면비와 네 길이의 조합 12개 및 추가 지시 9개가 모두 단일 H.264 스트림, YUV420P, 24fps, 목표 크기·장수·프레임별 PTS 검사를 통과했다. FFmpeg로 21개를 끝까지 디코딩했다. 이 수치는 실제 생성 모델의 품질 평가에서 제외한다.

기존 입력 분석은 `verify_multimodal.py --http`의 10쌍과 `verify_queries.py`의 8개 사례를 통과했다. 음성 질의의 근거는 질문 발화 위치를 가리키며 모델 답변의 사실성을 보증하지 않는다.

`verify_http.py --memory-test`는 첫 실행에서 다른 대용량 모델 적재와 겹쳐 채팅 요청이 240초를 넘었다. 부하가 줄었을 때 같은 제한으로 재실행해 CLI·HTTP 토큰과 이미지 응답, 채팅 20회 반복, 취소·복구, 만료, GPU 예산 초과와 같은 서버의 CPU 전환까지 통과했다. 별도로 진행된 채팅 세션 변경을 포함한 생성 빌드에서도 CPU·CUDA CTest와 이 HTTP 시험을 다시 통과했다.

라디오 회귀 시험에서는 원고 1,222자와 대사 두 건을 전달했다. 장면 요약이 성공한 뒤 연출 응답 세 건이 모두 대사를 빠뜨려 Worker에서 `Incomplete line coverage`로 거부됐다. 이 요청의 [출력 제약](../src/service/direction.h)에 대사 순서·개수, 지정 화자, 필수 텍스트, 강도, 근거 블록과 화자 미확인 시의 검토 표시를 반영했다. 일반 채팅에는 이 규칙을 적용하지 않는다.

변경 후 같은 `verify_radio.py --episode` 시험에서 최초 적재와 첫 토큰은 251.93초였다. 예열 후 장면 요약 145.87초와 대사 연출 135.15초는 각각 180초 안에 끝났다. 실제 Worker가 장면 1건과 대사 2건을 수락했고, 대사별 화자·근거는 `c01/b05`, `c02/b07`이었다. 요약은 사진첩의 마지막 장을 꺼낸 시점을 탑승 뒤로 옮겼다. 시험 원고에서는 탑승 전이다. 구조 검사 통과와 원문 충실도는 별도로 판단해야 한다.

```powershell
python tests/verify_http.py --exe $dr --memory-test
python tests/verify_multimodal.py --exe $dr --http
# 위 실행에서 출력된 v0.mp4, v3.mp4 폴더를 $samples에 지정한다.
python tests/verify_queries.py --exe $dr --samples $samples
python tests/verify_radio.py --exe $dr --worker-src $src --episode
```

## 설치와 재현

Windows x64, Visual Studio 2022 C++ 도구와 CMake가 필요하다. 실행 시 추론 서버, Python, ComfyUI를 호출하지 않는다. SDK, 가중치, 시험 원고와 결과는 각각 `.tools/`, `models/`, `build/` 또는 `out/`에 두고 배포본에 넣지 않는다.

```powershell
.\scripts\setup-multimodal.ps1
.\scripts\setup-generation.ps1 -Model tts-ko,sd15-dev,skyreels-i2v -PlanOnly
.\scripts\setup-generation.ps1 -Model tts-ko
.\scripts\setup-generation.ps1 -Model tts-ko -VerifyOnly
.\scripts\build.ps1 -Generation -BuildDir build/generation-cpu
# GTX 1070 sm_61용 CUDA 12.9 도구를 준비한 경우
.\scripts\setup-cuda.ps1
.\scripts\build.ps1 -Generation -Cuda -BuildDir build/generation-cuda
$dr = '.\build\generation-cuda\DumbRunner.exe'
$cfg = '.\configs\generation.json'
& $dr doctor
```

설치할 별칭만 `-Model`로 지정한다. `-PlanOnly`는 내려받지 않는다. 중단된 전송은 같은 명령으로 이어받는다. 기존 파일이나 완성된 임시 파일의 해시가 다르면 자동 교체하지 않는다. 입력 분석을 병행할 때는 `.\scripts\setup-sample-models.ps1`도 실행한다.

대용량 파일을 나눠 준비할 때는 `-Model skyreels-i2v -Component tokenizer,transformer,vae`처럼 명세의 최상위 항목을 지정한다. 선택한 파일만 검사하므로 실행 전에는 `-Component` 없이 `-VerifyOnly`로 전체를 확인한다.

| 모델 | 원본과 사용 조건 | 설치 바이트 | 실행 프로필 |
|---|---|---:|---|
| [tts-ko](../configs/manifests/tts-ko.json) | [Qwen3-TTS CustomVoice 1.7B](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice/tree/0c0e3051f131929182e2c023b9537f8b1c68adfe), Apache-2.0 | 4,520,159,586 | Sohee, 한국어, BF16 가중치와 FP32 누산, 24 kHz |
| [sd15-dev](../configs/manifests/sd15-dev.json) | [Stable Diffusion v1.5](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/tree/451f4fe16113bff5a5d2269ed5ad43b0592e9a14), CreativeML Open RAIL-M | 4,266,665,305 | FP32, 512×512 및 1024×576, Euler normal 24단계, CFG 6 |
| [skyreels-i2v](../configs/manifests/skyreels-i2v.json) | [SkyReels V2 I2V 1.3B](https://huggingface.co/Skywork/SkyReels-V2-I2V-1.3B-540P-Diffusers/tree/2ebddae5eaa54f0902c00656b5f705d9aa8c47f4), 저장소 LICENSE | 32,044,052,933 | 실험용 FP32, UniPC 30단계, flow shift 5, guidance 5 |

원본 파일별 크기와 SHA-256은 위 명세에 있다. 변환본은 지원 목록에 넣지 않았다. 라이선스와 고지 파일은 각 리비전에서 확인한다. 가중치의 사용 제한 및 재배포 조건은 모델마다 다르다. 빌드는 로컬 FFmpeg 8.1 LGPL 공유 라이브러리와 LICENSE.txt를 복사한다. WAV는 직접 PCM16 LE로 쓰고 PNG는 FFmpeg PNG, H.264는 libopenh264를 사용한다. Worker의 libx264 인코더는 별도 설치다. FFmpeg·OpenH264의 라이선스와 코덱 관련 배포 요건을 별도로 검토한 뒤 배포한다.

## 생성 명령

```powershell
& $dr speak --config $cfg --model tts-ko --voice Sohee --language ko --input '비가 그쳤어요. 이제 출발합니다.' --instructions '차분하게 읽어 주세요.' --output line.wav
.\scripts\setup-generation.ps1 -Model sd15-dev
& $dr image --config $cfg --model sd15-dev --prompt 'A yellow train on the left, empty track to the right, small station after rain' --size 512x512 --seed 42 --output station.png
.\scripts\setup-generation.ps1 -Model skyreels-i2v
& $dr video --config $cfg --model skyreels-i2v --image station.png --prompt 'The train slowly moves to the right. Fixed camera.' --size 960x544 --duration-ms 2000 --seed 42 --output shot.mp4
& $dr serve --config $cfg --host 127.0.0.1 --port 1234
```

생성 CLI는 기본적으로 `configs/generation.json`을 사용한다. 서버는 기존 `configs/multimodal.json`이 기본이므로 생성 설정을 지정한다. `--json`으로 메타데이터를 추가 저장할 수 있다. 미디어 파일을 교체하려면 `--overwrite`가 필요하다. 첫 이미지도 만들 때는 `--image station.png` 자리에 `--image-prompt 'A yellow train at a station' --first-output station.png`를 쓴다. 영상만 재시도할 때 `--image`로 저장한 장면을 지정한다. 기본 시드는 42이며 영상은 명시적으로 지정한다.

설정의 각 `backend`는 `cpu`, `auto`, `cuda` 중 하나다. `cuda`는 GPU 대상 행렬 연산을 CPU로 임의 대체하지 않는다. 토큰화·샘플링·프레임 기록 등 호스트 연산도 있다. 결과의 `device`는 실제 선형 연산 계수로 결정한다. `plan`의 RAM은 매핑할 파일 전체 크기와 구별한 사전 추정치다. `metrics.peak_gpu_allocated_bytes`는 추론기가 할당한 버퍼 기준이며 드라이버 포함 장치 전체 사용량은 별도다.

## 로컬 HTTP

[요청·응답과 오류 코드](multimodal-generation-plan.md#api)에 맞춘 부분 API다. 생성과 기존 분석은 추론 큐 하나를 공유한다. 업로드 100 MiB, 음성 128 MiB, PNG 12,000,000바이트, MP4 256 MiB, RGB24는 치수에 맞는 정확한 길이를 검사한다. 서버로 경로나 URL을 전달할 수 없다.

```powershell
$url = 'http://127.0.0.1:1234'
Invoke-RestMethod "$url/v1/models"
$body = @{kind='speech';model='tts-ko';voice='Sohee';input='비가 그쳤어요.'} | ConvertTo-Json
$job = Invoke-RestMethod "$url/dr/v1/generations" -Method Post -ContentType 'application/json; charset=utf-8' -Body $body
$path = "$url/dr/v1/generations/$($job.id)"
do {
    Start-Sleep -Milliseconds 500
    $state = Invoke-RestMethod $path
} while ($state.status -in 'queued','running')
if ($state.status -eq 'succeeded') {
    Invoke-WebRequest "$path/content" -OutFile response.wav
    Invoke-RestMethod $path -Method Delete
} else { $state.error }
```

동기 음성은 `kind`를 생략하고 `POST /v1/audio/speech`에 보내면 WAV 본문을 반환한다. 동기 이미지의 PNG는 `POST /v1/images/generations` 결과의 `data[0].b64_json`이다. 영상의 `input_reference`는 PNG 또는 JPEG multipart 파일 하나다. `/v1/videos`와 `/dr/v1/generations`에서 같은 영상 ID를 조회한다. Worker용 무손실 전송에는 후자의 multipart에 `kind=video`, `output_format=rgb24`를 추가한다. RGB 행 패딩이 없고 프레임마다 위에서 아래로 RGB 채널이 반복된다.

`files_present`는 파일과 크기를 확인한 상태다. 요청 처리 시 SHA-256 확인을 마치면 `sha256_verified`, 실제 파일 생성까지 성공하면 `execution_verified`가 설정된다. 서버 시작 직후에는 선택한 기능마다 시험 요청을 한 번 수행한다. 검증하지 않은 모델을 Worker에 등록하지 않는다. 결과의 기본 보관 시간은 600초다. 활성 다운로드는 소유권을 유지하며, 삭제 또는 만료 후 신규 조회는 404다.

Worker는 접수 시 남은 시간 `timeout_ms`를 함께 보낸다. 서버는 설정의 `timeout_seconds`와 비교해 더 짧은 기한을 적용한다. 모델·해상도·영상 길이·발화 길이 구간이 같은 최근 성공 기록이 있으면 앞선 요청의 예상 잔여 시간까지 합산한다. 기한 초과가 예상되면 503, 접수 후 대기 또는 실행 중에 한도를 넘기면 504다. 기록이 없는 첫 요청은 사전 추정이 불가능하다. 프로세스를 다시 시작하면 실행 시간 기록도 초기화된다.

## 비교 시험

```powershell
$bin = Split-Path $dr
ctest --test-dir $bin --output-on-failure
python tests/verify_generation.py --fixture "$bin\generation_fixture.exe"
python tests/benchmark_generation.py --exe $dr --kind speech --single --transcribe --out build/line
python tests/benchmark_generation.py --exe $dr --kind image --single --out build/station
python tests/benchmark_generation.py --exe $dr --kind video --single --image build/station/00-00.png --out build/shot
python tests/benchmark_generation.py --exe $dr --kind speech --single --http --check-chat --transcribe --out build/line-http
python tests/benchmark_generation.py --exe $dr --kind video --single --http --size 544x544 --duration-ms 250 --image build/station/00-00.png --out build/short
& "$bin\projection_test.exe"
& "$bin\skyreels_test.exe" --probe --cuda models/skyreels-i2v
```

`generation_fixture.exe`는 CTest 전용 실행 파일이다. 고정 파형·색상표·프레임을 실제 모델 함수 대신 링크하고 나머지 CLI, HTTP, 해시 검사, 큐, 기록 및 삭제 경로를 공유한다. 배포 실행 파일에서 이 동작을 선택할 수 없다. 단일 모델에서 `--single`을 빼면 최초 실행, 준비 2회, 반복 5회로 측정한다. CLI는 프로세스 시작부터, HTTP는 제출부터 다운로드까지의 경과 시간을 측정한다. 반복 구간의 대기·적재·추론·기록 시간, 프로세스 최대 RAM, 추론기 GPU 할당과 전송량은 `repeat_summary`에서 중앙값과 범위를 확인한다. `--suite`는 [고정 사례](../tests/generation_cases.py)를 순회한다. 각 실행에는 새 출력 폴더를 지정한다.

### 실험용 기한으로 시연 재현

아래 예시에서는 저장소의 `build` 바로 아래에 실험용 설정을 새로 만들어 사용한다. 이미지 7,200초, 영상 14,400초로 기한만 늘린다. `--kind demo`는 같은 서버에서 음성, 이미지, 영상 순으로 한 번씩 요청한다. 처음 두 결과를 저장하고, 그 PNG를 다음 요청에 첨부해 544×544, 250ms 영상으로 만든다. 생성 단계에서 실패하면 이미 완성한 파일과 마지막 진행 단계가 남는다.

```powershell
$lab = Get-Content $cfg -Raw -Encoding UTF8 | ConvertFrom-Json
foreach ($entry in $lab.generators.PSObject.Properties.Value) {
    $entry.manifest = (Resolve-Path (Join-Path 'configs' $entry.manifest)).Path
}
$lab.generators.image.timeout_seconds = 7200
$lab.generators.video.timeout_seconds = 14400
$labCfg = Join-Path $PWD 'build/generation-demo.json'
[IO.File]::WriteAllText($labCfg, ($lab | ConvertTo-Json -Depth 10), [Text.UTF8Encoding]::new($false))
python tests/benchmark_generation.py --exe $dr --config $labCfg --kind demo --http --check-chat --out build/demo
```

색만 바꾼 빨간 열차는 이미지 프롬프트 1번이다. 영상의 1번과 2번은 각각 반대 방향과 정지 조건이다. 단일 이미지의 `--size 1024x576` 옵션으로 Worker 배경 크기도 별도로 시험할 수 있다.

```powershell
python tests/benchmark_generation.py --exe $dr --config $labCfg --kind image --prompt-index 1 --single --out build/red-train
python tests/benchmark_generation.py --exe $dr --config $labCfg --kind video --prompt-index 1 --single --size 544x544 --duration-ms 250 --image build/demo/station.png --out build/move-left
python tests/benchmark_generation.py --exe $dr --config $labCfg --kind video --prompt-index 2 --single --size 544x544 --duration-ms 250 --image build/demo/station.png --out build/still
```

### 수치·품질 평가

원본 모델 비교에는 [음성](../scripts/reference_tts.py), [이미지](../scripts/reference_image.py), [영상](../scripts/reference_video.py) 스크립트의 `--help`를 참조한다. 이 시험에만 PyTorch 및 모델별 Python 패키지를 설치한다. 시험용 실행 결과와 Worker의 운영 전환 판단을 구분한다.

영상 비교 스크립트의 `--native-metadata`에는 CLI가 기록한 결과 JSON 또는 영상 한 건이 있는 벤치마크 보고서를 전달한다. 입력 파일과 앞뒤 공백을 제거한 동작 지시의 SHA-256, 모델 리비전·크기·길이·시드·스케줄을 확인한다. 해시가 없는 이전 결과는 `settings_only`로 표시한다. 전체 기준 실행에서는 초기 잡음과 1·15·30단계 잠재값을 각각 8개씩 비교한다. 전체 텐서 오차는 측정하지 않는다. `--worker`는 다른 난수열과 BF16을 쓰는 독립 기준이다.

다음 명령은 NumPy만 사용해 초기 잡음 샘플을 검증한다. 이때 이후 단계의 샘플은 개수와 유한성만 확인한다.

```powershell
python scripts/reference_video.py --noise-only --image build/demo/station.png --native-metadata build/demo/report.json --out build/demo/noise
```

`--http`는 한 서버에서 비동기 작업을 순차 실행하고 `report.json`에 마지막으로 관찰한 단계와 완료량을 남긴다. `--check-chat`은 생성 전후 동일 greedy 채팅의 토큰 ID를 비교한다. `--suite`에서 영상은 지정한 첫 장을 사용해 화면비와 길이 12가지, 추가 동작 지시 9가지를 순회한다. 음성 평가는 다음 명령으로 진행한다. `$wavDir`에는 같은 순서의 기준 WAV 35개를 `00-00.wav`부터 `34-00.wav`까지 둔다.

```powershell
python tests/benchmark_generation.py --exe $dr --kind speech --suite --transcribe --out build/tts-suite
python tests/evaluate_tts.py --report build/tts-suite/report.json --runner $dr --config $cfg --reference $wavDir --out build/tts-evaluation
# 청취자가 listening/review.json을 작성한 뒤 실행한다.
python tests/evaluate_tts.py --score build/tts-evaluation
```

이미지는 색·수량·위치 조건을 바꾼 10쌍을 확인하고, 영상은 12가지 규격의 재생 여부와 동작 10건을 평가한다. 다음 명령으로 만든 평가표의 `null`을 관찰에 따라 `true` 또는 `false`로 채운다. 평가는 `--template`을 `--review`로 바꿔 다시 실행한다. 입력·결과 해시가 다르거나 평가가 누락되면 점수를 집계하지 않는다.

```powershell
python tests/benchmark_generation.py --exe $dr --kind image --suite --out build/images
python tests/benchmark_generation.py --exe $dr --kind video --suite --image build/images/00-00.png --out build/videos
python tests/evaluate_visuals.py --suite build/images --template build/image-ratings.json
python tests/evaluate_visuals.py --suite build/videos --image build/images/00-00.png --template build/video-ratings.json
```

## 썰만툴 Worker 연동

기준은 GameBoxWebServer의 [6aeb8cfc](https://github.com/seaeast2/GameBoxWebServer/tree/6aeb8cfc1a84fff060e2e73638ba8aad9d968316/workers/video)다. 변경 사항은 DumbRunner 저장소의 [연동 폴더](../integrations/worker)에 보관한다. 운영 배포와 작업 수락은 별개다. 아래 명령은 해당 리비전의 시험용 체크아웃을 `$gamebox`로 지정한 경우에만 실행한다.

```powershell
$bridge = Resolve-Path integrations/worker
$src = Join-Path $gamebox 'workers/video/src'
git -C $gamebox apply --check "$bridge/worker.patch" "$bridge/profile.patch"
if ($LASTEXITCODE) { throw 'Worker revision mismatch' }
git -C $gamebox apply "$bridge/worker.patch" "$bridge/profile.patch"
Copy-Item "$bridge/dr_client.py","$bridge/dr_video.py" -Destination "$src/ssulvideo_worker"
python tests/verify_worker_registration.py --worker $src
python tests/verify_worker_recovery.py --worker $src
python tests/verify_worker_generation.py --worker $src --exe "$bin/generation_fixture.exe"
python tests/verify_worker_generation.py --worker $src --exe $dr --real-speech
python tests/verify_worker_video.py --worker $src --ffmpeg $x264ffmpeg --ffprobe .tools/ffmpeg/bin/ffprobe.exe
python tests/verify_generation_demo.py --worker $src --wav build/line/00-00.wav --video build/shot/00-00.mp4 --ffmpeg $x264ffmpeg --ffprobe .tools/ffmpeg/bin/ffprobe.exe --out build/demo.mp4 --exe $dr
```

- `DR_GENERATION_URL` 기본값은 `http://127.0.0.1:1234`다. Worker가 실행되는 호스트의 루프백 주소만 사용한다.
- `DR_SPEECH_PROVIDER`, `DR_IMAGE_PROVIDER`, `DR_VIDEO_PROVIDER`를 기능별로 `dumbrunner`로 설정한 경우에만 해당 제공자를 쓴다. 기존 경로로 복구할 때는 해당 변수를 제거한다. 등록한 음성은 Sohee 하나이며 배경에는 기존 한글 글꼴과 Pillow가 필요하다.
- [4차 검증 결과](multimodal-generation-optimization-validation.md#신규-영상-작업-등록-보류)에 따라 현재 Worker 패치는 FP32 신규 영상 작업의 자동 등록을 보류한다. 영상 제공자를 선택해도 로컬 시험과 기존 작업 복구만 가능하다.
- `RADIO_WORKER_ENABLED=1`과 `DR_RADIO_ONLY=1`을 함께 설정하면 영상 프로필 없이 라디오 작업만 요청한다. GPU UUID는 최대 한 개를 지정하고, 생략 시 로컬 `dumbrunner` 슬롯을 쓴다. 영상은 `skyreels-v2-i2v-540p-fp32` 버전 1 전용 프로필을 쓴다. 기존 BF16 프로필로 FP32 결과를 보고하지 않는다. 음성은 `speechProvider=dumbrunner`와 지정 모델 리비전 및 Sohee 화자를 확인한다. 음성·영상 전환에는 공유 패키지와 백엔드용 `profile.patch`도 적용하고 검증해야 한다.
- 전송이 끊겼을 때는 작업 폴더의 `*.dr.json`에 기록된 제공자, 입력 해시, 작업 ID와 원본 해시를 우선 확인한다. 일시적인 조회·다운로드 실패나 Worker 종료 때는 기존 ID와 기한을 유지한다. 사용자가 작업을 취소하면 서버에도 취소를 요청한다. 완료된 로컬 결과는 검증 후 재사용한다. 서버가 404를 반환하고 원본이 없으면 이전 ID를 남기고 한 번만 다시 등록한다. 제출 응답 자체가 유실되어 ID가 없을 때는 중복 제출을 피하도록 중단하고 기록을 남긴다.
- 운영 `RADIO_COMFY_CHECKPOINT`의 파일명과 해시, ComfyUI 버전은 확인되지 않았다. 개발용 SD 1.5 결과는 운영 체크포인트와의 동등성 근거로 쓰지 않는다.

### Worker 사본에서 확인한 항목

지정 커밋에 대한 두 패치의 적용·역적용 가능 여부와 슬롯 등록 조건을 확인했다. HTTP 요청으로 생성한 실제 Qwen3-TTS WAV를 Worker가 검증한 뒤 재시도에서 같은 파일을 재사용했다. 고정 RGB 배경을 사용한 한글 표지와 썸네일 합성 10건, 영상 프레임 수 계산 12건, BF16 작업 거부, 작업 취소, 원본을 이용한 미리보기 복구도 통과했다. 영상 인코딩 경로는 544×544 고정 RGB 6장과 별도 설치한 libx264로 검사했다.

실제 생성한 대사 WAV와 SkyReels의 6장짜리 무음 MP4를 [합성 시험](../tests/verify_generation_demo.py)에 넣었다. 입력 영상을 30fps로 변환하고 대사 길이에 맞춰 마지막 화면을 연장한 뒤 Worker의 `compose.assemble`에 전달했다. 결과는 1080×1080 H.264 82장(2.733초)과 48 kHz 스테레오 AAC다. 이 중 74장은 마지막 화면을 유지한 부분이다. 마지막 화면을 반복하는 구간의 축소 휘도 평균 절대오차 최댓값은 0.2256이었다. AAC를 다시 디코딩해 원본과 비교한 음성 코사인 유사도는 0.99941이었다. 별도의 72장짜리 24fps 시험 영상에서는 30fps 90장으로 변환하고 연장하지 않았다.

합성본 SHA-256은 `3276d09b870e2acf1d25da904af6a9d0e6a7f85f27fc536310f379871016e538`이다. 2차 `analyze`로 다시 열자 발화 0~2,740ms 구간에서 “비가 그쳤어요. 이제 출발합니다.”를 인식했다. 화면 표본 시각은 0, 533, 1,067, 1,633, 2,167, 2,700ms다. 두 번째 표본부터는 연장 구간이므로 이 분석으로 열차의 이동 방향을 판정하지 않았다. 원본 6장으로 움직임을 따로 확인했다.

연결 복구 시험은 무응답·부분 다운로드, 제출 응답 유실, Worker 종료, 만료와 사용자 취소를 구분한다. 패치 적용 후 라디오와 영상의 상위 작업 처리까지 포함해 오프라인으로 재현했다.

### 전환 전 남은 검증

| 대상 | 남은 항목 |
|---|---|
| 음성 | 실제 35문장 전부의 재생·발화 누락·중복·기준 대비 CER, 10쌍의 블라인드 청취. 419·420·421자 분절 단위 시험으로 긴 음성의 품질을 판정할 수 없다. |
| 이미지 | 운영 체크포인트와 ComfyUI 버전 확정, 24단계 전체 수치 대조, 10쌍의 지시 충실도 및 실제 1024×576 배경 10장을 사용한 합성. |
| 영상 | 실제 1·2·4초를 포함한 12종 규격과 10개 동작 평가, 반대 방향·정지 대조군, 네이티브 BF16 장치에서 기준 Worker와의 수치·품질 비교. |
| 성능 | 동시 부하를 통제한 준비 2회와 측정 5회, 가중치·중간값의 FP16 및 양자화 오차, VAE 공간 타일 경계와 전체 화면 비교. GTX 1070에서는 네이티브 BF16을 지원하지 않는다. |
| 연동 | TypeScript 빌드, Oracle 연동 및 실제 작업 스케줄링. 외부 작업 수락, 업로드, 운영 저장소 변경은 수행하지 않았다. |
