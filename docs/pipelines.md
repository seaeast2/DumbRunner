# 백그라운드 모델 연결

호출 프로그램이 DumbRunner 서버를 한 번 시작하고 루프백 HTTP로 여러 작업을 보낸다. 별도 UI나 Python 런타임은 필요 없다. 아래는 저장소 루트에서 PowerShell로 생성 빌드를 시작하는 예다.

```powershell
$server = Start-Process -WindowStyle Hidden -PassThru -FilePath '.\build\multi-cuda\DumbRunner.exe' -ArgumentList 'serve --config configs/generation.json --port 1234'
```

`GET /health`가 200을 반환한 뒤 요청한다. 서버 시작 시 모델을 미리 올리려면 인자에 `--preload qwen35-small,local-korean-model`을 추가한다. 해당 파일이 설치돼 있어야 한다. 별칭은 쉼표로 구분하며 순서대로 로드한다. 미리 올린 세션도 메모리가 부족하면 해제될 수 있다.

## 자동 구성

`POST /dr/v1/pipelines`에 다음 JSON을 보낸다. `planner`에는 등록한 언어 모델 ID를 쓴다.

```json
{
  "planner": "qwen35-small",
  "goal": "Create an image of cherry blossoms with sd15-dev, then use skyreels-i2v to animate the flowers for 1 second.",
  "plan_only": true
}
```

서버는 사용 가능한 작업과 모델 ID를 내부 LLM에 알려 준다. LLM은 요청마다 모델 순서, 지시문, 생성 파라미터를 고른다. 서버는 단계 ID를 만들고 가장 최근의 호환되는 텍스트나 미디어를 다음 단계에 연결한다. 특정 단계의 결과를 재사용하려면 직접 지정 방식을 쓴다. 서버가 계획을 검사하고 잘못된 형식이면 한 번 더 요청한다. 두 번 모두 실패하면 작업에 `invalid_plan` 오류를 기록한다. 모델의 문맥 길이에 입력과 계획용 출력 1,024토큰이 들어가야 한다.

- `plan_only: true`는 계획만 생성한다. 응답의 `result`를 그대로 새 요청 본문으로 보내면 그 계획을 실행한다.
- 생략하거나 `false`로 설정하면 계획을 생성하고 바로 실행한다. 사용한 계획은 `result.pipeline`에 담는다.
- 자동 구성은 최대 8단계다. 모델, 지시문, 옵션이 완전히 같은 호출이 반복되면 첫 반복 직전까지만 실행한다. 계획의 구조와 입력 타입을 검증해도 LLM이 목표를 잘못 해석할 수 있다. 고비용 작업에는 미리보기를 권장한다. 모델 생성 중에 서버 설정을 변경하거나 임의 코드를 실행하지 않는다.

## 직접 지정

다음은 언어 모델이 작성한 프롬프트로 그림을 만들고, 같은 프롬프트와 그림을 영상 모델에 전달하는 요청이다. `-Generation` 빌드와 각 모델의 가중치가 필요하다.

```json
{
  "timeout_ms": 3600000,
  "steps": [
    {
      "id": "scene", "kind": "chat",
      "fields": {
        "model": "qwen35-small", "max_tokens": 64,
        "messages": [{"role": "user", "content": "Write one short English image prompt about a yellow train at sunrise."}]
      }
    },
    {
      "id": "still", "kind": "image",
      "fields": {"model": "sd15-dev", "prompt": {"$from": "scene"}, "size": "512x512", "seed": 42}
    },
    {
      "id": "clip", "kind": "video", "file": "still",
      "fields": {"model": "skyreels-i2v", "prompt": {"$from": "scene"}, "size": "544x544", "duration_ms": 1000, "seed": 42}
    }
  ]
}
```

한 요청에 최대 16단계를 순서대로 실행한다. 각 ID는 영문, 숫자, 밑줄, 하이픈으로 구성한 1~64자 문자열이다. 이전 단계만 참조할 수 있다. 분기하려면 같은 ID를 여러 번 참조한다. 한 단계가 실패하거나 취소되면 나머지는 실행하지 않는다.

| kind | 입력 | 다음 단계에 전달되는 값 |
|---|---|---|
| chat | 대화 API의 fields, messages 안의 content에 텍스트 참조 가능 | 응답 본문 텍스트 |
| transcribe | file과 음성 인식 모델 ID | 전사 텍스트 |
| analyze | file과 선택적 prompt | answer 텍스트 |
| speech | input, voice, 선택적 instructions 등 | WAV |
| image | prompt, size, 선택적 negative_prompt 등 | PNG |
| video | PNG를 가리키는 file과 prompt, size, duration_ms, seed | MP4. rgb24는 마지막 단계에서만 허용 |

`-Server`는 chat을 지원한다. `-Multimodal`은 transcribe와 analyze를 추가한다. `-Generation`은 모든 종류를 지원한다. 텍스트는 `{"$from":"id"}`로 필드 전체를 대체한다. 서버가 미디어를 임시 파일로 관리하며 다음 단계에는 최대 100 MiB까지 전달한다. 파일 경로나 URL은 받지 않는다. 사용자 파일을 보낼 때는 multipart/form-data로 `file`에 파일 하나와 `pipeline`에 JSON 문자열을 넣고, 단계에서 `"file":"$upload"`로 참조한다.

## 작업 상태와 결과

- POST는 작업 ID와 함께 202를 반환한다. `GET /dr/v1/pipelines/{id}`에서 status, step, stage를 조회한다. step은 계획 중에는 0, 실행 중에는 1부터 시작한다.
- 성공하면 `result`에 마지막 단계의 응답이 들어간다. 마지막 단계가 미디어 생성이면 `GET /dr/v1/pipelines/{id}/content`로 파일을 받는다.
- `DELETE /dr/v1/pipelines/{id}`는 실행 중인 작업을 취소하거나 완료된 결과를 삭제한다. 결과 만료 시간은 `result_ttl_seconds`, 대기 시간을 포함한 전체 제한은 `timeout_ms`로 지정한다. 기본 제한은 `analysis_timeout_seconds`를 따른다. 개별 생성 단계의 제한도 적용된다.

## 상주와 메모리

설정 파일 최상위에 `languages` 배열을 추가하면 기존 `text` 모델과 같은 필드를 사용해 언어 모델을 더 등록할 수 있다. 모든 ID는 고유해야 한다. `radio`는 기존 JSON 출력 규칙을 유지한다.

| 설정 | 기본값 | 의미 |
|---|---|---|
| max_resident_models | 4 | 유지할 언어 세션, 음성 인식기, 시각 인코더의 합계. 1~64 |
| resident_vram_mib | 0 | 언어 세션의 GPU 가중치, KV 캐시, 작업 공간을 합친 상한. 0이면 별도 상한 없음 |
| reserve_mib | 512 | 장치 여유 공간으로 남길 용량 |

`GET /v1/models`의 `memory`는 전체 상주 GPU 바이트와 해제 횟수를 보여 준다. 각 모델의 `resident`는 메모리 재사용 여부이고 `resident_gpu_bytes`는 GPU에 유지한 용량이다. CPU 세션과 인코더는 GPU 상주량이 0일 수 있다.

한도를 넘으면 가장 오래 사용하지 않은 세션부터 해제한다. `cuda`는 GPU 메모리가 부족할 때 기존 GPU 세션을 해제하고 다시 시도한다. `auto`는 남은 공간에 맞춰 CPU와 GPU에 나누어 배치할 수 있다. 생성 모델의 GPU 가중치와 임시 버퍼는 실행 단계별로 할당하고 해제한다. 생성 작업은 기존 언어 세션과 공존할 수 있다. 서버 한 개는 추론 작업을 한 번에 하나씩 처리한다.

## 검증

`tests/verify_pipeline.py`는 샘플 0.8B 가중치 하나에 A, B, C 별칭을 등록해 독립 세션을 만들고, 직접 전달한 결과와 서버 내부 전달 결과의 토큰을 비교한다. `--cuda`는 GPU 상주 한도와 해제를 검사한다. `--planner`는 실제 모델로 계획 미리보기와 실행을 검사하므로 모델의 응답에 영향을 받는다.

```powershell
python tests/verify_pipeline.py --exe build/multi-cuda/DumbRunner.exe --cuda --planner
python tests/verify_generation.py --fixture build/multi-cuda/generation_fixture.exe
```

두 번째 명령은 테스트용 생성기와 실제 HTTP 서버, PNG 및 MP4 인코더를 사용해 중간 이미지 해시와 최종 동영상 전달을 확인한다.
