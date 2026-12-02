# 가상 오디오 시뮬레이터

48 kHz 마이크와 VAC의 독립 시계를 다음 이벤트 시각으로 전진시킨다. 마이크는 원본 위치를 확인할 수 있는 PCM을 만들고, DF3와 VoxLock을 대신하는 작업은 설정된 시간이 지나면 PCM을 전달한다. Windows 엔진과 같은 입력 큐, 출력 링, 재생 및 버퍼링 코드, 과부하 판정, 드리프트 추정기와 샘플 변환기를 사용한다. 같은 버전, 시나리오, 시드로 실행하면 JSON 보고서가 재현된다.

## 실행하기

저장소 루트에서 실행한다. Rust 도구 체인과 Python 3이 필요하다. 기본 시나리오는 가상 시간 10초다.

```sh
cargo test --locked --manifest-path native/stream/Cargo.toml --lib --example audio_sim
cargo run --release --locked --manifest-path native/stream/Cargo.toml --example audio_sim
```

추론·장치·IPC 중단을 재현하고, 가상 수신 시각으로 GUI와 같은 watchdog 정책을 재생한다. stdout은 JSON 보고서다. IPC 기록 경로에는 새 파일 이름을 지정한다.

```sh
cargo run --release --locked --manifest-path native/stream/Cargo.toml --example audio_sim -- \
  --scenario native/stream/examples/audio_sim/scenarios/interruptions.json \
  --ipc-trace interruptions.jsonl > interruptions.json
python3 scripts/replay_audio_watchdog.py interruptions.jsonl
```

장시간 시험은 분 단위 큐 점유량과 클럭 추정값을 남긴다. 아래 시나리오는 첫 40분 동안 출력 클럭을 −500, −120, +40, +500 ppm으로 바꾸고 이후 기준 속도를 유지한다.

```sh
cargo run --release --locked --manifest-path native/stream/Cargo.toml --example audio_sim -- \
  --scenario native/stream/examples/audio_sim/scenarios/clock.json \
  --seconds 86400 --seed 2026 > clock-24h.json
```

CPU INT8 실측 기록으로 24시간 시험을 재현하려면 저장소 루트에서 실행한다. `--inference-trace`는 JSON 배열에 기록한 홉별 추론 시간(µs)을 순서대로 끝까지 읽은 뒤 반복한다. 장치 시계, 지터 시드와 장애 주입 시각은 시나리오를 따른다.

```sh
scenarios=native/stream/examples/audio_sim/scenarios
mkdir -p build/audio-sim
for trace in "$scenarios"/cpu-int8-*.us.json; do
  name=$(basename "$trace" .us.json)
  for buffer in 0 10; do
    cargo run --release --locked --manifest-path native/stream/Cargo.toml --example audio_sim -- \
      --scenario "$scenarios/irregular-day.json" --seconds 86400 --seed 2026 --buffer-ms "$buffer" \
      --inference-trace "$trace" > "build/audio-sim/$name-${buffer}ms.json"
  done
done
```

`cpu-int8-2t-bounded`와 `cpu-int8-3t-bounded`는 최신 CPU 설정에서 24초씩 3회 측정한 8,997홉 기록이다. `cpu-int8-2t-burst`는 연속 지연을 재현한 별도 4,497홉 기록이다. 기존 4,497홉 및 1,497홉 기록도 같은 품질 기준으로 실행한다. [전후 실측 및 지연 지표](../../../../TESTING.ko.md)

### DeepFilterNet3와 VoxLock을 함께 켠 실측 재생

저지연 DeepFilterNet3의 10 ms 블록 처리 시간과 CPU INT8 VoxLock의 8 ms 홉 처리 시간을 같은 실행에서 기록했다. 다음 명령은 두 작업자를 독립적으로 진행하면서 제품의 입력 큐와 출력 버퍼를 거쳐 가상 VAC 콜백까지 검증한다.

```sh
scenarios=native/stream/examples/audio_sim/scenarios
mkdir -p build/audio-sim
for threads in 2 3; do
  for buffer in 0 10; do
    cargo run --release --locked --manifest-path native/stream/Cargo.toml --example audio_sim -- \
      --scenario "$scenarios/irregular-day.json" --seconds 86400 --seed 2026 --buffer-ms "$buffer" \
      --pipeline-trace "$scenarios/df3-voxlock-${threads}t.json" > "build/audio-sim/dual-${threads}t-${buffer}ms.json"
  done
done
```

각 기록의 `denoise`와 `inference`는 초기 구간(`startup_us`)을 한 번 읽은 뒤 세 회차의 연속 실측 구간(`steady_us`)을 순서대로 반복한다. 전처리는 480샘플마다, 화자 분리는 출력 홉마다 하나를 소비한다. 장애 중에는 각 작업자가 실제로 시작할 때 기록이 진행된다.

`first_input_frames`와 `first_output_frames`는 필터 지연을 제외한 첫 출력에 필요한 입력량과 그 출력 길이다. `lookahead_frames`는 이후 384프레임 홉을 내보낼 때 추가로 필요한 입력량이다. 필터 재시작 시에는 `filter_delay_frames`를 다시 반영하고, 출력 시각에는 실시간 엔진과 같은 `fir_delay_frames`를 적용한다. 이 값들의 단위는 모두 48 kHz 입력 프레임이다. 실제 두 모델에서 첫 출력 552프레임과 두 번째 출력 384프레임은 각각 985번째, 1,366번째 입력 샘플에서 준비됐다. [측정 조건과 결과](../../../../TESTING.ko.md)

## 시나리오 편집하기

모든 필드는 선택 사항이다. [장치·추론 중단 예시](scenarios/interruptions.json)와 [클럭 변화 예시](scenarios/clock.json)를 복사해 조정한다.

| JSON 필드 | 의미 |
|---|---|
| `seconds`, `seed` | 가상 실행 시간 1~86,400초와 난수 시드. CLI 값이 우선한다. |
| `gpu`, `buffer_ms` | DirectML 또는 CPU의 관리 모드 정책과 추가 버퍼 0~60 ms. 모델은 8 ms 홉 단위로 진행한다. |
| `chunk_ms`, `fixed_buffer` | 8·16·24·32·40·48 ms 청크와 고정 버퍼 사용 여부. 실시간 엔진과 같이 8 ms 청크에서 적응형 버퍼를 사용할 수 있다. |
| `quality` | 허용 손실·재생 부족 프레임 수, 최대 입력→콜백 지연(ms), 최소 재생 비율. [10분 지터 예시](scenarios/jitter.json) 참고. |
| `packet_frames`, `output_period` | 입력에서 순환할 패킷 크기 목록(각 1~4,800프레임), VAC 요청 크기(48~480프레임). |
| `capture_jitter_us`, `output_jitter_us` | 각 콜백에 더할 무작위 지연의 상한, 최대 30,000 µs. 같은 장치의 콜백 순서를 보존한다. |
| `inference_us`, `denoise_us` | 8 ms 추론 홉별 균등 분포의 [최소, 최대] 시간과 480프레임 전처리 작업 시간(µs). |
| `inference_trace_us` | 양의 정수로 된 홉별 추론 시간 배열(µs). 지정하면 `inference_us` 대신 사용한다. CLI의 `--inference-trace`와 `--buffer-ms`로 기록과 버퍼를 바꿀 수 있다. |
| `pipeline_trace` | 두 모델을 함께 켠 전처리·화자 분리 시간과 출력 준비에 필요한 프레임 수. `--pipeline-trace`로 측정 파일을 지정하며, 홉 전용 기록과는 하나만 선택한다. |
| `output_ppm`, `clock_changes` | 마이크에 대한 VAC 속도 차이(±500 ppm). 목록에 변경 시각 `at_ms`와 새 `ppm`을 시간순으로 지정한다. |
| `quiet_ms_per_second` | 매 초 시작 부분의 실제 입력 무음 길이(0~1,000 ms). |
| `faults` | 각 항목에 `stage`, `at_ms`, `duration_ms`를 지정한다. 단계는 `microphone`, `denoise`, `inference`, `output`, `ipc_drop`, `ipc_delay` 중 하나다. 서로 다른 단계의 장애를 겹칠 수 있다. |

## 결과 읽기

- 매 VAC 콜백에서 PCM을 독립적으로 보관한 게시 데이터와 대조한다. 테스트는 샘플 중복·순서 역전, 공백의 비영(非零) 샘플, 게시한 프레임과 재생·폐기·잔여 프레임 합계의 불일치가 발생하면 실패한다.
- `verified_frames`는 게시 데이터와 일치한 재생 프레임 수다. `render.starved`는 재생 부족으로 채운 프레임, `render.stale`은 만료되어 폐기한 프레임, `retained_frames`는 종료 시 큐에 남은 프레임이다. 장치 정지로 콜백 요청 자체가 생략된 양은 `missed_output_frames`에 따로 기록한다.
- `first_post_fault_audio_ms`는 각 장애 종료 후 그 시점 이후에 수집한 PCM이 VAC 콜백에 처음 도달하기까지 걸린 가상 시간이다. 순서는 `faults`와 같고, IPC 장애 또는 종료까지 복구를 관측하지 못한 경우 값은 `null`이다.
- `minute_windows`의 큐 점유량은 매 분 시점의 프레임 수다. 재생 부족·만료량은 누적값, 최대 지연은 해당 분에 재생한 샘플의 입력 시각부터 VAC 콜백까지의 추정값이다. `terminal`이 설정되면 해당 정책이 실행을 끝낸 시각과 이유를 확인한다. `quality`가 있으면 조기 종료 또는 한도 초과 시 JSON을 쓴 뒤 실패 코드로 종료한다. 장애 관찰용 시나리오에서는 이 필드를 생략할 수 있다.
- `render.reserve_target`은 현재 목표 프레임 수, `reserve_held`는 초기 여유분을 초과해 삽입한 뒤 아직 회수하지 않은 패딩, `buffered_frames`는 누적 삽입량, `reserve_released`는 안정된 구간에서 추가 지연을 줄이기 위해 제거한 무음 프레임 수다.
- `unpublished_lost_frames`는 마이크 시간축 전체에서 이미 게시한 원본 프레임과 처리 중인 원본 프레임(`pending_source_frames`)을 뺀 값이다. 마지막 패킷의 누락도 포함한다. `lost_frames`는 여기에 만료 폐기와 부족 복구를 위해 줄인 무음을 더한다. `played_fraction`은 장치 정지로 생략된 요청을 포함한 전체 출력 프레임 중 실제 PCM을 재생한 비율이다.
- IPC 전송이 지연된 동안 상태와 진행 정보는 종류별로 최신 한 건씩 보관한다. `ipc_coalesced`는 새 값으로 교체한 건수다. IPC 기록에는 전송 시각과 전달 예정 시각을 나노초 단위로 저장한다. Python 재생 결과는 현행 watchdog이 처음 내린 판정이다. 입력한 장애의 원인과 비교해 오판을 재현할 수 있다.

Rust 시험은 1,464개 청크·버퍼·엔진 설정과 무작위 스케줄 96개를 검사한다. 별도의 자식 프로세스 시험은 OS stdout 파이프를 채운 동안 렌더링과 녹음 응답 순서를 검사한다. Python 생명주기 시험은 가짜 엔진 프로세스를 실제로 종료하고 교체한다. Windows 릴리스 시험에서는 실제 DF3·INT8 모델의 초기화 전후 파형을 대조한다. 드라이버 시각, 실제 DirectML 추론 시간, VAC 수신 지연과 음질은 Windows 실기기에서 측정한다.
