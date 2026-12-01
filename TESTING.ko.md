# Rust 엔진과 VAC 검증

Windows GUI의 실시간 분리, 파일 분리, Diagnostics.cmd 및 VAC 수신 측정은 동일한 `voxdesk-stream.exe`를 호출한다. Python은 GUI, 장치 선택, 모델 관리와 측정 파형 비교를 담당한다. 실시간 오디오, DeepFilterNet3, VoxLock 및 출력 큐는 Rust 프로세스에서 동작한다.

## Windows 11 실측

FIFINE USB, RTX 5070 Ti, 실제 VAC Lite Line 1. Fast 8 ms, 추가 버퍼 0, DF3 저지연, 선명도 끔, 출력 지연 요청 5 ms. 각 경로에 동일한 로컬 합성 단어 세 개를 네 번씩 주입하고 파일 분리 파형과 VAC 수신 파형을 대조했다. 기준 시각은 마이크 콜백의 도착 시각과 패킷 안 표식 위치로 추정했다. 마이크 ADC와 게임 내부 지연은 측정 범위 밖이다.

| 포터블 경로 | VAC 수신 p50 / p95 / p99 | 표식 | 앱 재생 부족 | 장치 언더런 | 오래된 출력 폐기 |
|---|---:|---:|---:|---:|---:|
| Rust CPU INT8 | 48.59 / 53.92 / 54.78 ms | 12/12 | 72샘플 | 0 | 0 |
| Rust DirectML FP16 | 47.55 / 53.50 / 53.53 ms | 12/12 | 72샘플 | 0 | 0 |

두 회차에서 입력 불연속은 0회였다. CPU / DirectML의 VoxLock 추론 p95는 4.97 / 4.37 ms였다. 이 표는 짧은 수신 시험 결과다. 기존 Python 파일 경로와 별도로 대조한 CPU INT8 파일 출력의 상대 RMS 오차는 표준 DF3 −56.94 dB, 저지연 DF3 −44.93 dB, 등록 음성 사전 입력을 사용하는 강력 프리셋 −31.77 dB, 191샘플 입력 −130.17 dB였다. 수치는 로컬 시험 파형에 해당한다.

포터블 Qt 시작 버튼에서 실제 마이크 → Rust DirectML → VAC 경로를 열고, 마이크 테스트에서 원본·분리 48,000샘플씩을 반환한 뒤 중지했다. 빈 설정 디렉터리와 로컬 모델이 설치된 설정 디렉터리에서 포터블 EXE 자체 진단을 각각 실행했다.

### DirectML 프레임 경계와 CPU 추론 스레드 비교 (2026-12-01)

Ryzen 7 7800X3D, RTX 5070 Ti, FIFINE 공유 WASAPI 입력 480프레임, VAC Lite WDM-KS 출력 240프레임에서 로컬 단어 세 개를 반복 주입했다. VoxLock 8 ms, 추가 버퍼 0, DF3 저지연, 선명도 끔이다. 수신 지연은 마이크 콜백의 표식 시각부터 실제 VAC 수신 콜백까지다. 집계 백분위는 유효 표식을 합산해 계산했고, 검출 수와 −30 dB 파형 오차 한도를 별도로 확인했다.

**DirectML.** 후보는 VoxLock 시작 창에 16 kHz 기준 0을 8샘플 먼저 넣고, 합성 시작에서 그 8샘플을 추가로 잘라 원래 신호 시각을 보존했다. 파일과 실시간 코드를 함께 바꿨다. 실제 입력 샘플은 모두 처리했다. 48 kHz DF3 프레임에서 추론을 시작할 수 있는 위치가 기존 22·118·214·310·406에서 후보 94·190·286·382·478로 바뀌었다. 22번째 샘플을 기다렸던 홉은 직전 프레임의 478번째에서 실행할 수 있었다. 40 ms 주기 전체에서 이론적인 DF3 프레임 끝까지의 평균 잔여 시간은 5.54 → 4.04 ms였다.

기준 → 후보 → 후보 → 기준, 회차당 12표식 비교에서 앱 출력까지의 표식 평균은 35.57 → 35.41 ms, VAC 수신 p95는 **53.04 → 59.07 ms**였다. 두 조건 모두 24/24를 검출했고 앱 출력 부족은 72 → 0샘플이었다. 정렬의 1.50 ms 개선은 그대로 수신 지연 감소로 이어지지 않았다.

후보 → 기준 순서로 한 쌍을 더 실행했다. 세 회차씩 합치면 앱 출력까지의 평균은 36.28 → 34.73 ms, VAC 수신 p50/p95는 49.72/53.07 → 52.29/58.93 ms였다. 양쪽 모두 36/36 검출, 파일 기준 파형 오차 한도 초과 0개였다. 세 회차 합산 앱 출력 부족은 기존 144샘플, 후보 0샘플이었다.

두 로컬 등록 음성과 각각의 짧은 단어 세 개로 DirectML 파일 분리도 비교했다. 앞의 무음을 줄이고 비슷한 RMS로 맞춘 단독 발화에서 기존 대비 첫 80 ms 출력 레벨 변화는 한 단어에서 +6.56 dB였다. 동시 발화에서는 두 참조 중 어느 화자를 선택했는지에 따라 목표 화자 SI-SDR이 −9.55 → −9.45 dB와 3.70 → 3.74 dB였다. 이 표본에서 동시 발화 분리가 일관되게 나빠졌다고 볼 수는 없지만 시작 파형이 동일하지는 않았다. 두 사람의 목소리 유사도나 청취 명료도는 이 수치로 평가하지 않았다. 기본 프레임 위치를 유지했다.

**CPU INT8.** ORT 스레드 수만 바꿔 각 조건을 두 번씩 교차 측정했다. 중간 부하는 로컬 연산 스레드 8개가 각 12 ms 연산·8 ms 휴식하는 조건이다. 양쪽 모두 Windows 추론 호출 스레드의 스케줄러 카운터를 같은 방식으로 읽었다.

| CPU 조건 | 추론 p95 / p99 (ms) | 8 ms 초과 홉 | VAC 수신 p95 (ms) | 검출 | 파형 한도 초과 | 앱 부족 (샘플) |
|---|---:|---:|---:|---:|---:|---:|
| 평상시 · 2스레드 | 4.92 / 5.36 | 0/5816 | 56.68 | 24/24 | 1 | 72 |
| 평상시 · 1스레드 | 6.19 / 6.77 | 9/5816 | 59.63 | 24/24 | 0 | 0 |
| 중간 부하 · 2스레드 | 5.37 / 5.86 | 0/5816 | 59.24 | 23/24 | 0 | 72 |
| 중간 부하 · 1스레드 | 6.98 / 7.65 | 21/5816 | 59.60 | 23/24 | 1 | 384 |
| 높은 부하 · 2스레드 | 6.09 / 6.59 | 4/4486 | 56.73 | 18/18 | 1 | 240 |
| 높은 부하 · 1스레드 | 7.75 / 8.28 | 111/4486 | 62.45 | 17/18 | 0 | 288 |

평상시 1스레드의 느린 홉 9개에는 문맥 전환이 없었다. 중간 부하에서는 느린 홉 21개 중 7개에 문맥 전환이 기록됐다. ORT 호출 스레드의 사이클 수와 경과 시간을 각각 기록했다. 문맥 전환 횟수만으로 대기 시간을 복원하거나, 다른 ORT 작업 스레드의 중단 시간을 판별할 수는 없다. 같은 CPU INT8 파일 입력 1,117,440샘플에서 1·2스레드 출력의 상대 RMS 차이는 −71.51 dB였다.

높은 부하는 같은 PC에서 로컬 연산 스레드 16개를 각각 16 ms 연산·4 ms 휴식시켰다. 2스레드 추론의 8 ms 초과 4홉 모두 호출 스레드의 문맥 전환은 0회였다. 반면 실제 렌더 공백을 일으킨 세 홉의 추론은 5.91~6.59 ms였고, VAC 요청보다 큐 게시가 0.07~1.33 ms 늦었다. 1스레드는 8 ms 초과 111홉 중 21홉에서 문맥 전환이 있었다. 이 교차 시험들의 입력 불연속·장치 언더런·오래된 출력 폐기·VAC 수신기 경고는 모두 0이었다. 별도로 스케줄러 카운터를 끄고 평상시 9표식씩 검사한 대조에서는 2·1스레드 추론 p95가 4.78·6.04 ms, VAC 수신 p95가 59.11·58.94 ms였다. 짧은 수신 시험의 시작 위상에 따라 순위가 바뀔 수 있다. CPU 기본값은 2스레드다.

이 실험의 로컬 진단 빌드에서 `--stage-timing`과 `--threads 1` 또는 `--threads 2`를 사용했다. 해당 빌드에서 `--thread-scheduling`을 추가하면 Windows가 추론 호출 전후에 센 문맥 전환 횟수, 실행 사이클, 대기 사유 비트맵을 같은 홉에 기록한다. `dispatch_summary`는 8 ms 이내·초과를 구분한다. `frame_phases`에는 DF3 프레임 내 입력 위치별 홉 수·추론 백분위와, 연속한 모델 샘플 사이에 생긴 렌더 공백의 부족량·게시 시각이 들어간다. 스케줄러 계측은 진단에서 명시적으로 켠 경우만 수행한다. [Windows 스레드 프로파일링](https://learn.microsoft.com/en-us/windows/win32/api/winbase/nf-winbase-enablethreadprofiling) · [카운터 필드 정의](https://learn.microsoft.com/en-us/windows/win32/api/winnt/ns-winnt-performance_data)

### 출력 큐와 짧은 무음 구간의 재생 지연 (2026-12-01)

기존 10.40 ms는 이전 GUI 엔진의 DirectML 한 회차에서 얻은 평균이다. 현재 Rust 측정기의 `--stage-timing`은 각 출력 콜백에 실제로 복사한 구간을 생성 샘플 번호와 연결한다. 파일·렌더·VAC 수신 파형을 같은 표식으로 대응시킨 뒤, `render_queue`에 홉 등록부터 다음 콜백까지와 해당 샘플을 전달한 후속 콜백까지의 대기를 나누어 기록한다. `offset_in_hop`은 해당 샘플이 출력 홉 안에서 차지하는 위치다. 삽입된 무음이나 대응에 실패한 표식은 이 통계에서 제외한다. `matched`와 전체 검출 수도 함께 확인한다.

추가 버퍼 0의 Fast 경로에서 짧은 공급 부족이 생기면 장치는 그 자리를 0으로 채운다. 작업 스레드가 따라잡은 뒤 **같은 연속 무음**을 또 재생하면 다음 단어가 밀린다. 수정본은 이미 보낸 0의 개수 안에서, 뒤이어 받은 모델 홉 전체가 정확히 0이고 현재 콜백을 채우고도 후속 홉이 대기할 때만 중복을 해소한다. 신호가 한 샘플이라도 있는 홉을 만나면 잔여 보정량을 취소한다. 장치 언더런, 오래된 출력 폐기, 20 ms 이상 연속 공급 중단은 이 보정 대상에서 제외한다. `render.starved`는 장치에 처음 무음을 채운 원래 부족량을, `render.matched_silence`는 그중 뒤에서 정확히 일치시킨 샘플 수를 각각 기록한다.

Windows 11, FIFINE 공유 입력 480프레임, DirectML FP16, 저지연 DF3, 8 ms VoxLock, 추가 버퍼 0, VAC WDM-KS 출력 240프레임에서 시험했다. **재현 빌드에서만** 48 kHz 입력 40,800샘플 시점(첫 단어 전 무음)에 분리 스레드를 한 번 22 ms 재웠다. 기준 → 수정 → 수정 → 기준 순서로 로컬 합성 단어 세 개를 회차당 네 번 주입했다. 아래 수신 백분위는 두 회차의 개별 표식을 합산한 값이다.

| 무음 중 22 ms 정체 | 홉 등록 → 렌더 평균 | VAC 수신 p50 / p95 / p99 | 검출 | 최초 부족 / 일치한 무음 (두 회차 합산) |
|---|---:|---:|---:|---:|
| 보정 끔 | 26.91 ms | 68.24 / 71.60 / 72.06 ms | 24/24 | 1,632 / 0샘플 |
| 보정 켬 | 11.93 ms | 51.65 / 54.28 / 54.73 ms | 24/24 | 1,488 / 1,320샘플 |

네 회차 모두 파형 오차 한도를 넘은 표식, 입력 불연속, 출력 장치 언더런, 오래된 샘플 폐기는 0이었다. 최종 코드에 같은 정체를 주입해 별도로 확인한 회차는 12/12, 수신 p95 56.32 ms, 큐 대기 평균 11.70 ms였다.

정체를 주입하지 않은 포터블의 동일 경로에서는 DirectML과 CPU 모두 18개 중 17개를 검출했다. 유효 표식의 수신 p95는 각각 55.69 / 59.21 ms, 큐 대기 평균은 10.09 / 10.47 ms였다. 두 경우 모두 보정량은 0이었다. 누락된 표식은 이미 앱 렌더 파형에서 달라졌고 VAC 수신은 그 렌더 파형과 상관 1.0이었다. 해당 DirectML 단어 안에서 72샘플(1.5 ms), CPU 단어 안에서는 72샘플 공급 부족이 확인됐다. 이 변경은 발화 중 부족한 샘플을 복원하지 않는다. 고정 시드 연속 배경 잡음을 더한 DirectML 대조는 기준·수정 각 12/12, 수신 p95 57.53 / 58.20 ms였고 양쪽 모두 공급 부족·보정량이 0이었다.

출력 주기를 240에서 216프레임으로 줄인 두 회차는 34/36 검출로, 240프레임의 36/36보다 누락이 늘었다. WDM-KS에 3패킷×144프레임 또는 4패킷×120프레임을 요청한 시험도 각각 8/9, 0/9 검출이었다. 콜백에서 최대 0.75 ms 동안 늦은 출력을 기다린 실험은 35/36을 검출했다. 배포 출력은 기존 Fast 240프레임을 사용한다.

이미 발화 일부를 채운 콜백에서만 최대 1.5 ms 기다리는 후보도 시험했다. 일반 DirectML 한 회차에서 17번 모두 늦은 홉을 받아 18/18을 검출했다. 다른 DirectML 회차와 CPU 회차에서는 대기가 한 번도 작동하지 않았다. 게시 직전에 6홉마다 2.4 ms의 지연을 주입한 교차 시험에서는 대기 후보의 한 회차가 9/9를 검출했지만 한 단어의 파형 오차가 −7.45 dB로 기준(−30 dB)을 넘었다. 실제 음성이 늦는 경우의 품질을 보장하지 못해 이 콜백 대기는 채택하지 않았다.

### FIFINE 공유·독점 입력 비교 실험과 PortAudio의 22 ms

**2026-12-01 결정.** 마이크 독점 입력은 사용자 설정, 진단 CLI, Rust 캡처 경로에서 제거했다. FIFINE의 패킷 주기를 10 ms에서 3 ms로 줄였지만, 같은 표식을 사용한 두 회차에서 CPU와 DirectML 모두 VAC 수신 p95의 개선 방향이 뒤바뀌었다. 아래 표는 제거 전 측정값이다. 당시 코드는 [실험 커밋 cc33b51](https://github.com/8954sood/VoxDesk/commit/cc33b51c1dd7ead4b554c3fe030d11ff6c00f453)에 보존했다.

같은 마이크를 별도 PortAudio WASAPI 공유 입력으로 열었다. 48 kHz, 호스트 선택 블록 크기(0)에서 지연을 3 ms, 5 ms, 10 ms 또는 장치의 low 값으로 요청해도 보고값은 모두 22 ms였다. 실제 콜백은 480프레임씩 도착했고 회차별 콜백 간격 중앙값은 9.88~10.13 ms였다. 현재 앱은 마이크를 네이티브 이벤트 방식 WASAPI로 열고 VAC 출력에는 PortAudio WDM-KS를 사용한다. WASAPI 재생 전용 폴링은 이 경로에서 실행되지 않는다. 이 PC의 PortAudio에는 ASIO 호스트가 등록돼 있지 않았다.

FIFINE에서 같은 로컬 합성 단어 세 개를 여덟 번씩 주입했다. 48 kHz, 저지연 DF3, 8 ms VoxLock, 추가 버퍼 0, 선명도 끔, VAC WDM-KS 출력 요청 240프레임, 동일한 VAC Line 1 공유 수신기를 사용했다. 공유 입력은 480프레임(10 ms), 독점은 24비트 PCM 144프레임(3 ms)으로 열렸다.

| 엔진 · 마이크 | 콜백 기준 VAC 수신 p50 / p95 / p99 (ms) | 장치 시각 기준 수신 p95 (ms) | 검출 | 앱 재생 부족 |
|---|---:|---:|---:|---:|
| CPU INT8 · 공유 | 47.00 / 52.14 / 54.21 | 61.36 | 24/24 | 72샘플 |
| CPU INT8 · 독점 | 56.06 / 59.58 / 59.88 | 56.59 | 24/24 | 0샘플 |
| DirectML FP16 · 공유 | 52.49 / 58.60 / 59.12 | 67.78 | 24/24 | 72샘플 |
| DirectML FP16 · 독점 | 52.77 / 58.28 / 59.28 | 55.28 | 24/24 | 72샘플 |

네 회차 모두 입력 불연속, 출력 장치 언더런, 오래된 출력 폐기, 수신기 상태 경고가 0이었다. 파일 분리 파형 대비 최악 상대 RMS 오차는 −73.42 dB였다. 출력 부족 72샘플은 회차당 누적 1.5 ms다. 콜백 기준 p95는 별도 18표식 회차에서 CPU 공유 61.02 / 독점 54.81 ms, DirectML 공유 52.44 / 독점 54.81 ms였다. 전체 수신 지연 개선이 반복되지 않아 독점 입력 실험을 종료했다. 현재 배포 엔진은 공유 입력만 사용한다.

콜백 기준 시각은 도착 시각에서 패킷 길이를 빼고 패킷 내 표식 위치를 더한다. 장치 시각 기준은 같은 표식에 대해 WASAPI가 제공한 첫 프레임의 유효 QPC를 사용한다. 드라이버가 보고한 첫 프레임에서 앱 도착까지의 중앙값은 공유 약 19.2 ms, 독점 약 0.006 ms였다. 모드에 따라 타임스탬프의 위치가 다를 수 있어 장치 기준 차이를 실제 마이크 ADC의 개선량으로 환산할 수 없다. [WASAPI 캡처 패킷 시각](https://learn.microsoft.com/en-us/windows/win32/api/audioclient/nf-audioclient-iaudiocaptureclient-getbuffer)

DirectML 독점 입력에서 DF3 연산 p95는 1.21 ms, VoxLock은 4.43 ms였다. 파형 표식 기준 앱 입력에서 출력 콜백까지의 p95는 41.45 ms, 출력 콜백에서 VAC 수신까지는 18.38 ms였다. 구간별 백분위는 서로 다른 표식에서 발생할 수 있다. VAC WDM-KS 출력을 96·120프레임으로 줄인 실험은 각각 0/12 검출, 144프레임은 9/12 검출에 검출분 모두 파형 오차 한도(−30 dB)를 넘었다. VAC 수신기에 96프레임의 공유 주기를 별도로 요청한 DirectML 실험도 p95 51.96 → 52.26 ms였다. 배포 기본 출력은 240프레임(Fast)이다.

VAC 재생 장치 자체도 이벤트 방식 WASAPI 독점 출력으로 시험했다. 240프레임에서는 9/9 검출, p95 54.99 ms였다. 192프레임으로 줄이면 9개 중 5개가 파형 오차 한도를 넘었고, 144프레임에서는 7/9만 검출되며 7개 모두 한도를 넘었다.

이 실험을 재현하려면 별도 작업 트리에서 `cc33b51`의 Rust 엔진과 측정 스크립트를 함께 빌드·사용한다. 아래 수신 명령에서 `--repeat 8`로 공유 입력을 측정한 다음, 같은 명령에 `--exclusive-input`을 추가한다. 이 옵션은 해당 실험 버전에서만 제공한다.

제거 후 새 포터블에서 같은 장치로 단어 세 개를 두 번씩 주입했다. 공유 입력은 두 엔진 모두 480프레임이었다. CPU INT8의 VAC 수신 p95는 54.82 ms, DirectML FP16은 53.04 ms였고 각각 6/6을 검출했다. 입력 불연속, 출력 장치 언더런, 오래된 출력 폐기는 모두 0이었다. 앱 재생 부족은 CPU 0샘플, DirectML 72샘플이었다. 이 짧은 시험은 공유 경로의 동작 확인에 사용했다.

## 재현 명령

소스에서는 Windows용 Rust 및 Python 의존성을 준비한 뒤 아래 명령으로 실행한다. 파일 및 실기기 검사는 해당 모델 설치 후 진행한다.

```powershell
python -m pip install -r requirements-dev.txt
python scripts/build_deepfilter.py
python scripts/build_native_stream.py --out voxdesk
cargo test --locked --manifest-path native/stream/Cargo.toml
python -m pytest -q
python -m voxdesk.native_vac --list
python scripts/measure_native_vac.py --microphone $mic --output $vacOut --reader $vacIn --reference ref.wav --speech one.wav --speech two.wav --speech three.wav --engine gpu --period 240 --repeat 4 --stage-timing
```

위 명령의 `--repeat 8`은 공유 입력 표식 24개를 측정한다. CPU 대조에는 `--engine cpu`를 사용한다. JSON의 `receiving_ms`는 콜백 기준, `device_qpc_to_reader_ms`는 마이크 장치 시각 기준이다.

포터블에서는 `runtime/python.exe`와 `app/measure_native_vac.py`를 사용한다. 장치 번호는 위 목록에서 선택한다. `--stage-timing`은 합성 입력의 프레임별 DF3, 작업 스레드 대기, VoxLock, 합성·상향 FIR, 출력 큐 등록 시간과 콜백 타임스탬프를 JSON에 기록한다.

## 이전 버전 측정 기록

아래 내용은 각 측정 당시 커밋과 실행 도구를 기준으로 한다. Python 실시간 계측기의 마지막 버전은 [0d0cb26](https://github.com/8954sood/VoxDesk/tree/0d0cb2683e3f6efa24990b1be53c33f562df420a)이다.

## 실시간 단계별 실측 · 2026-12-01

로컬 main `5004d43`, Windows 11 · FIFINE USB · RTX 5070 Ti · VAC Lite Line 1. DF3 저지연과 VoxLock 8 ms, 추가 버퍼 0, 선명도 끔, CPU INT8 2스레드 / DirectML FP16 1스레드. 동일한 로컬 합성 단어 세 개를 8번씩 반복해 회차당 44.56초를 검사했다. GUI 엔진은 합성 파형을 주입하는 기존 실기기 측정기로 실행했다. 평상시 처리 설정에는 변경이 없다.

### 같은 표식의 시간을 분해한 결과

단위는 ms이며 각 칸은 해당 항목의 평균 / p95다. 각 단계의 평균은 합산할 수 있다. 전체 p95는 각 표식의 전체 시간을 먼저 계산해 구했다.

| GUI 엔진의 단계 | CPU INT8 2회차 | DirectML FP16 2회차 |
|---|---:|---:|
| 입출력 FIR의 합산 군지연 | 1.29 / 1.29 | 1.29 / 1.29 |
| 해당 VoxLock 출력 홉 끝까지의 잔여 | 3.88 / 5.54 | 3.88 / 5.54 |
| VoxLock 홉 끝 이후 필요한 오른쪽 문맥 | 4.50 / 4.50 | 4.50 / 4.50 |
| DF3 합성 후 남은 모델 지연 | 4.50 / 4.50 | 4.50 / 4.50 |
| VoxLock 필요 지점 → DF3 프레임 경계 | 2.83 / 5.50 | 2.83 / 5.50 |
| 입력 패킷 묶음 및 콜백 시계 잔차 | -0.10 / 1.31 | -0.14 / 1.54 |
| 마이크 콜백 → 입력 큐에서 꺼냄 | 0.08 / 0.11 | 0.06 / 0.07 |
| DF3 처리 호출 | 1.34 / 1.51 | 1.09 / 1.32 |
| 하향 FIR 및 ORT 호출 준비 | 0.04 / 0.05 | 0.03 / 0.04 |
| 같은 10 ms 입력에서 먼저 실행한 다른 홉 | 3.16 / 5.15 | 2.76 / 4.38 |
| 현재 홉의 VoxLock 추론 | 4.47 / 5.02 | 4.10 / 4.40 |
| 합성 함수 | 0.01 / 0.01 | 0.01 / 0.01 |
| 합성 전후 호출·상향 FIR·출력 큐 등록 | 0.05 / 0.06 | 0.05 / 0.06 |
| 큐 등록 → 다음 출력 콜백 기회 | 2.86 / 5.72 | 2.66 / 5.16 |
| 앞선 출력 샘플을 재생하는 후속 콜백 대기 | 9.77 / 15.66 | 7.74 / 11.06 |
| **입력 샘플 → 실제 출력 콜백** | 38.68 / 41.00 | 35.37 / 36.70 |

480/48k와 128/16k의 홉 위상이 40 ms마다 반복된다. 모든 정상 홉의 프레임 끝을 추적했을 때 10→8 ms 정렬 대기는 1.5, 3.5, 5.5, 7.5, 9.5 ms였다. 세 단어의 표식이 고정되어 표식 평균과 모든 홉의 평균에는 차이가 생긴다. DF3 잔여 지연은 (480−264)/48, VoxLock의 홉 끝 이후 문맥은 (512−312−128)/16이다. FIR은 31샘플씩 두 번이다. 이 세 값은 실제 설정·프레임 인덱스에서 산출한 신호 지연이다. 함수 실행 시간은 호스트 단조 시계로 측정했다.

DirectML 2회차에서 원래 표식 샘플부터 그 샘플이 들어 있는 첫 마이크 콜백까지 평균 3.67 ms, 그 콜백부터 처리에 필요한 마지막 입력 콜백까지 13.19 ms였다. 이는 위 표의 입력 수집 부분을 콜백 기준으로 다시 나눈 값이다. 출력 큐 등록 시 평균 296샘플이 이미 앞에 있었으며 표식은 새 출력 홉 안에서 평균 198샘플 위치에 있었다. 이 때문에 콜백 한 주기만 줄여서는 큐 대기가 전부 없어지지 않는다.

### 반복 시험과 계측 대조

| 경로 | 출력 콜백 평균 / p95 (ms) | VAC 수신 p50 / p95 (ms) | 검출 | 재생 부족 샘플 | 오래된 출력 폐기 |
|---|---:|---:|---:|---:|---:|
| GUI gpu-1 | 37.05 / 38.84 | 50.22 / 55.46 | 24/24 | 216 | 0 |
| GUI gpu-2 | 35.37 / 36.70 | 49.96 / 52.82 | 23/24 | 202 | 0 |
| GUI gpu-control | 35.04 / 37.37 | 49.22 / 54.67 | 24/24 | 378 | 0 |
| GUI cpu-1 | 38.80 / 41.52 | 50.92 / 56.90 | 24/24 | 209 | 0 |
| GUI cpu-2 | 38.68 / 41.00 | 51.29 / 53.37 | 23/24 | 208 | 0 |
| GUI cpu-control | 41.13 / 74.17 | 52.70 / 86.81 | 23/24 | 4540 | 2019 |
| Rust gpu | 35.87 / 37.69 | 47.16 / 51.08 | 24/24 | 72 | 0 |
| Rust cpu | 39.80 / 41.10 | 55.33 / 58.30 | 24/24 | 72 | 0 |
| Rust control | 36.34 / 37.91 | 47.84 / 53.46 | 24/24 | 72 | 0 |

control은 세부 타이밍 훅을 끄고 기존 파형 상관 측정만 한 회차다. GUI 계측 회차의 내부 열은 샘플 인덱스로 추적한 24개 표식 전체이고, 대조 회차와 Rust 내부 열은 양쪽에서 파형 매칭이 성공한 표식 기준이다. 유효 수신 파형의 상관 문턱은 0.85다. 회차별 시작 위상과 부하의 영향을 포함하며 한 회차 차이를 계측 오버헤드로 환산할 수 없다.

- Rust gpu의 대응 표식 24개 평균은 DF3 1.02 ms, 현재 홉 ORT 4.07 ms, 합성+상향 FIR 0.004 ms, 출력 링 등록→렌더 11.18 ms였다.
- Rust cpu의 대응 표식 24개 평균은 DF3 1.36 ms, 현재 홉 ORT 4.54 ms, 합성+상향 FIR 0.003 ms, 출력 링 등록→렌더 13.89 ms였다.

DirectML GUI 두 회차에서 샘플 인덱스 추적과 독립적인 출력 파형 상관 측정의 평균 차이는 각각 −0.041 ms였다(대응 표식 24개, 23개). 두 회차 모두 입력 폐기와 장치 출력 언더런은 0회였다. 분리 샘플이 모자란 출력 콜백은 각각 2회, 4회였다.

PortAudio 입력 스트림에 3, 5, 10 ms와 low를 요청해 각각 2.1초간 검사했다. 모두 보고값 22.0 ms, 콜백당 480샘플이었다. 샘플 시작 시각은 마이크 콜백 도착에서 패킷 길이를 빼고 표식 오프셋을 더해 추정한다. 마이크의 음향 입력·ADC·USB 경로와 통화 앱 내부 지연은 이 방식으로 측정할 수 없다. 22 ms는 표의 어느 합계에도 추가하지 않았다. [PortAudio 스트림 정보](https://portaudio.com/docs/v19-doxydocs/structPaStreamInfo.html)

재현은 기존 측정 명령에 `--stage-timing --trace-render`를 추가한다. 아래 장치 번호는 이 PC의 측정 당시 값이다. `$models`는 설치된 VoxLock ONNX 모델 디렉터리다.

```powershell
python scripts/measure_cable.py --models $models --microphone 32 --output 48 --reader 31 --reference reference.wav --speech one.wav --speech two.wav --speech three.wav --engine gpu --precision fp16 --threads 1 --chunk-ms 8 --noise-model low_latency --low-latency --repeat 8 --trace-render --stage-timing
```

## Rust 네이티브 엔진과 VAC 실수신 · 2026-12-01

기준 소스는 main `a56686e`다. Windows 11, Ryzen 7 7800X3D, RTX 5070 Ti, FIFINE USB 마이크, VAC Lite Line 1에서 측정했다. 지원 가상 장치는 VAC 한 종이다. 이 절 아래의 이전 버전 실험은 당시 환경의 기록이다.

### 실수신 지연 및 손실

| 경로 | 수신 p50 / p95 / p99 (ms) | 검출 | 재생 부족 (샘플) | 오래된 출력 (샘플) | 장치 언더런 | 검출 중 파형 오차 −30 dB 초과 |
|---|---:|---:|---:|---:|---:|---:|
| main · CPU INT8 | 54.19 / 59.42 / 60.95 | 24/24 | 334 | 0 | 0 | 2/24 |
| Rust · CPU INT8 | 50.41 / 55.74 / 55.96 | 24/24 | 72 | 0 | 0 | 0/24 |
| main · DirectML FP16 | 53.95 / 56.56 / 56.91 | 24/24 | 72 | 0 | 0 | 1/24 |
| Rust · DirectML FP16 · 배포 ZIP | 48.70 / 53.65 / 54.95 | 24/24 | 72 | 0 | 0 | 0/24 |
| 이전 main 기록 · GPU 부하 | 51.53 / 57.07 / 58.74 | 338/345 | 2,514 | 0 | 0 | 36/338 |
| Rust 중간판 · 192프레임 · GPU 부하 | 54.91 / 99.48 / 101.66 | 344/345 | 43,416 | 40,512 | 0 | 61/344 |
| Rust 최종 · 240프레임 · GPU 부하 | 51.99 / 57.20 / 58.38 | 345/345 | 792 | 0 | 0 | 1/345 |
| 150 ms 정지 주입 2회 · 복구 전 | 101.75 / 105.01 / 106.02 | 23/24 | 19,512 | 17,040 | 0 | 0/23 |
| 150 ms 정지 주입 2회 · 복구 후 | 50.22 / 55.52 / 56.76 | 23/24 | 13,752 | 0 | 0 | 0/23 |

마이크의 실제 WASAPI 콜백에 같은 로컬 한국어 합성 음성을 주입했다. 입력 샘플 시각은 콜백 도착 시각과 패킷 길이로 추정했다. 종점은 VAC 일반 WASAPI 수신 콜백이다. 마이크 ADC, 실제 발화, 게임의 음성 코덱 및 네트워크 지연은 이 수치에 포함되지 않는다. 무음 참조를 별도로 처리하고, 파일 기준 상관 0.85 이상을 검출로 집계했다. 마지막 열은 수신 파형과 정렬된 파일 기준의 상대 RMS 오차다. 재생 부족에는 출력 시작 전 준비 시간과 EOF 이후의 드레인을 포함하지 않는다.

### 경로 및 재현

Rust가 WASAPI 캡처, 별도 DeepFilterNet3·VoxLock 작업 스레드, 48↔16 kHz FIR, 고정 프레임 합성 및 WDM-KS 출력을 실행한다. 입력 SPSC 두 개의 합계 상한은 10 ms 블록 24개다. 출력에 선행 버퍼를 채우는 단계는 없다. I/O 바인딩으로 두 세트의 recurrent state를 번갈아 사용하고 DirectML에서는 이 상태를 GPU에 유지한다. RTX DXGI 어댑터 0의 LUID는 `00000000_0000d8c7`이며 시험 프로세스의 Windows GPU 엔진 LUID와 일치했다.

첫 직렬 네이티브 시험은 게임과 GPU 연산 부하를 건 뒤 약 292초에 입력 링이 가득 차 종료됐다. 중간 병렬 경로의 613.8초 시험은 완주했지만 200 ms 추론 정지 뒤 입력→재생 지연이 크게 늘어난 상태가 지속됐다. 192프레임에서는 렌더 파형이 기준과 일치해도 VAC 수신 파형이 달라지는 구간이 있었다. 최종 송출 경로는 240프레임이다.

복구는 연속으로 20 ms 이상 재생이 굶은 뒤에만 동작한다. 뒤에 재생할 출력이 있고 −100 dBFS 이하의 분리 결과가 60 ms 이상 이어질 때에만 이미 삽입한 무음 시간 이내에서 조용한 구간을 줄인다. 줄인 샘플은 `recovered_quiet`에 기록한다. 오래되어 버린 샘플 및 장치 언더런은 독립 카운터다. 지속 부하 및 정지 주입 결과를 구분해 판단한다.

일반 GUI의 실시간 경로는 기존 엔진을 사용한다. Rust 경로는 같은 포터블에 포함된 `python -m voxdesk.native_vac`로 선택한다. 장치와 프로필 사용법은 README의 Rust 실시간 엔진 절을 참고한다.

최종 부하 시험의 60초 구간 최대 수신 p95는 58.28 ms였다. 추론 p50/p95/p99는 4.39 / 4.88 / 5.17 ms, 입력 불연속 0회, 조용한 구간 회복 0샘플이었다. 생성 29,461,800샘플과 재생 29,461,800샘플을 별도로 집계했다.

실제 10분 최종 시험의 최대 추론은 7.11 ms였고 `recovered_quiet`는 0이었다. 150 ms 정지 시험은 같은 소스에서 만든 두 진단용 바이너리로 5초와 19초에 추론 작업 스레드를 멈췄다. 복구 후 조용한 출력 13,584샘플(283.0 ms)을 줄였고, 오래된 출력 폐기는 17,040→0샘플이었다. 유효 표식 수는 두 회차 모두 23/24였다. 정지 주입 코드는 포터블에 포함하지 않았다.

### 파형과 자원

최종 240프레임 GPU 짧은 시험에서 입력→렌더/렌더→수신 p95는 각각 39.58/16.31 ms였다. 같은 날 main에서 각각 40.70/18.71 ms였다. 이 값은 각 단계의 별도 분위수다. 전체 수신 p95 목표 35~40 ms는 달성하지 못했다.

최종 613.8초 시험의 마이크→DF 및 DF→VoxLock 링 최대 점유는 각각 1/1블록이었다. 링 가득 참은 오류로 종료되며, 완주 시 조용히 입력을 폐기하는 경로가 없다. RTX에서 약 600초의 CUDA 경쟁 연산과 오디오를 끈 vkQuake 데모를 함께 실행했다. 계측 중 네이티브 프로세스는 평균 CPU 0.34코어, RSS 중앙값 631 MiB, 프로세스 최고 RSS 688 MiB를 사용했다. GPU 엔진 사용률 47.5~47.9%는 PID 표본이다. 이 메모리 값에는 10분짜리 합성 입력과 렌더 추적 메모리가 포함된다. Python 기준 프로세스에는 수신기와 참조 파형도 포함돼 두 RSS로 앱 메모리 절감률을 계산할 수 없다.

CPU INT8과 GPU FP16 각각 선명도 끔/05에서 등록 음성, 타 화자, 박수, 음성+박수, 겹말, 유사 음색 합성 조건과 짧은 콜을 파일 기준과 대조했다. 실제 FIR의 왕복 군지연만 정렬했다. 박수 억제량은 39.59~39.64 dB였고, 시험 구간의 기준 대비 RMS 변화 최대치는 0.0122 dB였다. 파형 최대 절대 오차는 CPU 0.002479, GPU 0.00000146였다. 짧은 콜은 첫 50 ms도 별도로 비교했다.

| 같은 크기로 섞은 LibriSpeech 두 남성 | 기준 목표/타 화자 투영비 | Rust 투영비 |
|---|---:|---:|
| pair-cpu-a | +5.28 dB | +5.26 dB |
| pair-cpu-b | -4.67 dB | -4.65 dB |
| pair-gpu-a | +5.33 dB | +5.33 dB |
| pair-gpu-b | -4.58 dB | -4.58 dB |

두 번째 화자의 분리 한계가 남는다. VoxLock 합성 시작점을 312→336, DF 합성 전진을 264→288로 바꾼 별도 시험에서는 겹말 최대 샘플 차이가 0.306에 달했다. 포터블은 312/264를 사용한다.

### 후보 비교와 실행

- 같은 네이티브 192프레임 경로에서 Tract 0.19.16→0.23.11의 짧은 수신 p95는 CPU 54.71→51.24 ms, GPU 49.63→51.93 ms였다. 파형 오차와 회차 변동을 감안해 공통 런타임 교체 근거로 쓰지 않았다.
- 240프레임 네이티브 공유 WASAPI 출력의 초기 시험은 GPU 4/24, CPU 6/24였다. 마이크 독점 입력은 144프레임으로 열렸지만 공유 입력보다 짧은 실수신 지연을 재현하지 못했다. 배포 엔진은 공유 마이크와 WDM-KS VAC 출력을 사용한다.
- 포터블을 새 경로에 풀어 전체 파일 SHA-256과 ZIP CRC를 검사했다. GUI 자가진단 통과, 실제 마이크→CPU→VAC 3초 송출, 포터블의 GPU→VAC 표식 검사까지 실행했다. 실마이크 송출은 실제 발화의 음향 지연 측정과 구분한다. 벤치마크에서 적용한 −30 dB 파형 기준과 실패 표식도 위 표에 포함했다.
- Windows Python 회귀 테스트 240개와 Rust 테스트 5개가 통과했다. 최종 ZIP의 실제 FIFINE 마이크→DirectML→VAC 5초 송출도 확인했다. 모델 출력 239,400샘플을 전부 재생했고 수신 콜백 오류는 0회였다. 실내 마이크 파형은 저장하지 않았다.
- Rust 1.94.1의 `cargo test --locked --release --manifest-path native/stream/Cargo.toml` 및 `cargo clippy --locked --release --manifest-path native/stream/Cargo.toml -- -D warnings`로 확인했다. `python scripts/build_native_stream.py`가 x64 EXE와 Cargo.lock 기준 의존성 라이선스를 만든다. GitHub Actions는 수동 실행 및 버전 태그에서만 빌드한다.
- 포터블 실행 및 합성 WAV 측정 명령은 README의 Rust 실시간 엔진 절에 있다. 실기기 측정에서 모델을 CPU로 전환하는 동작은 없다. 다른 하드웨어, 실제 통화 및 주관적 청취 비교는 이번 검증 범위 밖이다.

구현과 검증에 참고한 자료는 [Mezon의 AudioWorklet](https://github.com/mezonai/mezon-noise-suppression/blob/main/src/worklet/DeepFilterWorklet.ts), [rtrb SPSC](https://github.com/mgeier/rtrb), [ORT I/O Binding](https://onnxruntime.ai/docs/performance/tune-performance/iobinding.html), [Microsoft MMCSS](https://learn.microsoft.com/en-us/windows/win32/procthread/multimedia-class-scheduler-service), [VAC 구성 문서](https://vac.muzychenko.net/en/manual/configure.htm)다.

# DeepFilterNet3 소스 빌드

Windows x64 MSVC 또는 Linux에서 Rust와 Git을 설치하고 저장소 루트에서 `python scripts/build_deepfilter.py`를 실행하면 현재 OS의 스트리밍 라이브러리를 준비한다. Windows 포터블을 조립할 때는 빌드된 `voxdesk/vox_df3.dll`을 `build/vox_df3.dll`로 복사한다. 태그 릴리스 워크플로는 이 단계를 자동으로 수행한다.

## DeepFilterNet3와 실제 VB-CABLE 출력 지연

Windows 11 · RTX 5070 Ti에서 같은 한국어 합성 음성 세 단어를 48 kHz, 10 ms 마이크 콜백으로 주입했다. VoxLock 실시간 추론과 실제 CABLE Input 재생을 거쳐 CABLE Output의 WASAPI 캡처 콜백에서 수신했다. 각 설정을 두 번씩 번갈아 측정했다. 지연은 합성 입력 블록 시작 추정 시각에서 수신된 단어까지의 시간으로, 대응 단어는 파일 분리 결과와 상호상관으로 찾았다. 이 측정에는 물리 마이크의 ADC와 통화 앱의 지연이 포함되지 않는다.

| VoxLock 설정 | 기존 출력 → 짧은 출력, 중앙값 (각 6개 단어) | 앱 출력 부족 샘플 (각 12초 합계) |
| --- | --- | --- |
| DirectML INT8 · 8 ms · 버퍼 0 | 183.85 → 148.48 ms | 783 → 256 |
| CPU INT8 · 16 ms · 버퍼 0 | 199.05 → 154.85 ms | 130 → 1,280 |

DeepFilterNet3 켬, 선명도 보정 끔, 1스레드. 짧은 주기는 이 기기에서 128프레임이고, 장치 기본 공유 주기는 480프레임이다. 네 조건 모두 입력 드롭과 장치 출력 underrun은 0이었다. DirectML은 모든 회차에 DmlExecutionProvider를 유지했다. CPU 16 ms 조건에서 짧은 주기를 사용하면 재생 시점에 샘플이 부족한 구간이 늘었다. 이 경우 같은 설정에서 짧은 출력 주기를 꺼서 비교할 수 있다.

# VoxDesk 1.0.6 검증

- 고정 리비전의 INT8 두 파일을 빈 캐시에 실제 HTTPS로 수신했다. 합계 77,584,388 바이트. 각 파일의 SHA-256은 `licenses/models.sha256`과 일치했다. 다른 정밀도 네 파일도 upstream의 해당 리비전에서 Content-Length 및 해시 메타데이터를 확인했다.
- Linux 오프스크린 Qt로 배포본의 `app/run.py`를 실행했다. 빈 캐시에서는 앱이 열리고 다운로드 버튼이 보이며 테스트가 잠긴다. 받은 캐시로 다시 열면 네트워크 없이 테스트가 열리고, 오디오가 자동 시작되지 않는다. 받은 모델로 CPU ONNX 추론까지 완료했다.
- 기존 05 DSP와 분리 엔진 소스는 바이트 단위로 변경되지 않았다. 새 모델 파일의 경로만 분리했다.
- 자동 테스트 63개 통과. 새 테스트는 필요한 파일만 받기, 다중 정밀도에서 파일 공유, 저장된 캐시로 오프라인 재실행, 기존 모델 복사, 취소, 손상 검사와 재시도, 연결 실패, 다운로드 UI를 확인한다. 기존 테스트에는 한국어 ONNX 파일 분리 및 48 kHz WAV 저장이 포함된다.
- VB-Audio의 공식 Pack46을 HTTPS로 받아 크기 1,324,680 바이트와 SHA-256을 고정했다. 31개 원본 파일의 스테이징과 Windows x64 설치 EXE의 내장 Authenticode 인증서 발급 대상을 확인했다. Windows의 인증서 신뢰 검사, 권한 창 승인, 드라이버 설치/재부팅은 실기기에서 별도 확인이 필요하다.
- 첫 환경 설정 자동 열기와 건너뛰기, 거절 시 네트워크/설치 없음, 기설치 감지 및 선택 유지, 공식 설치 모의 실행과 재탐색, 선택 모델만 다운로드하는 경로를 테스트했다.
- Pack45와 Pack46의 공식 설치 EXE가 같은 SHA-256임을 확인하고, Pack46이 `-i -h`를 해석하는 코드 경로를 확인했다. 정상 UAC 요청과 고정 인자 전달, 종료 코드가 0이어도 장치가 없으면 성공이 아닌 것으로 분류하는 동작을 자동 테스트했다.
- Windows PE x64 GUI 형식, 필수 Windows DLL과 ZIP 무결성, 모델과 VB-CABLE 패키지 미포함을 검사했다. 실제 Windows 장치, VB-CABLE, Discord 및 DirectML은 이 환경에서 실행하지 못했다.

## 소스에서 실행/빌드

- 개발 환경에 `requirements-dev.txt`의 의존성을 준비한다.
- 앱 실행: `python scripts/run.py`. 구 모델을 개발용 `models/`에 둔 경우 앱이 확인 후 가져온다. 개발용 모델을 미리 구하는 선택 명령: `python scripts/fetch_models.py`.
- 테스트: `python -m pytest tests`. 실제 모델 테스트도 실행하려면 `VOXDESK_TEST_MODELS`에 모델 폴더를 지정한다. 한국어 UI 추론 테스트에는 `VOXDESK_UI_TEST_MODELS`, `VOXDESK_UI_TEST_KO_SAMPLE`, `VOXDESK_UI_TEST_KO_MIX`에 모델/레퍼런스/혼합 WAV 경로를 지정한다. 이전 RNNoise 판의 Linux 테스트는 `build/librnnoise_voxdesk.so`가 필요하다 (공식 RNNoise v0.1 소스를 공유 라이브러리로 컴파일).
- DeepFilterNet3 실모델 테스트는 먼저 `python scripts/build_deepfilter.py`로 런타임을 빌드하고 설정에서 표준과 저지연 모델을 각각 설치한 뒤 실행한다. CI는 빈 캐시에서 진단한 후 선택 모델을 실제로 설치하여 두 추론 경로를 검증한다.
- Windows x64 포터블: Zig, Python 3.12 이상, 소스 다운로드 환경에서 `bash scripts/cross_build.sh`. build/vox_df3.dll이 필요하며 VoxLock 가중치는 앱에서 설치한다.

## Windows에서 추가 확인할 항목

1. 클린 Windows 11 x64에서 처음 실행해 창만 열리고 권한 요청이나 다운로드가 뜨지 않는지 확인한다.
2. **VAC Lite 설치**에서 앱 확인과 Windows 관리자 승인을 각각 취소하고 결과를 확인한다.
3. 설치를 승인하고 공식 설치 창에서 라이선스와 Install을 확인한다. 설치 후 VoxDesk에 Line Out (Virtual Cable 1)이, 수신 앱에 Line 1 (Virtual Audio Cable)이 나타나는지 확인한다. Windows 기본 재생은 실제 헤드폰을 선택한다.
4. VAC가 이미 설치된 PC에서는 설치 버튼이 비활성화되고, 이전에 선택한 다른 가상 출력은 그대로인지 확인한다. 모델 선택과 설치는 케이블 유무와 관계없이 작동해야 한다.

- 런처 아이콘만 다시 빌드: `bash scripts/build_launcher.sh` (Zig; `ZIG`로 경로 지정 가능). `scripts/launcher.rc`가 앱과 동일한 `voxdesk/assets/icons/voxdesk.ico`를 EXE에 넣는다. 디자인 원본은 같은 폴더의 SVG이며, 바꾼 뒤 PySide6 환경에서 `python scripts/render_icon.py`로 ICO를 다시 생성한다.

## 2026-11-30 Windows 11 / RTX 5070 Ti 검증

기준은 원격 main `928d5bdd5c32a26d4a489487786f389aeda70d49`다. 비어 있던 작업 폴더에 새로 체크아웃했다. 이전 macOS 패치를 가져오지 않았다. 아래 결과는 Ryzen 7 7800X3D, RTX 5070 Ti 16 GB, NVIDIA 621.14, ONNX Runtime DirectML 1.24.4에서 얻었다. 고정 리비전 모델 6개의 SHA-256을 모두 확인했다. 개인 프로필과 음성은 로컬에서만 읽었으며 외부로 보내지 않았다.

### DirectML의 고정 프레임 → 출력 버퍼 → 재생

같은 로컬 WAV와 프로필, INT8, 2스레드, 32 ms 청크, 추가 버퍼 12 ms, clarity 켬, denoise 끔을 비교했다. 48 kHz 오디오 콜백은 10 ms다. 파일 분리 CPU/DirectML의 상관계수는 0.999978, 상대 L2 차이는 약 0.00721이었다. 두 결과 모두 유한하며 출력 길이가 입력과 같다. 실제 DirectML 고정 그래프와 CPU 고정 그래프의 INT8/FP16 비교 테스트도 통과했다. 이는 수치 비교이며 청취 평가나 다른 화자에 대한 분리율 측정은 아니다.

| 검사 | 수정 전 | 수정 후 |
| --- | ---: | ---: |
| 실제 DirectML, 같은 WAV 6초: 생성 샘플 | 283,392 | 284,928 |
| 실제 DirectML: 재생 샘플 | 239,520 | 284,160 |
| 실제 DirectML: 오래되어 폐기한 샘플 | 19,977 | 0 |
| 실제 DirectML: 전체 출력 폐기 샘플 | 43,872 | 0 |
| 실제 DirectML: 앱 underrun | 91 | 0 |
| 실제 DirectML: 추론 p50 / p95 | 10.85 / 16.35 ms | 11.19 / 12.45 ms |
| 실제 DirectML: ADC→DAC 추정 p50 | 100.24 ms | 93.40 ms |
| 실제 ONNX + 정확히 24 ms 완료 모사: 재생 콜백 | 0 | 190 |
| 위 모사: 오래되어 폐기한 샘플 | 91,392 | 0 |

24 ms 모사는 실제 모델 계산을 유지하고 계산 완료 시점만 가상 시계로 바꾼다. 2초 중 첫 100 ms는 준비 구간이며, 이후 190회의 콜백을 비교했다. DAC 타임스탬프는 콜백 시점보다 5 ms 뒤로 설정했다. DAC 대기 0 ms에서도 별도로 테스트했다. 수정 전에는 24회만 재생했고, 수정 후에는 190회 재생했다. 두 조건 모두 추론 watchdog 예산 내에서도 출력이 고갈될 수 있음을 보여 준다.

원인은 고정 그래프 내부의 배치 대기에 엔진의 청크 대기가 겹치고, 고정 배치의 알고리즘상 보유 시간을 출력 만료 기준이 고려하지 않는 데 있었다. 40/48 ms 설정에는 STFT 정렬로 짧아진 첫 패킷을 너무 일찍 재생하는 문제도 있었다. 고정 스트림에 실제 도착한 입력을 바로 공급하고, 첫 패킷의 재생 시작을 다음 배치 주기에 맞췄다. 출력 용량(8,000샘플)과 사용자 버퍼는 그대로다. 32 ms 설정의 만료 한도는 알고리즘 보유분 24 ms를 구분해 104→128 ms로 계산하지만, 추론 부채 watchdog 한도는 104 ms로 유지한다. 느린 처리나 입력 적체로 생긴 실제 오래된 결과는 계속 폐기한다. 정상 무음은 샘플 재생 성공으로 집계한다.

새 지연 추정에는 clarity FIR 왕복 그룹 지연 3.33 ms도 포함한다. 이전 표시값에 이를 보정하면 위 실제 DirectML p50 비교는 약 103.57→93.40 ms다. p50/p95는 최근 최대 4,096개 측정의 통계이고 샘플·폐기·underrun 카운터는 시작 이후 누계다. 입력 큐 폐기, PortAudio 입력 overflow, 앱 출력 부족, 장치 출력 underflow를 구분한다. 분리 완료→DAC 대기도 `queue_wait_ms`로 기록한다.

출력 부족 시 이미 생성된 짧은 분리 패킷 전체를 지우던 처리도 수정했다. 유효한 접두부를 즉시 모든 출력 채널에 재생하고 부족한 부분만 무음으로 채우며 다시 버퍼를 채우느라 기다리지 않는다. 원본 마이크 우회나 큰 폭의 시간 늘이기는 사용하지 않는다. `rendered_samples`, `zero_filled_samples`, `starved_samples`로 시작 준비의 무음과 실제 부족분을 구분할 수 있다. 실제 사용자 설정인 DirectML INT8 8 ms / 버퍼 0 ms / 출력 게인 +2 dB의 65초 앱 경로 검사에서 DirectML이 계속 유지됐고, 입력·출력 폐기와 장치 underflow는 0이었다. 앱 underrun 1회의 부족분은 96샘플(2 ms)이었으며 지연 p50/p95는 51.75/55.21 ms였다. 원본 main의 같은 설정을 별도 재실행한 65초 검사에서는 출력 폐기 861샘플, underrun 2회였다. 그때 지연 48.73/51.81 ms에 누락됐던 FIR 3.33 ms를 보정하면 최종 값과 비슷하다. 이 PC의 현재 8 ms 설정에서 입력 드롭 증가나 완전 무음을 그대로 재현한 것은 아니며, 32 ms 고정 경로의 출력 폐기를 재현하고 수정한 결과와 구분한다. 실제 마이크 실행끼리는 동일한 음향 입력이 아니므로 타이밍 검증으로만 해석한다.

DXGI 어댑터 0이 RTX 5070 Ti임을 확인했고, ORT 프로파일에 DmlExecutionProvider 커널 실행이 기록됐다. CPU에 배치된 일부 연산도 별도로 기록된다. [ORT의 장치 ID 정의](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)에 따라 확인했으며, 제공자 이름만으로 전체 그래프의 GPU 실행을 주장하지 않는다.

실제 fifine 마이크→DirectML→CABLE Input도 실행했다. 정상 앱 시작 검사와 watchdog을 포함한 10초 검사에서 제공자는 계속 DirectML이었고 입력 폐기·출력 폐기·앱 underrun·장치 underflow가 모두 0이었다. 별도 65초 검사에서는 오래된 출력 폐기와 장치 underflow는 0, 앱 underrun은 3회였다. 조용한 실내 입력이므로 실제 발화의 분리 품질을 확인한 결과로 해석하지 않는다.

로컬 WAV→DirectML→실제 CABLE Input→CABLE Output 캡처 검사에서는 재생/캡처 상관계수 0.99969, 캡처 RMS 약 0.00826이었다. 이 실행의 소프트웨어 입력→케이블 캡처 상관 지연은 약 215 ms, 콜백 시각 기준 불확실성은 약 10 ms다. 앱의 ADC→DAC 추정에는 케이블 뒤쪽 전달 지연이 포함되지 않으므로 두 수치는 다르다. 물리 마이크 발화와 CABLE Output을 같은 시간축으로 녹음한 음향 지연은 아직 확인하지 않았다.

### 이슈 #1: CPU INT8 8 ms 지연

CPU INT8, 8 ms 청크, 추가 버퍼 0 ms, clarity 켬, denoise 끔으로 fifine→VB-CABLE을 65초씩 검사했다. 최종 2스레드 검사의 추론 p50/p95는 약 4.08/4.52 ms, ADC→DAC 추정 p50/p95는 45.66/48.75 ms였다. 입력 큐 폐기·출력 폐기·장치 underflow는 0이며 앱 underrun 3회의 총 부족분은 100샘플(약 2.08 ms)이었다. 부분 출력 보존 전에는 비슷한 지연에서 1,340샘플을 폐기했다. 1스레드 비교에서는 추론 5.19/5.95 ms, 지연 52.88/56.08 ms로 개선되지 않아 기존 2스레드 설정을 유지했다. 설정 파일은 수정하지 않았다. 05 clarity 필터 계수도 수정하지 않았다.

마이크와 출력 콜백은 모두 480샘플(10 ms), PortAudio 보고 스트림 지연은 각각 22 ms였다. 요청 지연을 10/5/3 ms로 낮춰도 이 값은 같았다. 콜백을 128/240샘플로 나누어도 장치 지연 보고값은 같았다. IAudioClient3 조회 결과 fifine 마이크의 최소 공유 주기는 10 ms, CABLE Input 재생은 약 2.67 ms, CABLE Output 캡처는 10 ms였다. 현재 PortAudio 경로에서 30 ms 후반대 지연 달성은 확인하지 못했다. 지원 주기 조회만으로 짧은 주기에서의 실제 동작이나 음향 지연 개선을 주장하지 않는다. [IAudioClient3 주기 조회 정의](https://learn.microsoft.com/en-us/windows/win32/api/audioclient/nn-audioclient-iaudioclient3).

### 재현 명령과 자동 테스트

Windows에서는 `requirements-windows.txt`와 `pytest`를 사용한다. 아래 명령은 저장소 루트에서 실행한다. `--reference`와 `--input`을 생략하면 합성 입력으로 동작하며 음질 평가를 의미하지 않는다.

```powershell
$py = '.\.venv\Scripts\python.exe'
$env:PYTHONUTF8 = '1'
$env:VOXDESK_TEST_MODELS = (Resolve-Path models).Path
$env:VOXDESK_TEST_DIRECTML = '1'

# 실제 고정 ONNX + 정확히 24 ms 완료 + 32 ms 청크 + 10 ms 콜백
& $py scripts/diagnose_live.py --mode deterministic --device cpu --fixed-cpu --seconds 2 --simulate-ms 24 --dac-ms 5 --json build/scheduler.json

# 실제 DirectML, 벽시계로 10 ms마다 공급; --reference/--input에 로컬 WAV 지정 가능
& $py scripts/diagnose_live.py --device gpu --seconds 6 --profile build/dml --json build/live-path.json

# DXGI 순서 및 공유 모드 지원 주기 조회 (장치를 열거나 변경하지 않음)
& $py scripts/probe_audio_periods.py --json build/windows-inventory.json

# 실제 앱과 같은 시작 검사·watchdog·fallback까지 포함
# 장치 인덱스는 다음 명령으로 먼저 확인한다.
& $py -c "from voxdesk.engine import devices; print(devices())"
$ref = 'C:\local\reference.wav'
& $py scripts/diagnose_live.py --mode live --reference $ref --device gpu --chunk-ms 8 --buffer-ms 0 --inlet 26 --outlet 23 --seconds 65 --json build/device-live.json

# 같은 입력으로 실제 파일 분리 CPU/DirectML 비교. 오디오는 지정한 로컬 폴더에만 저장.
$inputWav = 'C:\local\input.wav'
& $py scripts/diagnose_live.py --mode file --reference $ref --input $inputWav --save-audio-dir samples-local/comparison --json build/file-comparison.json

# 실제 케이블 전달 검사 (8초, 메모리에서만 캡처)
& $py scripts/diagnose_live.py --mode cable --reference $ref --input $inputWav --device gpu --outlet 23 --monitor 27 --seconds 8 --json build/cable.json

& $py -m pytest tests/test_engine.py tests/test_directml.py tests/test_playout_timing.py tests/test_diagnostics.py -q
```

`hardware` 모드는 시작 probe/watchdog을 제외하고 단일 파이프라인을 격리해 검사하며, `live`는 앱의 실제 자동 복구 경로까지 검사한다. fallback 발생 시 최종 제공자, 이유, 관찰한 제공자/상태가 JSON에 남는다. 기본 진단은 음성 파일을 저장하지 않는다. 기존 Diagnostics.cmd의 ABI smoke test와 별도로 위 명령이 실제 고정 프레임·출력 버퍼·playout을 실행한다.

관련 엔진/DirectML/진단 테스트 79개 통과. 부분 출력 보존을 포함한 실제 모델·RNNoise·진단 테스트 27개도 통과했다. 최종 전체 테스트는 148개 통과, 3개 생략, 1개 실패였다. 실패는 변경 전에도 존재한 `test_first_run_download_button_and_offline_reopen`의 Windows 오프스크린 UI 행 겹침 검사다. 생략은 한국어 혼합 WAV UI 테스트, 네이티브 C 컴파일러 검사, 공식 VB-CABLE ZIP 검사다. RNNoise DLL은 기존 로컬 설치본을 사용했다. 실제 발화의 청취 평가, 물리 마이크/케이블 동시 두 트랙 음향 지연, Discord 수신 측 검증은 수행하지 않았다.

### 이슈 #1 후속 검사 · CPU INT8, 청크 8 ms, 추가 버퍼 0 ms

Windows 11, Ryzen 7 7800X3D에서 fifine 마이크 → CPU 2스레드 → CABLE Input → CABLE Output을 열었다. 출력 게인 +2 dB, 05 선명도 켬, RNNoise 끔으로 각 65초간 측정했다. `설정 → 음성 처리 → 사용자 설정 → 짧은 WASAPI 출력 주기`를 켜면 해당 구성에서 CABLE Input의 최소 공유 주기를 요청한다. 이 PC에서는 480프레임(10 ms)에서 128프레임(2.67 ms)으로 바뀌었다. VoxDesk에서 VB-CABLE을 새로 설치하면 호환 구성에서 이 옵션이 자동으로 켜진다. 이미 설치된 환경에서는 기존 설정을 따른다. 요청한 출력 형식이나 주기를 지원하지 않으면 앱에 이유를 표시하고 기본 출력을 사용한다.

| 실시간 측정 | 기존 공유 출력 | 짧은 주기 1회차 | 짧은 주기 2회차 |
|---|---:|---:|---:|
| 65초 전체 앱 표시 p50 / p95 (ms) | 51.21 / 56.51 | 38.31 / 40.53 | 46.43 / 48.88 |
| ONNX 추론 p50 / p95 (ms) | 5.38 / 6.48 | 5.42 / 6.54 | 5.56 / 6.38 |
| 분리 완료 → 재생 예정 시각 p50 (ms) | 27.90 | 14.71 | 24.34 |
| 앱 출력 부족 횟수 / 부족 샘플 | 3 / 112 | 11 / 667 | 5 / 449 |
| 입력 큐 폐기 / 출력 폐기 / 장치 underflow | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |

앱 표시 통계는 0.1초 간격으로 수집했다. 추론과 큐 통계는 마지막 최대 4,096개 관측값이다. 두 짧은 주기 실행에서 출력 콜백부터 장치 재생 예정 시각까지 p50은 각각 3.08 ms, 12.23 ms였다. 마이크의 PortAudio ADC 시각은 콜백보다 10 ms 미래로 보고되어 앱 수치만으로 물리 지연을 확정할 수 없다. 2회차의 마이크 → CABLE Output 동시 트랙에서는 시차 137.31 ms(상관 0.914), 분리 출력 → CABLE Output에서는 92.44 ms(상관 0.997)를 관측했다. 이 값은 호스트 콜백 시계로 정렬한 추정치다. 1회차 마이크 트랙의 상관은 0.564로 낮아 종단 지연 판정에서 제외했다.

38 ms대 중앙값은 관측됐지만 반복 실행에서 유지되지 않았고 앱 출력 부족도 늘었다. 출력 192프레임, 마이크 독점 모드, 추론 스레드 우선순위 변경, 더 작은 큐 상한도 검사했으며 채택하지 않았다. 로컬 음성 두 개를 수정 전후 같은 INT8 모델과 05 필터로 파일 분리한 결과는 각각 384,000 및 276,480개 샘플 모두 일치했다. 실시간 끊김이나 사람의 청취 품질은 이 파일 비교로 평가할 수 없다.

등록에 사용하지 않은 동일한 발화 WAV를 12초간 반복 공급해 가상 케이블도 비교했다. WAV 공급 → CABLE Output의 상관 시차는 기존 195.75 ms(상관 0.942), 짧은 주기 139.12 ms(0.998)였다. 분리된 렌더 신호 → 케이블 수신 신호의 상관은 양쪽 모두 0.99936이었다. 입력·출력 폐기와 장치 underflow는 양쪽 모두 0, 앱 부족은 각각 115샘플과 128샘플이었다. 이 검사에는 물리 마이크의 입력 장치 지연이 포함되지 않는다.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -c "from voxdesk.engine import devices; print(devices())"
$ref = 'C:\local\reference.wav'
$wav = 'C:\local\input.wav'
$cpu = @('--device','cpu','--threads','2','--chunk-ms','8','--buffer-ms','0','--output-gain-db','2','--reference',$ref)
$live = @('--mode','live','--inlet','26','--outlet','23','--monitor','27','--seconds','65','--measure-tracks')
& $py scripts/diagnose_live.py @cpu @live --json build/issue1-before.json
& $py scripts/diagnose_live.py @cpu @live --short-output-period --json build/issue1-after.json
$cable = @('--mode','cable','--input',$wav,'--outlet','23','--monitor','27','--seconds','12')
& $py scripts/diagnose_live.py @cpu @cable --json build/issue1-wav-before.json
& $py scripts/diagnose_live.py @cpu @cable --short-output-period --json build/issue1-wav-after.json
```

26/23/27은 이 PC에서 각각 물리 마이크, CABLE Input, CABLE Output이었다. 다른 장치 목록에서는 번호를 바꿔야 한다. `--measure-tracks`는 시작 후 최대 10초의 세 트랙을 메모리에 보관하고 JSON에는 시차와 상관만 기록한다. 정상 무음과 상관이 낮은 구간은 지연 측정에서 제외한다.

#### VB-CABLE 신규 설치와 재측정

새 Windows Sandbox에서 공식 Pack46을 설치해 장치 등록과 3,072샘플·48,000 Hz 저장을 확인했다. 재호출은 기존 장치를 감지했다. Sandbox에서는 드라이버 재시작 후의 실시간 출력을 측정하지 않았다.

호스트에서는 해당 값이 저장된 상태에서 위 cable 명령의 측정 시간을 14초로 바꿔 기본·짧은 주기를 번갈아 두 번씩 측정했다. CPU INT8, 8 ms, 버퍼 0, 05 선명도, 같은 로컬 WAV를 사용했다.

| 출력 | 앱 지연 p50 (1회 / 2회) | 분리 출력 → CABLE Output 시차 (1회 / 2회) | 앱 출력 부족 샘플 (1회 / 2회) |
|---|---|---|---|
| 기본 | 73.0 / 71.8 ms | 96.1 / 78.8 ms | 0 / 417 |
| 짧은 주기 (128프레임) | 68.2 / 66.1 ms | 97.0 / 90.0 ms | 512 / 128 |

네 번 모두 입력·출력 폐기와 장치 underflow는 0이었다. 분리 출력과 케이블 수신 신호의 상관은 모두 0.998 이상이었다. 원본 WAV와 케이블 수신 신호는 네 번 중 세 번의 상관이 낮아 종단 지연 비교에서 제외했다.

#### DeepFilterNet3에서 실제 수신 앱까지의 지연

Windows에서 VoxDesk의 출력 장치로 `Output (VB-Audio Point) · WDM-KS`를 선택할 수 있다. 게임이나 통화 앱의 마이크는 `CABLE Output`을 선택한다. 기존 WASAPI 출력도 같은 장치 목록에서 선택할 수 있다.

VAC Lite가 설치된 PC에서는 VoxDesk에서 `Line Out (Virtual Cable 1) · WDM-KS`를, 수신 앱에서 녹음 장치 `Line 1 (Virtual Audio Cable)`을 선택한다. VB-CABLE과 VAC Lite는 다른 드라이버다. VoxDesk는 VAC 드라이버를 포함하지 않는다. 설치 파일과 이용 조건은 [VAC 공식 배포 페이지](https://vac.muzychenko.net/en/download.htm)에서 확인할 수 있다.

Windows 11에서 VAC Lite 4.71 설치 기본값, 48 kHz, WDM-KS 240프레임과 일반 WASAPI 수신으로 Fast.2를 측정했다. 같은 합성 단어 12개를 FIFINE 마이크 콜백에 넣었을 때 CPU INT8 2스레드의 수신 p95는 VB-CABLE 114.1 ms, VAC 82.9 ms였다. RTX 5070 Ti의 DirectML FP16은 각각 109.0 ms와 78.1 ms였다. 네 회차 모두 12/12개를 검출했다. 선명도 05를 켜고 VAC에서 24개로 늘리면 DirectML FP16은 24/24개에 82.3 ms였다. CPU INT8은 23/24개에 84.5 ms, 스트림을 다시 열어 24/24개에 84.1 ms였다. 헤드폰을 Windows 기본 재생으로 설정하고 스트림을 새로 연 최종 24개 시험에서도 모두 검출했다. CPU INT8은 p95 84.4 ms, DirectML FP16은 80.6 ms였다. 시스템 기본 재생이 Line 1이면 다른 앱의 소리도 가상 마이크에 들어갈 수 있으니 실제 듣는 장치를 확인한다.

```powershell
python scripts/measure_cable.py --list
python scripts/measure_cable.py --models models --speech speech.wav --reference enrollment.wav --output 29 --reader 27 --engine gpu --repeat 10
```

출력과 수신 장치 번호는 PC마다 다르므로 첫 명령의 목록에서 확인한다. CPU와 비교할 때는 같은 음성·등록 파일로 `--engine cpu`를 쓴다. 포터블에서는 `python scripts/measure_cable.py` 대신 `.\runtime\python.exe .\app\measure_cable.py`를 쓰고 `--models`에 설치한 모델 폴더를 지정한다.

검사는 로컬 음성을 10ms 마이크 블록으로 모사해 실제 분리 엔진과 가상 케이블로 보낸다. 실행 중에는 해당 케이블을 사용하는 앱에 테스트 음성이 들어간다. 출력 JSON의 p50·p95는 모사한 입력 샘플 시각부터 해당 샘플을 받은 WASAPI 콜백까지의 시간이다. 파형 상관 0.85 이상인 표식만 집계하므로 검출 수, 요청·실제 엔진, 입력 드롭, 재생 부족 및 장치 underrun도 함께 확인한다. 실제 마이크 하드웨어와 게임의 추가 버퍼는 측정 범위 밖이다.

등록 음성과 입력 음성의 조합이 정상적으로 무음을 만들면 `silent_reference`로 표시한다. 모든 기준 표식이 무음인 실행은 종료 코드 2로 끝나며 지연을 계산할 수 없다. 기준 음성은 있지만 수신 데이터가 무음인 경우는 `silent_capture`로 구분한다.

Windows 11과 RTX 5070 Ti에서 같은 합성 음성, INT8·8ms·버퍼 0, 추론 스레드 1개, 표준 DeepFilterNet3, 선명도 끔으로 측정했다. VB-CABLE은 48kHz·3,072샘플이었다. 아래 네 조건 모두 입력 드롭, 오래된 출력 폐기, 장치 underrun은 0이었다. 재생 부족은 이미 준비된 출력 큐에서 요청한 수만큼 샘플을 꺼내지 못한 수량이다.

| 엔진 | 출력 | 수신 p50 / p95 | 검출 | 재생 부족 샘플 |
|---|---|---:|---:|---:|
| CPU | 짧은 WASAPI | 155.8 / 157.0 ms | 6/6 | 0 |
| CPU | WDM-KS | 128.9 / 136.7 ms | 18/18 | 2 |
| DirectML | 짧은 WASAPI | 158.1 / 159.4 ms | 6/6 | 128 |
| DirectML | WDM-KS | 130.2 / 140.5 ms | 18/18 | 768 |

모든 표식의 상관은 0.999 이상이었다. RTX와 CPU를 쓰는 양쪽에서 가상 출력 경로를 바꿨을 때의 차이가 추론 엔진 사이의 차이보다 컸다.

CPU를 4스레드로만 바꾼 WDM-KS에서는 18/18 검출, p50 126.0ms, p95 133.0ms, 재생 부족 288샘플이었다. 별도 고정 프레임 추론 실행의 프로세스별 Windows GPU 카운터를 DXGI 어댑터와 대조해 RTX 5070 Ti 사용을 확인했다.

#### 저지연 음성 분리 측정

고급 설정에서 마이크 소음 억제와 **저지연 음성 분리**를 켜고 청크 8ms, 추가 버퍼 0을 선택한다. 표준 DeepFilterNet3가 걸러낸 신호를 VoxLock에 보낸다. VoxLock은 같은 가중치에서 더 일찍 합성한 샘플을 사용한다. 출력은 등록 화자 분리 결과에서만 가져온다.

포터블 폴더의 PowerShell에서 다음처럼 재현할 수 있다. 장치 번호와 파일 경로는 PC에 맞춘다. 등록 음성과 같은 화자의 0.25~10초 음원을 사용한다. 여러 음원을 지정하면 한 세션 안에서 번갈아 재생한다.

```powershell
.\runtime\python.exe .\app\measure_cable.py --list
.\runtime\python.exe .\app\measure_cable.py --low-latency --engine cpu --precision int8 --threads 2 --reference ref.wav --speech word1.wav --speech word2.wav --models "$env:LOCALAPPDATA\VoxDesk\models\2413b292bc2c337bfc19a9802aaf3e011e68e9c4" --microphone 26 --output 29 --reader 27 --repeat 6
```

DeepFilterNet3 저지연 가중치를 설치했으면 위 명령에 `--noise-model low_latency --max-p95-ms 69.999`를 추가한다. 같은 입력의 표준 모델은 `--noise-model standard`로 비교한다.

선명도 05를 사용하는 경우 `--clarity`를 추가하면 파일 기준과 실시간 경로에 같은 보정을 적용한다.

같은 정밀도의 DirectML은 `--engine gpu --precision int8 --threads 1`로 비교한다. `--low-latency`를 빼면 표준 합성으로 측정한다. `reader_callback_ms`는 입력 블록의 샘플 시각부터 실제 수신 앱 콜백까지의 시간이다. `provider_match`, 검출/전체 개수, 상관, 입력 누락, 오래된 출력 폐기, 재생 부족, 장치 언더런을 지연과 함께 확인한다.

위 명령에 `--max-p95-ms 90`을 추가하면 요청한 엔진이 실행되고 측정 가능한 모든 표식이 검출되며 수신 p95가 90 ms 이하일 때 `latency_target_met`이 참이다. GPU가 CPU로 전환되거나 표식이 빠지면 종료 코드 1이다. 모든 기준 표식이 무음이면 결과는 `null`이고 종료 코드는 2다. 각 PC에서 드라이버를 다시 열고 여러 번 측정해 회차별 결과를 확인한다.

`--trace-render`를 추가하면 각 표식의 `stages`에서 파일 분리 결과와 실제 출력 콜백 파형의 상관, 실제 출력과 케이블 수신 파형의 상관을 확인할 수 있다. 같은 표식이 세 곳에서 일치하면 입력부터 출력 콜백까지의 시간과 그 콜백부터 수신까지의 시간을 ms로 기록한다. 기준 파형이 무음이거나 표식을 확실히 대응시킬 수 없는 구간은 단계별 지연에서 제외한다. 콜백의 분리 파형은 측정 중 메모리에서만 비교한다.

`--microphone 장치번호`를 추가하면 실제 마이크의 콜백 크기와 시계를 쓰고, 녹음 버퍼 대신 지정한 WAV를 엔진에 전달한다. 측정 기준은 콜백 도착 시각에서 블록 길이를 뺀 뒤 표식의 샘플 위치를 더한 값이다. 마이크 캡슐과 ADC 사이의 지연, 수신 앱의 후속 처리는 따로 측정해야 한다.

표준 DeepFilterNet3와 같은 VoxLock 가중치로 출력 창의 겹침을 288샘플(16 kHz에서 18 ms) 줄였다. 로컬 두 화자 혼합물에서 등록 화자가 12 dB 작을 때 출력의 신호 투영으로 추정한 화자 분리비는 표준 1.27 dB, Fast 1.31 dB였다. 같은 크기의 혼합에서는 24.72 dB와 24.60 dB였다. 이 값은 해당 음원과 등록 프로필에 대한 결과다.

## 선택 설치한 DeepFilterNet3 저지연 모델

Windows 11에서 FIFINE WASAPI 마이크 콜백에 합성 단어 3개를 8회씩 주입하고, VAC Lite Line Out WDM-KS 240프레임에서 일반 WASAPI Line 1 수신 콜백까지 상관으로 측정했다. VoxLock Fast 8 ms, 추가 버퍼 0, 선명도 끔 조건이다.

| DeepFilterNet3 | CPU INT8 2스레드 p50 / p95 | RTX 5070 Ti DirectML FP16 p50 / p95 |
|---|---:|---:|
| 표준 (1.0.9) | 76.3 / 80.1 ms | 77.3 / 80.6 ms |
| 저지연 (1.0.10) | 56.0 / 61.4 ms | 58.8 / 62.0 ms |

각 조건에서 24/24개를 검출했다. 저지연 모델의 입력 드롭, 오래된 출력, 장치 언더런은 모두 0이었다. 엔진 내부 재생 부족은 CPU 596샘플, GPU 691샘플이었다. 로컬 박수 음원 5개에서 입력 대비 출력 RMS 감쇠 중앙값은 표준 53.3 dB, 저지연 48.7 dB였다. 같은 레벨의 두 합성 화자를 섞은 한 샘플에서 출력의 화자별 투영비는 표준 0.20 dB, 저지연 −6.15 dB였다. 샘플마다 결과가 달라 앱은 표준을 기본으로 제시한다.

## 1.0.11 저지연 합성 검증

1.0.10과 같은 모델 가중치·입력·VAC 수신 조건으로 측정했다. FIFINE 마이크의 10 ms WASAPI 콜백에 합성 단어 3개를 8회씩 주입하고, VAC Lite WDM-KS 240프레임 출력에서 일반 WASAPI Line 1 수신까지 측정했다. 선명도 보정은 끄고 Fast 8 ms·추가 버퍼 0·DeepFilterNet3 저지연을 사용했다.

| 엔진 | 1.0.10 p50 / p95 | 1.0.11 p50 / p95 | 1.0.11 검출 |
|---|---:|---:|---:|
| CPU INT8 2스레드 | 56.0 / 61.4 ms | 49.4 / 53.1 ms | 24/24 |
| RTX 5070 Ti DirectML FP16 | 58.8 / 62.0 ms | 51.0 / 56.9 ms | 24/24 |

같은 신호의 파일 추론 출력을 기준으로 표식을 검출했다. 두 엔진 모두 입력 드롭·오래된 출력 폐기·장치 언더런은 0이었다. 엔진 내부 재생 부족은 CPU 168샘플, GPU 75샘플이었다. 재현하려면 앞 절의 포터블 명령에서 `--noise-model low_latency --low-latency --trace-render --max-p95-ms 56.999`를 사용한다.

저지연 가중치와 Fast를 함께 선택하면 48 kHz 소음 억제에서 겹치는 창의 출력을 264샘플 일찍 합성하고 48샘플에 걸쳐 완전한 겹침 합성으로 전환한다. VoxLock은 16 kHz에서 기존 288샘플에서 312샘플로 앞당긴다. 1.0.10의 저지연 출력과 비교한 박수 5개 잔류 RMS 변화는 -0.11~+0.87 dB, 같은 크기와 작은 등록 음성으로 비교한 두 화자 혼합 4개의 출력 투영비 변화는 -1.01~+0.36 dB였다. 표준 DeepFilterNet3 경로의 동일 입력 출력은 샘플 단위로 일치하는지 테스트한다.

## 2026-12-01 엔진 메모리 및 실시간 경로 비교

Windows 11, Ryzen 7 7800X3D, RTX 5070 Ti. 기준은 main `4f79a3f`의 포터블이다. 48 kHz FIFINE 공유 입력 480샘플, Fast 8 ms, 추가 버퍼 0, DeepFilterNet3 저지연, 선명도 끔, 입력·출력 게인 0 dB를 사용했다. CPU는 INT8 2스레드, GPU는 DirectML FP16 1스레드다. 동일 WAV와 기준판의 정밀도별 연속 CPU 파일 출력을 사용했다. VAC Lite는 WDM-KS 240샘플, VB-CABLE은 WDM-KS 96샘플 출력이며 수신은 일반 WASAPI다.

| 장치 · 엔진 · 빌드 | 수신 p50 / p95 / p99 (ms) | 지터 (ms) | 검출 | 재생 부족 (샘플) |
|---|---:|---:|---:|---:|
| VAC Lite · CPU INT8 · 기준 | 52.4 / 55.9 / 56.6 | 3.5 | 48/48 | 72 |
| VAC Lite · CPU INT8 · 후보 | 52.0 / 57.1 / 57.5 | 5.2 | 48/48 | 359 |
| VAC Lite · DirectML FP16 · 기준 | 51.5 / 54.8 / 55.3 | 3.4 | 48/48 | 187 |
| VAC Lite · DirectML FP16 · 후보 | 53.7 / 57.2 / 58.4 | 3.5 | 47/48 | 622 |
| VB-CABLE · CPU INT8 · 기준 | 94.0 / 99.0 / 99.3 | 5.0 | 24/24 | 175 |
| VB-CABLE · CPU INT8 · 후보 | 79.6 / 86.3 / 86.4 | 6.7 | 23/24 | 98 |
| VB-CABLE · DirectML FP16 · 기준 | 78.8 / 84.2 / 88.2 | 5.4 | 24/24 | 95 |
| VB-CABLE · DirectML FP16 · 후보 | 83.8 / 87.3 / 88.1 | 3.5 | 24/24 | 123 |

VAC는 기준→후보와 후보→기준 각 24개 표식을 실행해 검출된 개별 지연을 합산했다. VB-CABLE은 빌드당 24개다. 지터는 p95−p50이다. 수신 지연은 합성 음성이 들어간 마이크 콜백의 표식 시각부터 녹음 콜백까지다. 상관 0.85 미만은 검출 실패로 집계하고 백분위에서 제외했다. 이 표의 입력 폐기·장치 입력 오버플로·오래된 출력 폐기·장치 출력 언더런 합계는 각각 0, 0, 0, 0이다. 재생 부족은 시작 대기 이후 엔진이 장치가 요청한 만큼의 출력 샘플을 준비하지 못한 양이다.

후보 DirectML/VAC에서 같은 표식의 입력→VoxDesk 출력 콜백 p50/p95는 38.3 / 40.6 ms, 출력→VAC 수신 콜백은 15.1 / 21.1 ms였다. 서로 다른 분포의 백분위를 더해 전체 p95를 계산할 수 없다. 이 환경에서 수신 p95 40 ms는 달성하지 못했다.

### 장시간 및 게임 부하

후보 포터블로 613.8초 동안 DmlExecutionProvider가 유지됐다. 별도 GPU 계산 부하 600초와 vkQuake Vulkan 데모를 함께 실행했다. 게임을 측정한 구간은 572초이며, PID별 Windows GPU 엔진 사용률의 표본 중앙값은 게임 2.2%, 벤치마크 프로세스 47.4%다. 오디오를 끈 게임 데모가 GPU를 사용하는 조건이다. 실제 음성 채팅 중인 온라인 게임은 별도 확인이 필요하다.

수신 p50/p95/p99는 51.5 / 57.1 / 58.7 ms, 60초 구간 최대 p95는 57.9 ms, 검출은 338/345였다. 입력 폐기 0, 오래된 출력 폐기 0, 장치 언더런 0회, 엔진 재생 부족 2,514샘플이었다. 검출 실패 7개 중 7개는 VoxDesk 출력 콜백에서 이미 파일 기준과 상관 0.85 미만이었다.

### 연산·메모리·음질

단독 프로세스에서 등록 후 1,000홉을 처리한 작업 집합은 CPU 193.9→151.2 MiB, GPU 430.2→389.1 MiB였다. 이때 전용 커밋은 CPU 675.9→623.1 MiB, GPU 1182.1→1124.9 MiB였다. CPU 처리의 프로세스 CPU 시간은 7.56→7.33초, DirectML은 4.11→4.02초였다. DirectML 420프레임 시험의 추론 p50/p95는 4.59/4.99→4.47/4.91 ms였으며, 프레임 출력과 마지막 h/c 상태의 최대 절대 오차는 0이었다. 한 홉 합성 p95는 10.9→3.1 µs, 미터는 10.2→1.6 µs였다.

등록 음성·박수·겹말·짧은 게임 콜을 CPU/GPU, 선명도 끔/05로 대조했다. 같은 엔진의 기준판 대비 파일 파형 및 첫 50 ms의 최대 절대 오차는 0이었다. 단독 박수 샘플의 입력 대비 RMS 감쇠는 네 조건 모두 39.6 dB였다. LibriSpeech test-clean에서 음색이 가까운 두 남성(7176, 908)의 미사용 문장을 같은 크기로 섞고 등록 화자를 교대해도 기준판과 샘플별로 같았다. CPU 출력의 목표/다른 화자 투영비는 각각 +5.28, −4.67 dB였다. 두 번째 화자의 선택 분리가 어려운 기존 한계가 남는다. 마이크 캡슐·ADC, 통화 앱·네트워크, 다른 CPU/GPU에서의 성능은 별도 검증 대상이다.

기존 고정 프레임, watchdog, 오디오 손실, 실제 모델/DirectML 및 새 합성·상태 재설정 회귀를 포함해 Windows 자동 테스트 243개를 통과했다.

### 네이티브 런타임 및 장치 실험

동일한 DF 가중치와 합성에서 표준·저지연 각 1,400프레임을 실행했다. 순서를 바꾼 세 회차에서 각 회차 백분위의 중앙값을 기록했다. 첫 10프레임은 처리 시간에서만 제외했다. 상대 RMS 오차는 0.19.16 파형을 기준으로 한다.

| Tract 빌드 | 표준 p50/p95 (ms) | 저지연 p50/p95 (ms) | 저지연 상대 RMS 오차 |
|---|---:|---:|---:|
| 0.19.16 | 0.388 / 0.552 | 0.746 / 1.061 | 0 |
| 0.19.v3 | 0.387 / 0.596 | 0.711 / 1.004 | 0 |
| 0.23.3 | 0.325 / 0.484 | 0.690 / 0.927 | 0.00657866 |
| 0.23.11 | 0.245 / 0.393 | 0.549 / 0.720 | 0.000276645 |

0.19.v3은 동일한 의존성에 DeepFilterNet leaf crate만 x86-64-v3로 컴파일한 실험이다. 포터블에는 0.19.16을 사용했다. 48↔16 kHz Rust AVX2/FMA 폴리페이즈 시제품에서 다운샘플 p95는 개선됐으나 업샘플은 14.8→19.3 µs였다. 05 필터 계수 및 기존 합성 시점은 그대로 사용한다. PortAudio WDM-KS 출력 144샘플에서는 CPU/GPU 모두 16/24 검출에 그쳤다. 큐 보정을 늦추는 오프라인 콜백 재생은 부족분을 2,869→553샘플로 줄였으나 대기에 p95 5.125 ms를 더했다.

| DirectML 대체 장치 경로 | 실제 입력 콜백 중앙값 (샘플) | 수신 p50/p95/p99 (ms) | 검출 | 재생 부족 (샘플) |
|---|---:|---:|---:|---:|
| WDM-KS · 마이크 (fifine Microphone) · 144 요청 / 입력 시각 보정 | 480 | 53.2 / 55.8 / 57.4 | 24/24 | 0 |
| WDM-KS · 마이크 (fifine Microphone) · 144 요청 | 480 | — / — / — | 0/24 | 0 |
| WDM-KS · 마이크 (fifine Microphone) · 240 요청 | 480 | — / — / — | 0/24 | 0 |
| IAudioClient3 · Line 1(Virtual Audio Cable) · 240 요청 | 480 | — / — / — | 0/24 | 2,225,879 |

### 추가 경로 및 품질 대조

실제 VAC로 단독 박수, 음성+박수, 동시 발화, 짧은 콜을 각각 3회 보냈다. 아래 감쇠는 파일 기준과 대응된 박수 표식(최대 180 ms)의 입력 대비 수신 RMS 중앙값이다. 앞 절의 파일 전체 RMS와 분석 구간이 다르다.

| 엔진 · 빌드 | 전체 검출 | 단독 박수 검출 | 단독 박수 감쇠 (dB) |
|---|---:|---:|---:|
| CPU · main | 12/12 | 3/3 | 22.3 |
| CPU · final | 12/12 | 3/3 | 22.3 |
| GPU · main | 12/12 | 3/3 | 22.3 |
| GPU · final | 12/12 | 3/3 | 22.3 |

같은 포터블로 Tract 0.23.11만 바꿔 VAC를 한 차례 더 측정했다. 등록 메모리 변경만 적용한 조건은 기준판의 프레임 처리·합성을 그대로 썼다.

| 변경 · 엔진 | 수신 p50 / p95 (ms) | 검출 | 내부 재생 부족 (샘플) |
|---|---:|---:|---:|
| tract11 · CPU | 52.1 / 57.9 | 23/24 | 72 |
| tract11 · GPU | 53.6 / 56.9 | 24/24 | 0 |
| enroll-only · CPU | 51.3 / 57.5 | 22/24 | 539 |
| enroll-only · GPU | 48.4 / 54.8 | 24/24 | 72 |

0.23.11을 거친 파일에서 기준판 대비 7개 사례·네 설정의 최대 샘플 오차는 0.004137, 최대 상대 RMS 오차는 0.007096였다. 두 화자 등록을 교대했을 때 투영 신호비의 최대 차이는 0.0277 dB였다.

WDM-KS 마이크는 144·240샘플을 요청해도 480샘플을 반환했다. 원래 KS 시각을 전달한 실험은 처리된 샘플을 오래된 출력으로 판정했다. 콜백 도착 시각에서 블록 길이를 뺀 입력 시각을 적용한 재검사도 표에 포함했다. 이는 공식 제품이 사용하는 WASAPI 입력과 별도로 구성한 시험 경로다.

VAC 단기 실측의 프로세스 CPU 시간/벽시계는 기준과 후보에서 CPU 각각 1.00–1.02, 1.00–1.02 코어였다. DirectML은 0.58–0.59, 0.57 코어였다. 전체 측정 프로세스 작업 집합 중앙값은 CPU 264–265→220–221 MiB, GPU 502→457–523 MiB였다. 이 수치에는 기준 WAV와 파형 추적기가 포함된다.

### 네이티브 WASAPI 재생 시각 오류

별도로 VAC의 WASAPI 재생 엔드포인트(Line 1)를 열어 IAudioClient3을 시험했다. 240샘플 주기에서 기존 계산은 누적 기록 프레임과 장치 위치의 차이를 재생 예정 시각에 더했다. 이 값이 드라이버가 보고한 실제 버퍼(528샘플, 11 ms)보다 훨씬 커졌고, 엔진이 받아들인 출력의 예정 시각은 중앙값 250 ms 앞이었다. 생성한 2,137,896샘플 중 2,090,015샘플을 오래됐다고 폐기했다. 이 현상은 기본 WDM-KS 경로의 단기 재생 부족과 별도로 재현했다.

상관된 장치 시각이 현재 시각과 엔드포인트 버퍼·보고 지연으로 정해진 범위를 벗어나면 GetCurrentPadding이 보고한 재생 대기 프레임으로 시각을 추정한다. 진단의 `padding_clock_callbacks`가 이 보정 횟수다. VAC의 네이티브 출력에서는 한 주기만 채운다. VB-CABLE의 네이티브 출력에서는 두 주기를 채운다. 두 수정 모두 모델의 출력과 오래된 샘플 판정 기준을 유지한다.

| 출력 경로 · 변경 · 엔진 | 출력 주기 (샘플) | 수신 p50 / p95 (ms) | 검출 | 오래된 출력 폐기 | 엔진 재생 부족 | 장치 언더런 |
|---|---:|---:|---:|---:|---:|---:|
| VAC · 시각 보정 전 · GPU | 240 | — / — | 0/24 | 2,090,015 | 2,225,879 | 0 |
| VAC · 시각만 보정 · GPU | 240 | 55.9 / 62.6 | 8/24 | 0 | 138,072 | 0 |
| VAC · 시각 보정 및 한 주기 채움 · GPU | 240 | 56.1 / 61.3 | 18/24 | 0 | 764 | 0 |
| VAC · 경과 시간에 따른 보충량 제한 실험 · GPU | 240 | 56.2 / 59.4 | 16/24 | 0 | 26 | 0 |
| VAC · 480샘플 주기 실험 · GPU | 480 | 72.7 / 78.7 | 23/24 | 0 | 312 | 0 |
| VAC · 최종 실행본의 자동 선택 · CPU | 240 | 55.1 / 61.4 | 17/24 | 0 | 274 | 0 |
| VB-CABLE · 최종 실행본의 자동 선택 · CPU | 128 | 114.1 / 121.8 | 24/24 | 0 | 50 | 0 |
| VAC WDM-KS · 최종 실행본 · GPU | 240 | 51.2 / 55.3 | 24/24 | 0 | 104 | 0 |

네이티브 VAC에서 오래된 샘플의 잘못된 폐기는 없어졌지만 케이블 수신에서 여전히 표식이 누락됐다. 480샘플 주기는 수신 지연이 더 컸다. 짧은 주기의 네이티브 VAC를 기본 출력으로 승격하지 않았다. 위의 613.8초 부하 및 교차 A/B는 이 네이티브 시각 수정을 추가하기 전의 WDM-KS 포터블에서 수행했다. 최종 실행본으로 같은 WDM-KS 경로를 한 번 더 측정했다. Windows 실제 음성 녹음은 외부로 전송하지 않았다. [Windows 공유 출력의 버퍼 잔량](https://learn.microsoft.com/en-us/windows/win32/api/audioclient/nf-audioclient-iaudioclient-getcurrentpadding) · [Windows 오디오 장치 위치와 QPC](https://learn.microsoft.com/en-us/windows/win32/api/audioclient/nf-audioclient-iaudioclock-getposition)

소스 체크아웃에서 실제 WAV를 사용해 검증할 수 있다. 장치 번호와 파일·모델 경로는 PC에 맞춘다.

```powershell
python scripts/measure_cable.py --list
python scripts/measure_cable.py --models models --reference ref.wav --speech one.wav --speech two.wav --speech three.wav --microphone 32 --output 48 --reader 31 --engine gpu --precision fp16 --threads 1 --noise-model low_latency --low-latency --chunk-ms 8 --repeat 8 --trace-render --window-seconds 15 --max-p95-ms 40
python scripts/measure_df_runtime.py --audio ref.wav --audio clap.wav --frames 1400 voxdesk/vox_df3.dll path/to/candidate.dll
```

CPU 대조는 같은 명령에서 `--engine cpu --precision int8 --threads 2`를 사용한다. 파형 오차를 비교할 때는 같은 엔진·정밀도의 수정 전후 결과를 짝짓는다. DF 단독 도구는 설치된 두 모델과 명령줄에 전달한 순서대로 DLL을 사용하며, 첫 DLL이 파형 비교 기준이다.
