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
- 테스트: `python -m pytest tests`. 실제 모델 테스트도 실행하려면 `VOXDESK_TEST_MODELS`에 모델 폴더를 지정한다. 한국어 UI 추론 테스트에는 `VOXDESK_UI_TEST_MODELS`, `VOXDESK_UI_TEST_KO_SAMPLE`, `VOXDESK_UI_TEST_KO_MIX`에 모델/레퍼런스/혼합 WAV 경로를 지정한다. Linux RNNoise 테스트는 `build/librnnoise_voxdesk.so`가 필요하다 (공식 RNNoise v0.1 소스를 공유 라이브러리로 컴파일).
- Windows x64 포터블: Zig, Python 3.12 이상, 소스 다운로드 환경에서 `bash scripts/cross_build.sh`. 배포용 아카이브는 모델이 없어도 생성된다.

## Windows에서 추가 확인할 항목

1. 클린 Windows 11 x64에서 처음 실행해 창만 열리고 권한 요청이나 다운로드가 뜨지 않는지 확인한다.
2. **VB-CABLE 설치**를 눌러 먼저 앱 확인에서 거절한다. 다시 눌러 앱 확인 후 Windows UAC에서 취소한다. 둘 다 설치되지 않아야 한다.
3. 설치를 승인한다. VB-Audio 설치 창의 **Install Driver** 버튼을 추가로 누르지 않고 진행되는지 확인한다. Windows 자체의 보안 확인은 검토 후 승인하고, 필요한 경우 재부팅한다. 이후 VoxDesk에 **CABLE Input**이 잡히는지, Discord에서 **CABLE Output**이 입력 후보에 나타나는지 확인한다. Windows 기본 출력이 예상과 다르면 실제 헤드셋을 다시 고른다.
4. VB-CABLE이 이미 설치된 PC에서는 설치 버튼이 비활성화되고, 이전에 선택한 다른 가상 출력은 그대로인지 확인한다. 모델 선택과 설치는 케이블 유무와 관계없이 작동해야 한다.

- 런처 아이콘만 다시 빌드: `bash scripts/build_launcher.sh` (Zig; `ZIG`로 경로 지정 가능). `scripts/launcher.rc`가 앱과 동일한 `voxdesk/assets/icons/voxdesk.ico`를 EXE에 넣는다. 디자인 원본은 같은 폴더의 SVG이며, 바꾼 뒤 PySide6 환경에서 `python scripts/render_icon.py`로 ICO를 다시 생성한다.
