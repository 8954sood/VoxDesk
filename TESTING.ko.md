# VoxDesk 1.0.4 모델 분리 검증

- 고정 리비전의 INT8 두 파일을 빈 캐시에 실제 HTTPS로 수신했다. 합계 77,584,388 바이트. 각 파일의 SHA-256은 `licenses/models.sha256`과 일치했다. 다른 정밀도 네 파일도 upstream의 해당 리비전에서 Content-Length 및 해시 메타데이터를 확인했다.
- Linux 오프스크린 Qt로 배포본의 `app/run.py`를 실행했다. 빈 캐시에서는 앱이 열리고 다운로드 버튼이 보이며 테스트가 잠긴다. 받은 캐시로 다시 열면 네트워크 없이 테스트가 열리고, 오디오가 자동 시작되지 않는다. 받은 모델로 CPU ONNX 추론까지 완료했다.
- 기존 05 DSP와 분리 엔진 소스는 바이트 단위로 변경되지 않았다. 새 모델 파일의 경로만 분리했다.
- 자동 테스트 45개 통과. 새 테스트는 필요한 파일만 받기, 다중 정밀도에서 파일 공유, 저장된 캐시로 오프라인 재실행, 기존 모델 복사, 취소, 손상 검사와 재시도, 연결 실패, 다운로드 UI를 확인한다. 기존 테스트에는 한국어 ONNX 파일 분리 및 48 kHz WAV 저장이 포함된다.
- Windows PE x64 GUI 형식, 필수 Windows DLL과 ZIP 무결성, 모델 미포함을 검사했다. 실제 Windows 장치, VB-CABLE, Discord 및 DirectML은 이 환경에서 실행하지 못했다.

## 소스에서 실행/빌드

- 개발 환경에 `requirements-dev.txt`의 의존성을 준비한다.
- 앱 실행: `python scripts/run.py`. 구 모델을 개발용 `models/`에 둔 경우 앱이 확인 후 가져온다. 개발용 모델을 미리 구하는 선택 명령: `python scripts/fetch_models.py`.
- 테스트: `python -m pytest tests`. 실제 모델 테스트도 실행하려면 `VOXDESK_TEST_MODELS`에 모델 폴더를 지정한다. 한국어 UI 추론 테스트에는 `VOXDESK_UI_TEST_MODELS`, `VOXDESK_UI_TEST_KO_SAMPLE`, `VOXDESK_UI_TEST_KO_MIX`에 모델/레퍼런스/혼합 WAV 경로를 지정한다. Linux RNNoise 테스트는 `build/librnnoise_voxdesk.so`가 필요하다 (공식 RNNoise v0.1 소스를 공유 라이브러리로 컴파일).
- Windows x64 포터블: Zig, Python 3.12 이상, 소스 다운로드 환경에서 `bash scripts/cross_build.sh`. 배포용 아카이브는 모델이 없어도 생성된다.
