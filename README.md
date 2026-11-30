# VoxDesk

같은 공간에서 두 사람이 동시에 말할 때 등록한 화자의 목소리를 실시간으로 분리해 Discord나 게임으로 보내는 Windows 11 x64용 앱입니다. VoxLock 기반이며 음성 처리와 프로필 관리는 로컬에서 합니다.

## 사용하기

1. Windows 포터블 ZIP 전체를 한 폴더에 풀고 `VoxDesk.exe`를 실행합니다. 별도 Python 설치는 필요하지 않습니다.
2. 첫 실행의 **설정 → 음성 처리**에서 모델을 고르고 **모델 설치**를 누릅니다. 기본 INT8은 약 77.6 MB이며 다운로드 후 오프라인에서 사용할 수 있습니다.
3. 같은 화면에서 VB-CABLE을 확인합니다. 없다면 **VB-CABLE 설치**를 누른 뒤 Windows 관리자 권한을 승인하면 공식 설치 프로그램이 백그라운드에서 실행됩니다. VoxDesk 출력에는 **CABLE Input**, Discord·게임 입력에는 **CABLE Output**을 사용합니다.

소음 억제를 켜면 내장 DeepFilterNet3가 48 kHz 마이크 소음을 먼저 줄이고 VoxLock이 등록 화자를 분리합니다.

- [한국어 사용 설명서](README.ko.md)
- [소스 빌드 및 테스트](TESTING.ko.md)
- [GitHub 업로드 및 릴리스](GITHUB.ko.md)
- [라이선스](LICENSE) · [원본 기여자 및 출처](NOTICE)

모델, 빌드 결과물, 개인 녹음 및 설정은 저장소에 포함하지 않습니다. 모델 출처와 SHA-256은 [models.sha256](licenses/models.sha256)과 코드에 고정되어 있습니다.
