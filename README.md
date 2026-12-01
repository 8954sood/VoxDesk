# VoxDesk

같은 공간에서 두 사람이 동시에 말할 때 등록한 화자의 목소리를 실시간으로 분리해 Discord나 게임으로 보내는 Windows 11 x64용 앱입니다. VoxLock 기반이며 음성 처리와 프로필 관리는 로컬에서 합니다.

Fast 저지연 처리가 정식판의 기본입니다. CPU INT8, 청크 8 ms, 추가 버퍼 0, DeepFilterNet3 소음 억제로 시작합니다.

## 사용하기

1. Windows 포터블 ZIP 전체를 한 폴더에 풀고 `VoxDesk.exe`를 실행합니다. 별도 Python 설치는 필요하지 않습니다.
2. 첫 실행의 **설정 → 음성 처리**에서 모델을 고르고 **모델 설치**를 누릅니다. 기본 INT8은 약 77.6 MB이며 다운로드 후 오프라인에서 사용할 수 있습니다.
3. 같은 화면에서 **VAC Lite 설치**를 누르면 공식 4.71 패키지를 받아 검증하고 설치 창을 엽니다. Windows 관리자 승인 후 설치 창에서 라이선스를 확인하고 **Install**을 누릅니다. VoxDesk 출력은 **Line Out (Virtual Cable 1) · WDM-KS**, Discord·게임 마이크는 **Line 1 (Virtual Audio Cable)**, 재생은 실제 헤드셋을 선택합니다. VAC Lite는 수익 활동과 관계없는 가정용입니다.

설정 → 음성 처리에서 **DeepFilterNet3 모델 설치 및 선택**을 누르면 저지연(36.4 MB) 또는 표준(8.0 MB) 가중치를 내려받습니다. 기본은 표준 모델입니다. 저지연 모델은 소음 억제의 알고리즘 지연을 20 ms 줄이며 박수와 동시 발화의 분리 결과가 다를 수 있습니다. 소음 억제를 끄면 VoxLock만 사용할 수 있습니다. 소음 억제를 켜면 선택한 DeepFilterNet3가 48 kHz 마이크 소음을 먼저 줄이고 VoxLock이 등록 화자를 분리합니다.

- [한국어 사용 설명서](README.ko.md)
- [소스 빌드 및 테스트](TESTING.ko.md)
- [GitHub 업로드 및 릴리스](GITHUB.ko.md)
- [라이선스](LICENSE) · [원본 기여자 및 출처](NOTICE)

모델, 빌드 결과물, 개인 녹음 및 설정은 저장소에 포함하지 않습니다. 모델 출처와 SHA-256은 [models.sha256](licenses/models.sha256)과 코드에 고정되어 있습니다.
