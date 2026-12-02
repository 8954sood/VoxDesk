# GitHub에 올리기

이 ZIP에는 원격 저장소 주소, Git 계정 정보, 토큰, 커밋 이력이 포함되어 있지 않습니다. 아래 명령은 압축을 풀어서 `README.md`와 `voxdesk/`가 보이는 폴더에서 실행하세요.

1. GitHub에서 **빈 저장소**를 만듭니다. README, .gitignore, 라이선스 초기화 옵션은 선택하지 않습니다. 비공개로 시작해서 업로드 내용을 검토한 뒤 공개 범위를 정하는 편이 안전합니다.
2. `OWNER/REPO`를 본인 저장소 주소로 바꾸고 실행합니다.

```sh
git init -b main
git add .
git diff --cached --name-only
git commit -m "Initial import of VoxDesk 1.0.6"
git remote add origin https://github.com/OWNER/REPO.git
git push -u origin main
```

커밋 전 파일 목록을 확인하세요. 전체 WAV나 모델, 빌드 ZIP, 프로필, 비밀 파일을 강제로 추가하지 마세요. `licenses/models.sha256`은 모델 자체가 아니라 검증용 체크섬 목록이므로 커밋합니다. 줄바꿈은 `.gitattributes`에 고정했습니다. 이미 커밋이 있는 원격에는 위 명령을 그대로 쓰거나 강제 푸시하지 말고, 먼저 그 저장소를 복제한 뒤 소스를 추가하세요.

## Windows 실행 파일 배포

일반 브랜치 푸시는 빌드를 시작하지 않는다. 수동 빌드는 GitHub의 **Actions → Windows portable release → Run workflow**에서 브랜치를 선택해 실행한다. 실행이 성공하면 해당 실행의 `windows-portable` 아티팩트에서 ZIP과 체크섬을 받을 수 있다. GitHub Release 게시는 릴리스 태그를 푸시할 때만 진행한다.

`voxdesk/__init__.py`와 한국어 README의 버전을 맞추고 해당 버전의 사용자 변경 사항, 호환성 및 설치 안내를 `docs/releases/<태그>.md`에 작성한다. 변경을 main에 푸시한 다음 같은 버전의 태그를 푸시한다. 정식판은 `vMAJOR.MINOR.PATCH`, 출시 후보는 `vMAJOR.MINOR.PATCH-rc.N` 형식의 태그를 사용한다. 출시 후보는 GitHub 사전 릴리스로 게시하며, 최신 정식판 링크는 기존 정식판을 가리킨다.

```sh
git tag v1.1.1
git push origin v1.1.1
```

GitHub Actions가 Windows x64 포터블 ZIP을 빌드하고 Windows 러너에서 ZIP 체크섬과 동봉된 EXE의 자체 진단을 검사한다. 검사를 통과하면 해당 태그의 GitHub Release에 ZIP과 SHA256SUMS.txt를 게시한다. 사용자는 ZIP 전체를 풀고 VoxDesk.exe를 실행한다. Python 런타임과 제거 도구는 ZIP에 포함되며 모델은 앱에서 설치한다.
