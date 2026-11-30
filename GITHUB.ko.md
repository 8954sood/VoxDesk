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

포터블 ZIP은 소스에 커밋하지 말고 GitHub **Releases**의 `v1.0.6` 릴리스 자산으로 첨부하세요. 이 버전부터 모델 파일은 릴리스에 넣지 않아도 됩니다. 받는 사람은 ZIP 전체를 풀고 `VoxDesk.exe`를 연 뒤, 앱에서 모델을 받습니다. 배포 ZIP과 같이 SHA-256을 공개하면 다운로드 검증에 도움이 됩니다. 본 소스 ZIP은 실행용 배포본이 아닙니다.

포터블 빌드는 `VoxDesk-Uninstall.exe`를 함께 만들고, ZIP에 포함됐는지 확인합니다. 앱 파일을 삭제하려면 ZIP과 함께 풀린 이 도구를 사용합니다.
