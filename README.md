# Greetings Module 설치 가이드

이 문서는 인사 모듈을 설치하고 실행하기 위한 단계별 안내입니다.

---

## 0. 사전 조건

- NVIDIA GPU가 장착되어 있어야 하며, 다음이 설치되어 있어야 합니다:
  - **NVIDIA Driver** (CUDA 12.1 호환 버전 이상)
  - **CUDA 12.1 Runtime**

---

##  1. 저장소 클론

HTTP 방식으로 저장소를 클론합니다:

```
git clone http://<bitbucket_repo_url>.git
```

- 비밀번호 입력이 필요합니다.
- SSH가 아닌 HTTP를 사용합니다.

---

##  2. 카메라 경로 설정

설정 파일을 엽니다:

```
./greetings_module/configs/config_mq.xml
```

'<cam_path>' 항목을 배포 대상 PC에 연결된 **인사 모듈용 카메라의 by-path 경로**로 수정합니다:


- `ls -l /dev/v4l/by-path/` 등으로 확인 가능

---

## 3. 설치 스크립트 실행

설치 스크립트를 실행합니다:

```
./install.sh
```

- 설치 시간은 **약 20분** 정도 소요됩니다.
- 마지막 단계에서 `sdt` 사용자 비밀번호 입력이 요구됩니다.

---

##  4. 설치 후 확인

### 시스템 서비스 상태 확인

```
systemctl status greetings_module
```
### log 파일에서 진행사항 확인
```
./logs/inference_greeting.log
```



---



