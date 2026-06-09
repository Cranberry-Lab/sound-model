# 배포 및 전체 복원 가이드

이 문서는 패키지를 **GitHub에 올리는 방법**과, 받은 사람이 **전체를 복원해 실행하는 방법**을
정리한 것입니다. 모델 개요·재현 결과 등은 `README.md`를 참고하세요.

---

## 1. 저장소 구성 (무엇이 어디에 있나)

용량 때문에 세 덩어리로 나눠 배포합니다.

| 구분 | 항목 | 용량 | 배포 위치 |
| --- | --- | ---: | --- |
| ① git 본체 | 코드, README, `results/`, `models/*.tflite` | ~141 MB | 저장소에 그냥 커밋 (LFS 불필요) |
| ② 원본 체크포인트 | `models/*.hdf5` (float32) | ~1.5 GB | GitHub Releases 에셋 |
| ③ 데이터셋 | ESC-50 오디오 `data/` | ~845 MB | 공개 데이터셋 별도 다운로드 |

②③은 `.gitignore`로 제외됩니다. 따라서 `git clone`은 ①만 받아 가볍고, LFS 대역폭 쿼터 같은
다운로드 제약이 없습니다.

---

## 2. 전체 복원 후 실행 (받는 사람용)

추론/재현만 하려면 **Step 1 → 2 → 3 → 5**. 원본 float32 모델까지 복원하려면 Step 4 추가.

### Step 1. 저장소 받기

```bash
git clone https://github.com/<you>/<repo>.git
cd <repo>
```

이 시점에 코드와 `models/*.tflite`(추론용)는 준비 완료입니다.

### Step 2. 파이썬 환경

```bash
conda create -n esc50 python=3.10 -y
conda activate esc50
pip install -r code/requirements_esc50_efficientnet.txt
```

추론만 할 경우 핵심 의존성: `tensorflow`(또는 `tflite-runtime`) + `numpy` + `librosa` + `tqdm`.

### Step 3. ESC-50 오디오 준비

공개 데이터셋(<https://github.com/karoldvl/ESC-50>)을 받아 fold 구조로 배치합니다. 동봉된
헬퍼가 파일명 앞 번호(fold)로 자동 정리해 줍니다.

```bash
# 1) ESC-50 내려받아 압축 해제 → ESC-50-master/audio/*.wav
#    https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip
# 2) train/<fold>/ 구조로 정리
python code/prepare_esc50_data.py --src ESC-50-master/audio --dst data/audio/ESC50/train
```

결과: `data/audio/ESC50/train/1..5`에 fold별 400개씩 총 2,000개 WAV.

### Step 4. (선택) 원본 float32 모델 복원

추론에는 필요 없지만, 재양자화·재학습을 하려면 Releases에서 원본 HDF5를 받습니다.

```bash
# gh CLI가 있으면
gh release download v1.0-models -p "*.hdf5" -D models/

# gh 없이 URL 직접 (인증 불필요, public 기준)
curl -L -o models/0_EF_ESC50_0.9075_model_B5.hdf5 \
  https://github.com/<you>/<repo>/releases/download/v1.0-models/0_EF_ESC50_0.9075_model_B5.hdf5
```

### Step 5. 실행

```bash
./run.sh smoke        # 빠른 로드 테스트 (fold 0, 파일 1개)
./run.sh reproduce    # 전체 5-fold 평가 (TFLite 모델 사용)
```

Windows(conda)에서 직접 실행 예:

```powershell
$env:TF_CPP_MIN_LOG_LEVEL='3'
python code/reproduce_esc50.py --base-dir . --data-folder EF_ESC50 `
  --dataset-dir data/audio/ESC50 --model-dir models
```

> `models/`에 `.tflite`와 `.hdf5`가 함께 있으면 코드는 `.tflite`를 우선 로드합니다.

---

## 3. GitHub에 올리는 방법 (올리는 사람용)

### 3-1. 본체 push (LFS 없음)

GitHub에서 빈 repo를 먼저 생성(README 체크 해제)한 뒤:

```bash
git init
git add .gitignore code README.md DEPLOY.md run.sh FILE_MANIFEST.csv results models/*.tflite
git commit -m "ESC-50 EfficientNet: quantized TFLite models + pipeline"
git branch -M main
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```

> push 시 로그인 창(Git Credential Manager)이 뜹니다. 비밀번호 대신 **Personal Access Token**을
> 묻는 경우 github.com → Settings → Developer settings → Tokens에서 발급해 넣으세요.

### 3-2. 원본 HDF5는 Release 에셋으로

파일당 100 MB를 넘어 일반 커밋이 불가능하므로 Releases에 올립니다(에셋은 2 GB/파일까지, LFS 불필요).

**방법 A — 웹 (gh 불필요, 가장 간단)**

1. repo 페이지 → **Releases** → **Draft a new release**
2. **Tag**: `v1.0-models`, **Title**: `ESC-50 original float32 checkpoints`
3. *"Attach binaries"* 박스에 `models/*.hdf5` 5개 드래그&드롭
4. **Publish release**

**방법 B — gh CLI**

```bash
# 설치(Windows): winget install --id GitHub.cli -e   →  gh auth login
gh release create v1.0-models models/*.hdf5 \
  --title "ESC-50 original float32 checkpoints" \
  --notes "Quantization source. TFLite models are committed in the repo."
```

`.tflite`는 모두 ≤30 MB라 LFS가 필요 없고, `models/*.hdf5`와 `data/`는 `.gitignore`로 자동
제외되어 clone/pull이 가볍고 제약이 없습니다.

---

## 4. 모델 재변환 (선택)

원본 HDF5(Step 4로 복원)에서 다시 변환할 수 있습니다. `TF_USE_LEGACY_KERAS=1` 필요
(`tf_keras`, `h5py`, `efficientnet`).

```bash
# int8 (기본, 가장 작음 ~141 MB)
TF_USE_LEGACY_KERAS=1 python code/convert_to_tflite.py --model-dir models --out-dir models --quant dynamic_int8

# float16 (정확도 손실 ≈ 0, 용량 ~2배 ~270 MB)
TF_USE_LEGACY_KERAS=1 python code/convert_to_tflite.py --model-dir models --out-dir models_fp16 --quant float16
```

`./run.sh convert`는 int8 변환의 단축 명령입니다.

---

## 5. 주의

- **원본 삭제 = 복원 불가.** int8 양자화는 손실 압축이라 `.tflite`에서 원본 float32를 되살릴 수
  없습니다. 재양자화·재학습 여지를 남기려면 원본 HDF5(또는 옵티마이저를 제거한 float32 가중치)를
  Releases/외부에 반드시 보관하세요.
- `run.sh`의 기본 인터프리터는 `python`입니다. 특정 환경은 `PYTHON_BIN=/path/to/python ./run.sh ...`.
