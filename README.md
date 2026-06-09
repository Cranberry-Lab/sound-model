# ESC-50 EfficientNet 재현 패키지

WAV 오디오를 3-channel log-mel spectrogram으로 바꾼 뒤 EfficientNetB4/B5로 ESC-50의 50개
환경음을 분류하는 5-fold 패키지입니다. 추론은 **양자화된 TFLite 모델**(~141 MB)만으로 동작합니다.

> 참고: 이 모델은 ESC-50 **50개 환경음 일반 분류기**입니다(동물/자연/사람 비언어/실내/도시 소음).
> "위험신호 감지"로 쓰려면 50개 클래스 중 위험 관련 클래스를 매핑하거나 별도 head를 fine-tune하는
> 단계가 추가로 필요합니다.

---

## 1. 저장소 구성 (무엇이 어디에 있나)

용량 때문에 모든 것을 git에 넣지 않습니다. **세 덩어리**로 나뉩니다.

| 구분 | 항목 | 용량 | 배포 위치 |
| --- | --- | ---: | --- |
| ① git 본체 | 코드, README, `results/`, `models/*.tflite` | ~141 MB | **저장소에 그냥 커밋** (LFS 불필요) |
| ② 원본 체크포인트 | `models/*.hdf5` (float32) | ~1.5 GB | **GitHub Releases 에셋** |
| ③ 데이터셋 | ESC-50 오디오 `data/` | ~845 MB | **공개 데이터셋 별도 다운로드** |

②③은 `.gitignore`로 제외됩니다. 따라서 `git clone`은 ①만 받아 가볍고, 다운로드 제약(LFS 대역폭
쿼터 등)이 없습니다. ②③는 필요할 때만 아래 절차로 복원합니다.

```text
esc50_final_report_efficientnet/
  README.md
  FILE_MANIFEST.csv
  run.sh
  .gitignore
  code/
    esc50_pipeline.py          # 파이프라인(특징추출/학습/추론, TFLite 우선 로드)
    main.py                    # 학습용 통합 진입점
    reproduce_esc50.py         # 저장된 모델로 5-fold 평가
    convert_to_tflite.py       # HDF5 -> TFLite 양자화 변환
    prepare_esc50_data.py      # ESC-50 오디오 -> fold 구조 정리
    requirements_esc50_efficientnet.txt
  models/
    *_model_B5.tflite, *_model_B4.tflite   # 추론용 (git 포함)
    *.hdf5                                  # 원본 (Releases, git 제외)
  data/audio/ESC50/train/1 ... train/5     # 오디오 (별도 다운로드, git 제외)
  results/
    SUMMARY_ESC50_EFFICIENTNET_METRICS.csv
```

---

## 2. 빠른 시작 — 전체 복원 후 실행

추론/재현만 하려면 **Step 1 → 2 → 3 → 5**면 됩니다. 원본 float32 모델까지 복원하려면 Step 4를
추가하세요.

### Step 1. 저장소 받기

```bash
git clone https://github.com/<you>/<repo>.git
cd <repo>
```

이 시점에 코드와 `models/*.tflite`(추론용)는 이미 준비됩니다.

### Step 2. 파이썬 환경 만들기

TensorFlow 2.x가 있는 환경이면 됩니다. conda 예시(검증: Python 3.10, TF 2.18.1):

```bash
conda create -n esc50 python=3.10 -y
conda activate esc50
pip install -r code/requirements_esc50_efficientnet.txt
```

추론만 할 경우 핵심 의존성은 `tensorflow`(또는 `tflite-runtime`) + `numpy` + `librosa` + `tqdm`
입니다.

### Step 3. ESC-50 오디오 준비

공개 데이터셋(<https://github.com/karoldvl/ESC-50>)을 받아 fold 구조로 배치합니다. 동봉된
헬퍼가 파일명 앞 번호(fold)로 자동 정리해 줍니다.

```bash
# 1) ESC-50 내려받아 압축 해제 (예: ESC-50-master/audio/*.wav 가 생김)
#    https://github.com/karoldvl/ESC-50/archive/refs/heads/master.zip

# 2) train/<fold>/ 구조로 정리
python code/prepare_esc50_data.py --src ESC-50-master/audio --dst data/audio/ESC50/train
```

결과: `data/audio/ESC50/train/1..5`에 fold별 400개씩 총 2,000개 WAV.

### Step 4. (선택) 원본 float32 모델 복원

추론에는 필요 없지만, 재양자화·재학습 등을 하려면 Releases에서 원본 HDF5를 받습니다(다운로드
대역폭 제약 없음).

```bash
# gh CLI 사용 (gh auth login 필요)
gh release download v1.0-models -p "*.hdf5" -D models/

# 또는 인증 없이 URL 직접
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

> `models/`에 `.tflite`와 `.hdf5`가 함께 있으면 코드는 **`.tflite`를 우선 로드**합니다.
> `.hdf5`만 쓰고 싶으면 그 디렉터리에서 `.tflite`를 치우면 됩니다.

---

## 3. 모델 포맷과 용량

원본 HDF5는 Keras 2.4 포맷이며 용량의 약 2/3가 추론에 불필요한 Adam 옵티마이저 상태, 가중치는
float32입니다. 이를 **dynamic-range int8 양자화 TFLite**로 변환해 약 11배 줄였습니다.

| 항목 | 원본 HDF5 | TFLite(int8) |
| --- | ---: | ---: |
| B5 체크포인트(4개) | 각 344.7 MB | 각 30.4 MB |
| B4 체크포인트(1개) | 214.4 MB | 19.1 MB |
| **합계** | **1593.3 MB** | **140.9 MB** (11.3× 축소) |

---

## 4. 재현 결과

`results/SUMMARY_ESC50_EFFICIENTNET_METRICS.csv`와 동일합니다. 원본은 체크포인트 파일명에 기록된
float32 val_accuracy, TFLite는 본 패키지에서 2,000개 WAV로 재측정한 int8 양자화 정확도입니다.

| fold | model | accuracy(원본 float32) | accuracy(TFLite int8) | 차이 |
| ---: | --- | ---: | ---: | ---: |
| 0 | B5 | 0.9075 | 0.8950 | −0.0125 |
| 1 | B5 | 0.9000 | 0.8675 | −0.0325 |
| 2 | B4 | 0.8975 | 0.8875 | −0.0100 |
| 3 | B5 | 0.9100 | 0.9075 | −0.0025 |
| 4 | B5 | 0.8850 | 0.8800 | −0.0050 |
| mean | B4/B5 | 0.9000 | 0.8875 | −0.0125 |

int8 양자화로 평균 약 −1.25%p의 정확도 손실이 있습니다. 정확도 보존이 더 중요하면 아래 5절에서
float16으로 변환하면 손실이 거의 없는 대신 용량은 약 2배(합계 ~270 MB)가 됩니다.

---

## 5. HDF5 → TFLite 재변환 (선택)

원본 HDF5(Step 4로 복원)에서 다시 변환할 수 있습니다. Keras 2 로더가 필요하므로
`TF_USE_LEGACY_KERAS=1`로 실행합니다(`tf_keras`, `h5py`, `efficientnet` 필요).

```bash
# int8 (기본, 가장 작음)
TF_USE_LEGACY_KERAS=1 python code/convert_to_tflite.py --model-dir models --out-dir models --quant dynamic_int8

# float16 (정확도 손실 ≈ 0, 용량 ~2배)
TF_USE_LEGACY_KERAS=1 python code/convert_to_tflite.py --model-dir models --out-dir models_fp16 --quant float16
```

`./run.sh convert`는 int8 변환의 단축 명령입니다.

---

## 6. 유지보수자용 — GitHub에 올리는 방법

처음 저장소를 구성할 때(LFS 없이):

```bash
git init
git add .gitignore code README.md run.sh FILE_MANIFEST.csv results models/*.tflite
git commit -m "ESC-50 EfficientNet: quantized TFLite models + pipeline"
git remote add origin https://github.com/<you>/<repo>.git
git push -u origin main
```

원본 HDF5는 일반 커밋이 불가능하므로(파일당 100 MB 초과) Releases 에셋으로 올립니다:

```bash
gh release create v1.0-models models/*.hdf5 \
  --title "ESC-50 original float32 checkpoints" \
  --notes "Quantization source. TFLite models are committed in the repo."
```

`.tflite`는 모두 ≤30 MB라 LFS가 필요 없고, `models/*.hdf5`와 `data/`는 `.gitignore`로 자동
제외되어 clone/pull이 가볍고 제약이 없습니다.

---

## 7. 주의

- **원본 삭제 = 복원 불가.** int8 양자화는 손실 압축이라 `.tflite`에서 원본 float32를 되살릴 수
  없습니다. 재양자화·재학습 여지를 남기려면 원본 HDF5(또는 옵티마이저를 제거한 float32 가중치)를
  Releases/외부에 반드시 보관하세요.
- `run.sh`의 기본 인터프리터는 `python`입니다. 특정 환경을 쓰려면 `PYTHON_BIN=/path/to/python ./run.sh ...`.
