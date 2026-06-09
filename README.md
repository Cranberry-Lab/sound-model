# ESC-50 EfficientNet 재현 패키지

## 1. 제출물 구조

```text
esc50_final_report_efficientnet/
  README.md
  DEPLOY.md                 # GitHub 업로드 / 전체 복원·실행 안내
  FILE_MANIFEST.csv
  run.sh
  code/
    esc50_pipeline.py
    main.py
    reproduce_esc50.py
    convert_to_tflite.py      # HDF5 -> TFLite 양자화 변환
    prepare_esc50_data.py     # ESC-50 오디오 -> fold 구조 정리
    requirements_esc50_efficientnet.txt
  data/
    audio/
      ESC50/
        train/1 ... train/5
  models/
    0_EF_ESC50_0.9075_model_B5.tflite   # 추론용(양자화)
    1_EF_ESC50_0.9000_model_B5.tflite
    2_EF_ESC50_0.8975_model_B4.tflite
    3_EF_ESC50_0.9100_model_B5.tflite
    4_EF_ESC50_0.8850_model_B5.tflite
    *.hdf5                              # 원본 float32 체크포인트(GitHub Releases로 배포)
  results/
    SUMMARY_ESC50_EFFICIENTNET_METRICS.csv
```

## 2. 모델 개요

ESC-50 5-fold audio classification을 EfficientNet 기반 이미지 분류기로 재현하는 패키지입니다.
각 WAV 파일을 3-channel log-mel spectrogram으로 변환한 뒤, EfficientNetB4/B5 head로 50개 클래스를 분류합니다.

추론 모델은 **dynamic-range int8 양자화 TFLite**로 제공됩니다(원본 float32 HDF5 대비 약 1/11 용량).

Feature 구성:

```text
sample_rate=44100
n_fft=1024
hop_length=512
n_mels=128
channels=[mel, harmonic_mel, percussive_mel]
classifier=EfficientNetB4/B5 + Dropout + Dense(50) + Softmax
```

## 3. 환경

추론은 `models/*.tflite`만으로 동작하며 `tensorflow>=2.4`(또는 `tflite-runtime`)만 있으면 됩니다.

```bash
pip install -r code/requirements_esc50_efficientnet.txt
```

검증 환경: conda, Python 3.10, TensorFlow 2.18.1 (CPU). HDF5에서 TFLite로 재변환할 때만 추가로
`tf_keras`/`h5py`/`efficientnet`가 필요합니다(`TF_USE_LEGACY_KERAS=1`).

## 4. 재현 방법

전체 5-fold 평가:

```bash
cd esc50_final_report_efficientnet
./run.sh reproduce
```

빠른 로드 테스트:

```bash
./run.sh smoke
```

HDF5에서 TFLite 재변환(원본 필요):

```bash
./run.sh convert
```

다른 Python을 쓰려면:

```bash
PYTHON_BIN=/path/to/python ./run.sh reproduce
```

## 5. 재현 결과

`results/SUMMARY_ESC50_EFFICIENTNET_METRICS.csv`와 동일합니다. 원본은 체크포인트 파일명에 기록된
float32 정확도, TFLite는 본 패키지에서 2,000개 WAV로 재측정한 int8 양자화 정확도입니다.

| fold | checkpoint | accuracy(원본 float32) | accuracy(TFLite int8) |
| ---: | --- | ---: | ---: |
| 0 | `0_EF_ESC50_0.9075_model_B5` | 0.9075 | 0.8950 |
| 1 | `1_EF_ESC50_0.9000_model_B5` | 0.9000 | 0.8675 |
| 2 | `2_EF_ESC50_0.8975_model_B4` | 0.8975 | 0.8875 |
| 3 | `3_EF_ESC50_0.9100_model_B5` | 0.9100 | 0.9075 |
| 4 | `4_EF_ESC50_0.8850_model_B5` | 0.8850 | 0.8800 |
| mean | EfficientNetB4/B5 | 0.9000 | 0.8875 |

int8 양자화로 평균 약 −1.25%p의 정확도 손실이 있습니다.

## 6. 참고

`data/audio/ESC50/train/1..5`는 ESC-50 fold 구조입니다. 각 fold는 400개 WAV로 구성되어 총 2,000개 파일입니다.
`run.sh reproduce`는 feature pickle을 만들지 않고 fold별로 spectrogram을 즉시 계산해 평가합니다.

추론용 `models/*.tflite`는 저장소에 포함되며, 원본 HDF5와 오디오 데이터는 용량 때문에 별도로
배포/다운로드합니다. GitHub 업로드와 전체 복원·실행 절차는 `DEPLOY.md`를 참고하세요.
