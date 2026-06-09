"""Shared ESC-50 EfficientNet training pipeline.

The old `main*.py` scripts were almost identical copies with different default
GPU, batch-size, and feature options.  This module keeps the behavior in one
place so experiment entry points can stay small and readable.
"""

from __future__ import annotations

import argparse
import os
import pickle
import random
import re
import time
from dataclasses import dataclass, replace
from multiprocessing import Pool
from pathlib import Path

import librosa
import numpy as np
from tqdm import tqdm


SEED = 0
CLASS_COUNT = 50
DEFAULT_MODEL_DIR = "model"
DEFAULT_DATA_DIR = "data"
BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ExperimentConfig:
    """Runtime defaults for one ESC-50 experiment variant."""

    data_folder: str
    dataset_dir: str | None = None
    gpu: int = 0
    efficientnet_level: int = 0
    batch_size: int = 8
    extract: bool = False
    train: bool = True
    train_folds: bool = True
    predict: bool = True
    use_hpss: bool = True
    cpu_only: bool = False
    dense_l2: bool = True
    basic_sample_rate: int = 44100
    target_sample_rate: int = 44100
    n_fft: int = 1024
    n_mels: int = 128
    workers: int = 32
    epochs: int = 1000
    early_stop: int = 15
    learning_rate: float = 1e-4
    dropout: float = 0.5
    monitor: str = "val_accuracy"
    model_dir: str = DEFAULT_MODEL_DIR
    prediction_model_dir: str | None = None
    data_dir: str = DEFAULT_DATA_DIR
    base_dir: str = str(BASE_DIR)

    @property
    def hop_length(self) -> int:
        return self.n_fft // 2


def parse_args(defaults: ExperimentConfig) -> ExperimentConfig:
    parser = argparse.ArgumentParser(description="Train/evaluate an ESC-50 EfficientNet classifier.")
    parser.add_argument("--gpu", type=int, default=defaults.gpu, help="CUDA device index.")
    parser.add_argument("--ef", type=int, default=defaults.efficientnet_level, choices=range(8),
                        help="EfficientNet level: 0(B0) through 7(B7).")
    parser.add_argument("--data-folder", default=defaults.data_folder, help="Dataset folder name.")
    parser.add_argument("--dataset-dir", default=defaults.dataset_dir,
                        help="Audio dataset directory. Defaults to --data-folder.")
    parser.add_argument("--batch-size", type=int, default=defaults.batch_size)
    parser.add_argument("--epochs", type=int, default=defaults.epochs)
    parser.add_argument("--early-stop", type=int, default=defaults.early_stop)
    parser.add_argument("--workers", type=int, default=defaults.workers)
    parser.add_argument("--model-dir", default=defaults.model_dir)
    parser.add_argument("--prediction-model-dir", default=defaults.prediction_model_dir)
    parser.add_argument("--data-dir", default=defaults.data_dir)
    parser.add_argument("--base-dir", default=defaults.base_dir,
                        help="Base directory for relative dataset/data/model paths.")
    parser.add_argument("--learning-rate", type=float, default=defaults.learning_rate)
    parser.add_argument("--dropout", type=float, default=defaults.dropout)
    parser.add_argument("--extract", dest="extract", action="store_true", help="Extract features before training.")
    parser.add_argument("--no-extract", dest="extract", action="store_false")
    parser.add_argument("--train", dest="train", action="store_true", help="Load feature data and run train/predict.")
    parser.add_argument("--no-train", dest="train", action="store_false")
    parser.add_argument("--train-folds", dest="train_folds", action="store_true", help="Train all five folds.")
    parser.add_argument("--no-train-folds", dest="train_folds", action="store_false")
    parser.add_argument("--predict", dest="predict", action="store_true", help="Evaluate all five folds.")
    parser.add_argument("--no-predict", dest="predict", action="store_false")
    parser.add_argument("--hpss", dest="use_hpss", action="store_true",
                        help="Split harmonic/percussive channels before making mel features.")
    parser.add_argument("--no-hpss", dest="use_hpss", action="store_false")
    parser.add_argument("--cpu", dest="cpu_only", action="store_true", help="Force CPU execution.")
    parser.add_argument("--gpu-enabled", dest="cpu_only", action="store_false")
    parser.add_argument("--dense-l2", dest="dense_l2", action="store_true")
    parser.add_argument("--no-dense-l2", dest="dense_l2", action="store_false")
    parser.set_defaults(
        extract=defaults.extract,
        train=defaults.train,
        train_folds=defaults.train_folds,
        predict=defaults.predict,
        use_hpss=defaults.use_hpss,
        cpu_only=defaults.cpu_only,
        dense_l2=defaults.dense_l2,
    )
    args = parser.parse_args()

    return replace(
        defaults,
        gpu=args.gpu,
        efficientnet_level=args.ef,
        data_folder=args.data_folder,
        dataset_dir=args.dataset_dir,
        batch_size=args.batch_size,
        epochs=args.epochs,
        early_stop=args.early_stop,
        workers=args.workers,
        model_dir=args.model_dir,
        prediction_model_dir=args.prediction_model_dir,
        data_dir=args.data_dir,
        base_dir=args.base_dir,
        learning_rate=args.learning_rate,
        dropout=args.dropout,
        extract=args.extract,
        train=args.train,
        train_folds=args.train_folds,
        predict=args.predict,
        use_hpss=args.use_hpss,
        cpu_only=args.cpu_only,
        dense_l2=args.dense_l2,
    )


def configure_runtime(config: ExperimentConfig) -> None:
    """Set deterministic seeds and select the requested CUDA device."""

    np.random.seed(SEED)
    random.seed(SEED)
    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["CUDA_VISIBLE_DEVICES"] = "-1" if config.cpu_only else str(config.gpu)


def resolve_path(config: ExperimentConfig, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else Path(config.base_dir) / path


def feature_data_path(config: ExperimentConfig) -> Path:
    return resolve_path(config, config.data_dir) / f"{config.data_folder}{config.basic_sample_rate}_full.dat"


def dataset_train_dir(config: ExperimentConfig) -> Path:
    dataset_dir = config.dataset_dir or config.data_folder
    return resolve_path(config, dataset_dir) / "train"


def _parse_label_from_filename(file_name: str) -> int:
    """ESC-50 labels are stored in names like `1-100032-A-0.wav`."""

    parts = file_name.split("-")
    if len(parts) < 4:
        raise ValueError(f"Cannot parse ESC-50 label from filename: {file_name}")
    return int(parts[3].split(".")[0])


def _load_audio(path: str, config: ExperimentConfig) -> np.ndarray:
    try:
        y, sr = librosa.load(path, sr=config.basic_sample_rate, mono=True)
    except Exception as exc:
        raise IOError(f"Cannot read audio file: {path}") from exc

    if y.ndim > 1:
        y = librosa.to_mono(y)
    if sr != config.target_sample_rate:
        y = librosa.resample(
            y,
            orig_sr=sr,
            target_sr=config.target_sample_rate,
            res_type="kaiser_best",
        )
    return librosa.util.normalize(y, norm=np.inf, axis=None)


def _mel_db(y: np.ndarray, config: ExperimentConfig) -> np.ndarray:
    mel = librosa.feature.melspectrogram(
        y=y,
        sr=config.target_sample_rate,
        n_fft=config.n_fft,
        hop_length=config.hop_length,
        n_mels=config.n_mels,
    )
    return librosa.power_to_db(mel)


def extract_feature(task: tuple[str, str, ExperimentConfig]) -> tuple[np.ndarray, np.ndarray, str]:
    """Extract one 3-channel mel feature for multiprocessing workers."""

    audio_path, file_name, config = task
    label_index = _parse_label_from_filename(file_name)
    label = np.eye(CLASS_COUNT, dtype=int)[label_index]
    y = _load_audio(audio_path, config)

    if config.use_hpss:
        harmonic, percussive = librosa.effects.hpss(y)
        harmonic = librosa.util.normalize(harmonic, norm=np.inf, axis=None)
        percussive = librosa.util.normalize(percussive, norm=np.inf, axis=None)
    else:
        # The original NOCH experiment used the same waveform in all 3 channels.
        harmonic = y
        percussive = y

    channels = [_mel_db(y, config), _mel_db(harmonic, config), _mel_db(percussive, config)]
    stacked = np.stack(([channels[0]], [channels[1]], [channels[2]]), axis=3)
    stacked = librosa.util.normalize(stacked, norm=np.inf, axis=None)
    feature = np.reshape(stacked, (stacked.shape[1], stacked.shape[2], stacked.shape[3]))
    return feature.astype(np.float32), label, file_name


def _map_features(tasks: list[tuple[str, str, ExperimentConfig]], workers: int) -> list[tuple[np.ndarray, np.ndarray, str]]:
    if not tasks:
        return []

    worker_count = max(1, min(workers, len(tasks), os.cpu_count() or 1))
    if worker_count == 1:
        return [extract_feature(task) for task in tasks]

    with Pool(processes=worker_count) as pool:
        return pool.map(extract_feature, tasks, chunksize=1)


def extract_folds(config: ExperimentConfig) -> list[list[list]]:
    """Extract features from `data_folder/train/<fold>` and save a pickle file."""

    train_dir = dataset_train_dir(config)
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory does not exist: {train_dir}")

    all_data: list[list[list]] = []
    print("Data feature extraction start")

    for fold_index, fold_dir in enumerate(tqdm(list_fold_dirs(config))):
        fold_data = extract_fold(config, fold_index)
        feature_data, label_data, file_names = fold_data
        all_data.append(fold_data)

        print(
            f"\n\tFOLD: {fold_dir.name}"
            f"\tFile Count: {len(file_names)}"
            f"\tData Shape: {np.shape(feature_data)} {np.shape(label_data)}"
            f"\tAll Folds Shape: {np.shape(all_data)}"
        )

    path = feature_data_path(config)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(all_data, handle)
    print(f"Saved features: {path}")
    return all_data


def list_fold_dirs(config: ExperimentConfig) -> list[Path]:
    train_dir = dataset_train_dir(config)
    if not train_dir.exists():
        raise FileNotFoundError(f"Training directory does not exist: {train_dir}")
    return sorted(path for path in train_dir.iterdir() if path.is_dir())


def extract_fold(config: ExperimentConfig, fold: int, limit: int | None = None) -> list[list]:
    """Extract one fold into memory without writing the large feature pickle."""

    fold_dirs = list_fold_dirs(config)
    if fold < 0 or fold >= len(fold_dirs):
        raise IndexError(f"Fold index {fold} is out of range. Available folds: 0..{len(fold_dirs) - 1}")

    fold_dir = fold_dirs[fold]
    files = sorted(path for path in fold_dir.iterdir() if path.is_file())
    if limit is not None:
        files = files[:limit]
    tasks = [(str(path), path.name, config) for path in files]
    rows = _map_features(tasks, config.workers)
    return [
        [row[0] for row in rows],
        [row[1] for row in rows],
        [row[2] for row in rows],
    ]


def load_folds(config: ExperimentConfig) -> list[list[list]]:
    path = feature_data_path(config)
    if not path.exists():
        raise FileNotFoundError(
            f"Feature file not found: {path}. Run with --extract first or check --data-folder/--data-dir."
        )

    with path.open("rb") as handle:
        return pickle.load(handle)


def _efficientnet_constructor(level: int):
    import efficientnet.tfkeras as efn

    constructors = [
        efn.EfficientNetB0,
        efn.EfficientNetB1,
        efn.EfficientNetB2,
        efn.EfficientNetB3,
        efn.EfficientNetB4,
        efn.EfficientNetB5,
        efn.EfficientNetB6,
        efn.EfficientNetB7,
    ]
    return constructors[level]


def build_model(config: ExperimentConfig, class_count: int = CLASS_COUNT):
    """Create the EfficientNet classifier head used by the ESC-50 experiments."""

    import tensorflow as tf
    from tensorflow.keras import regularizers
    from tensorflow.keras.layers import Dense, Dropout, Softmax
    from tensorflow.keras.models import Model
    from tensorflow.keras.optimizers import Adam

    base_model = _efficientnet_constructor(config.efficientnet_level)(
        weights="noisy-student",
        include_top=False,
        pooling="avg",
    )
    dense_kwargs = {}
    if config.dense_l2:
        dense_kwargs["kernel_regularizer"] = regularizers.l2(1e-5)

    x = Dropout(config.dropout)(base_model.output)
    x = Dense(units=class_count, **dense_kwargs)(x)
    output = Softmax()(x)
    model = Model(inputs=base_model.input, outputs=output)

    model.compile(
        optimizer=Adam(learning_rate=config.learning_rate),
        loss="categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def split_fold(full_data: list[list[list]], count: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    train_data: list[np.ndarray] = []
    train_label: list[np.ndarray] = []
    test_data: list[np.ndarray] = []
    test_label: list[np.ndarray] = []

    for fold_index, fold in enumerate(full_data):
        if fold_index == count:
            test_data.extend(fold[0])
            test_label.extend(fold[1])
        else:
            train_data.extend(fold[0])
            train_label.extend(fold[1])

    return (
        np.asarray(train_data),
        np.asarray(train_label),
        np.asarray(test_data),
        np.asarray(test_label),
    )


def checkpoint_path(config: ExperimentConfig, fold: int) -> Path:
    return resolve_path(config, config.model_dir) / (
        f"{fold}_{config.data_folder}_{{val_accuracy:.4f}}_model_B{config.efficientnet_level}.hdf5"
    )


# Inference formats we know how to load, ordered by preference. TFLite is the
# small, dependency-light default; HDF5 is the original Keras checkpoint.
MODEL_EXTENSIONS = (".tflite", ".hdf5")


def prediction_path(config: ExperimentConfig, fold: int) -> Path:
    model_dir = config.prediction_model_dir or config.model_dir
    model_dir_path = resolve_path(config, model_dir)

    def score(path: Path) -> tuple[float, str]:
        match = re.search(rf"^{fold}_{re.escape(config.data_folder)}_([0-9.]+)_model_B", path.name)
        return (float(match.group(1)) if match else -1.0, path.name)

    fallback = model_dir_path / f"{fold}_{config.data_folder}_model{MODEL_EXTENSIONS[0]}"
    for ext in MODEL_EXTENSIONS:
        exact_path = model_dir_path / f"{fold}_{config.data_folder}_model{ext}"
        if exact_path.exists():
            return exact_path

        candidates = sorted(model_dir_path.glob(f"{fold}_{config.data_folder}_*_model_B*{ext}"))
        if not candidates:
            candidates = sorted(model_dir_path.glob(f"{fold}_{config.data_folder}_*{ext}"))
        if candidates:
            return max(candidates, key=score)

    return fallback


def _tflite_interpreter_cls():
    """Prefer the lightweight tflite-runtime, fall back to full TensorFlow."""

    try:
        from tflite_runtime.interpreter import Interpreter
    except ImportError:
        import tensorflow as tf

        Interpreter = tf.lite.Interpreter
    return Interpreter


class TFLitePredictor:
    """Keras-like wrapper around a TFLite interpreter.

    Exposes ``predict(x, batch_size=...)`` returning class probabilities, so a
    quantized ``.tflite`` model can be swapped in wherever a loaded Keras model
    was used.  The interpreter input is resized per batch, which works for the
    fixed-length ESC-50 spectrograms (only the batch dimension varies).
    """

    def __init__(self, model_path: Path):
        interpreter_cls = _tflite_interpreter_cls()
        self.interpreter = interpreter_cls(model_path=str(model_path))
        self.input_detail = self.interpreter.get_input_details()[0]
        self.output_detail = self.interpreter.get_output_details()[0]
        self._allocated_shape: tuple[int, ...] | None = None

    def _ensure_shape(self, shape: tuple[int, ...]) -> None:
        if self._allocated_shape != tuple(shape):
            self.interpreter.resize_tensor_input(self.input_detail["index"], list(shape))
            self.interpreter.allocate_tensors()
            self._allocated_shape = tuple(shape)

    def predict(self, x, batch_size: int = 32, verbose: int = 0):
        x = np.asarray(x, dtype=np.float32)
        outputs = []
        for start in range(0, len(x), batch_size):
            batch = x[start:start + batch_size]
            self._ensure_shape(batch.shape)
            self.interpreter.set_tensor(self.input_detail["index"], batch)
            self.interpreter.invoke()
            outputs.append(np.array(self.interpreter.get_tensor(self.output_detail["index"])))
        return np.concatenate(outputs, axis=0)


def load_saved_model(model_path: Path):
    """Load saved EfficientNet models from old and TF2/Keras HDF5 formats."""

    import tensorflow as tf
    from tensorflow.keras.layers import Dropout
    from tensorflow.keras.models import load_model

    custom_objects = {"FixedDropout": Dropout}
    try:
        return load_model(str(model_path), custom_objects=custom_objects, compile=False)
    except (TypeError, ValueError) as exc:
        version = getattr(tf, "__version__", "unknown")
        raise RuntimeError(
            "Could not load the saved HDF5 model in this TensorFlow environment. "
            f"Current TensorFlow is {version}; the HDF5 files were saved with a Keras 2.x format. "
            "Load the bundled .tflite models instead, or convert the HDF5 with "
            "TF_USE_LEGACY_KERAS=1 (tf_keras) as code/convert_to_tflite.py does."
        ) from exc


def load_predictor(model_path: Path):
    """Load either a quantized ``.tflite`` model or a Keras ``.hdf5`` checkpoint."""

    model_path = Path(model_path)
    if model_path.suffix == ".tflite":
        return TFLitePredictor(model_path)
    return load_saved_model(model_path)


def train_fold(full_data: list[list[list]], fold: int, config: ExperimentConfig) -> None:
    import gc
    import tensorflow as tf
    from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint

    tf.keras.backend.clear_session()
    x_train, y_train, x_test, y_test = split_fold(full_data, fold)

    print("\nTraining process start")
    print("train_data_shape:", np.shape(x_train), "test_data_shape:", np.shape(x_test))

    model = build_model(config)
    model_path = checkpoint_path(config, fold)
    model_path.parent.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            filepath=str(model_path),
            monitor=config.monitor,
            verbose=1,
            mode="max",
            save_best_only=True,
        ),
        EarlyStopping(
            monitor=config.monitor,
            patience=config.early_stop,
            verbose=1,
            mode="max",
            restore_best_weights=True,
        ),
    ]
    model.fit(
        x_train,
        y_train,
        batch_size=config.batch_size,
        epochs=config.epochs,
        callbacks=callbacks,
        verbose=1,
        shuffle=True,
        validation_data=(x_test, y_test),
    )

    tf.keras.backend.clear_session()
    del model
    gc.collect()


def predict_fold(full_data: list[list[list]], fold: int, config: ExperimentConfig) -> float:
    import gc
    import tensorflow as tf

    tf.keras.backend.clear_session()
    _, _, x_test, y_test = split_fold(full_data, fold)

    model_path = prediction_path(config, fold)
    print("\nPrediction process start")
    print("Prediction model:", model_path)
    model = load_predictor(model_path)
    y_prob = model.predict(x_test, batch_size=config.batch_size, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)
    result = float(np.mean(y_pred == y_true))

    tf.keras.backend.clear_session()
    del model
    gc.collect()
    return result


def run_training_and_prediction(full_data: list[list[list]], config: ExperimentConfig) -> None:
    if config.train_folds:
        for fold in range(len(full_data)):
            train_fold(full_data, fold, config)

    if config.predict:
        results: list[float] = []
        process_time: list[float] = []
        for fold in range(len(full_data)):
            start_time = time.time()
            results.append(predict_fold(full_data, fold, config))
            process_time.append(time.time() - start_time)

        print()
        for fold, score in enumerate(results):
            print(f"FOLD{fold} result {score}\tProcess time: {process_time[fold]}")
        print("\nTOTAL RESULT AVG:", np.mean(results))


def describe_config(config: ExperimentConfig) -> None:
    feature_mode = "mel+hpss" if config.use_hpss else "mel-only copied to 3 channels"
    device = "CPU" if config.cpu_only else f"GPU {config.gpu}"
    print(
        f"Experiment: {config.data_folder}, EF-B{config.efficientnet_level}, "
        f"batch={config.batch_size}, feature={feature_mode}, device={device}"
    )


def run_experiment(defaults: ExperimentConfig) -> None:
    config = parse_args(defaults)
    configure_runtime(config)
    describe_config(config)

    full_data = extract_folds(config) if config.extract else None
    if config.train:
        full_data = full_data if full_data is not None else load_folds(config)
        run_training_and_prediction(full_data, config)
