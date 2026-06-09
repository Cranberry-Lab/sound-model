"""Reproduce saved ESC-50 fold results from `out_model/best`.

This script evaluates the bundled HDF5 models directly against
`ESC50/train/<fold>` audio files.  It avoids creating a huge feature pickle, so
it is the quickest way to verify that the checked-in models can be reproduced.
"""

from __future__ import annotations

import argparse
import gc
from dataclasses import replace

import numpy as np

from esc50_pipeline import (
    ExperimentConfig,
    configure_runtime,
    extract_fold,
    load_predictor,
    prediction_path,
)


DEFAULT_CONFIG = ExperimentConfig(
    data_folder="EF_ESC50",
    dataset_dir="ESC50",
    gpu=0,
    batch_size=32,
    extract=False,
    train=False,
    train_folds=False,
    predict=True,
    use_hpss=True,
    cpu_only=True,
    model_dir="out_model/best",
    prediction_model_dir="out_model/best",
    workers=8,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate out_model/best ESC-50 checkpoints.")
    parser.add_argument("--folds", type=int, nargs="*", default=[0, 1, 2, 3, 4],
                        help="Zero-based fold indexes to evaluate. Default: all folds.")
    parser.add_argument("--limit", type=int, default=None,
                        help="Optional per-fold file limit for a quick smoke test.")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_CONFIG.batch_size)
    parser.add_argument("--workers", type=int, default=DEFAULT_CONFIG.workers)
    parser.add_argument("--gpu", type=int, default=DEFAULT_CONFIG.gpu)
    parser.add_argument("--gpu-enabled", action="store_true", help="Use CUDA_VISIBLE_DEVICES instead of CPU mode.")
    parser.add_argument("--data-folder", default=DEFAULT_CONFIG.data_folder,
                        help="Experiment/model prefix used in checkpoint names.")
    parser.add_argument("--dataset-dir", default=DEFAULT_CONFIG.dataset_dir,
                        help="Directory containing train/1..5 audio folds.")
    parser.add_argument("--model-dir", default=DEFAULT_CONFIG.model_dir,
                        help="Directory containing saved fold HDF5 models.")
    parser.add_argument("--base-dir", default=DEFAULT_CONFIG.base_dir)
    return parser.parse_args()


def evaluate_fold(config: ExperimentConfig, fold: int, limit: int | None) -> float:
    import tensorflow as tf

    fold_data = extract_fold(config, fold, limit=limit)
    x_test = np.asarray(fold_data[0], dtype=np.float32)
    y_test = np.asarray(fold_data[1])
    file_names = fold_data[2]

    model_path = prediction_path(config, fold)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found for fold {fold}: {model_path}")

    print(f"\nFold {fold}: {len(file_names)} files")
    print(f"Model: {model_path}")
    model = load_predictor(model_path)
    y_prob = model.predict(x_test, batch_size=config.batch_size, verbose=0)
    y_pred = np.argmax(y_prob, axis=1)
    y_true = np.argmax(y_test, axis=1)
    score = float(np.mean(y_pred == y_true))
    print(f"Accuracy: {score:.4f}")

    tf.keras.backend.clear_session()
    del model
    gc.collect()
    return score


def main() -> None:
    args = parse_args()
    config = replace(
        DEFAULT_CONFIG,
        data_folder=args.data_folder,
        dataset_dir=args.dataset_dir,
        model_dir=args.model_dir,
        prediction_model_dir=args.model_dir,
        batch_size=args.batch_size,
        workers=args.workers,
        gpu=args.gpu,
        cpu_only=not args.gpu_enabled,
        base_dir=args.base_dir,
    )
    configure_runtime(config)

    scores = [evaluate_fold(config, fold, args.limit) for fold in args.folds]
    print("\nSummary")
    for fold, score in zip(args.folds, scores):
        print(f"FOLD{fold}: {score:.4f}")
    print(f"AVG: {np.mean(scores):.4f}")


if __name__ == "__main__":
    main()

