"""Convert the saved ESC-50 EfficientNet HDF5 checkpoints to TFLite.

The checked-in ``models/*.hdf5`` files are Keras 2.4 checkpoints saved by the
``efficientnet`` (qubvel) package.  About two-thirds of each file is unused Adam
optimizer state, and the weights themselves are stored as float32.  This script
loads each model with the legacy Keras 2 loader (``tf_keras``) and writes a much
smaller TFLite model using dynamic-range int8 quantization (int8 weights, float
activations).  No representative dataset is required.

Typical reduction: B5 345 MB -> ~30 MB, B4 214 MB -> ~19 MB.

Run inside the ``torch`` conda env (TF 2.18 + tf_keras 2.18):

    set TF_USE_LEGACY_KERAS=1
    python code/convert_to_tflite.py --model-dir models --out-dir models

Loading the resulting ``.tflite`` files for inference needs only TensorFlow's
``tf.lite.Interpreter`` (or ``tflite-runtime``) -- not tf_keras or efficientnet.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path

# The saved checkpoints are Keras 2.x H5 files; force the legacy Keras loader
# before TensorFlow imports its bundled Keras 3.
os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

BASE_DIR = Path(__file__).resolve().parent.parent


def _resolve(path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else BASE_DIR / path


def _load_legacy_model(model_path: Path):
    """Load a Keras 2.4 EfficientNet HDF5 checkpoint via tf_keras."""

    from tf_keras.layers import Dropout
    from tf_keras.models import load_model

    # FixedDropout (from the efficientnet package) behaves exactly like Dropout
    # at inference time, so we can safely alias it.
    return load_model(str(model_path), custom_objects={"FixedDropout": Dropout}, compile=False)


def convert_one(model_path: Path, out_path: Path, quant: str = "dynamic_int8") -> tuple[int, int]:
    """Convert one HDF5 checkpoint to a TFLite model.

    quant:
      - "dynamic_int8": int8 weights, float activations (smallest, small accuracy loss).
      - "float16":      float16 weights (~2x of int8, near-lossless accuracy).
      - "none":         plain float32 TFLite (no quantization).
    """

    import tensorflow as tf

    model = _load_legacy_model(model_path)
    converter = tf.lite.TFLiteConverter.from_keras_model(model)

    if quant == "dynamic_int8":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
    elif quant == "float16":
        converter.optimizations = [tf.lite.Optimize.DEFAULT]
        converter.target_spec.supported_types = [tf.float16]
    elif quant == "none":
        pass
    else:
        raise ValueError(f"Unknown quant mode: {quant}")

    tflite_model = converter.convert()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(tflite_model)

    tf.keras.backend.clear_session()
    return model_path.stat().st_size, out_path.stat().st_size


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Convert ESC-50 HDF5 checkpoints to TFLite.")
    parser.add_argument("--model-dir", default="models", help="Directory with the *.hdf5 checkpoints.")
    parser.add_argument("--out-dir", default="models", help="Directory to write the *.tflite files.")
    parser.add_argument("--pattern", default="*.hdf5", help="Glob for source checkpoints.")
    parser.add_argument("--quant", default="dynamic_int8",
                        choices=["dynamic_int8", "float16", "none"],
                        help="Quantization mode (default: dynamic_int8).")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_dir = _resolve(args.model_dir)
    out_dir = _resolve(args.out_dir)

    sources = sorted(model_dir.glob(args.pattern))
    if not sources:
        raise FileNotFoundError(f"No checkpoints matching {args.pattern} in {model_dir}")

    total_src = total_dst = 0
    print(f"Converting {len(sources)} checkpoint(s) -> TFLite (quant={args.quant})\n")
    for src in sources:
        dst = out_dir / (src.stem + ".tflite")
        src_bytes, dst_bytes = convert_one(src, dst, quant=args.quant)
        total_src += src_bytes
        total_dst += dst_bytes
        print(
            f"  {src.name}\n"
            f"    -> {dst.name}  "
            f"{src_bytes / 1e6:8.1f} MB -> {dst_bytes / 1e6:6.1f} MB  "
            f"({src_bytes / dst_bytes:5.1f}x smaller)"
        )

    print(
        f"\nTotal: {total_src / 1e6:.1f} MB -> {total_dst / 1e6:.1f} MB "
        f"({total_src / total_dst:.1f}x smaller)"
    )


if __name__ == "__main__":
    main()
