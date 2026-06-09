"""Unified ESC-50 experiment entry point.

The old `main.py`, `main1.py`, `main2.py`, `main3.py`, and
`prediction_test.py` only differed by default settings.  Use `--profile` to
select those defaults, then pass any normal pipeline option such as `--ef`,
`--gpu`, `--batch-size`, `--extract`, or `--no-train`.
"""

from __future__ import annotations

import argparse
import sys
from collections import OrderedDict

from esc50_pipeline import ExperimentConfig, run_experiment


PROFILES = OrderedDict(
    [
        (
            "ef-gpu1",
            ExperimentConfig(
                data_folder="EF_ESC50",
                dataset_dir="ESC50",
                gpu=1,
                batch_size=8,
                extract=False,
                train=True,
                train_folds=True,
                predict=True,
                use_hpss=True,
                model_dir="out_model",
                prediction_model_dir="out_model/best",
            ),
        ),
        (
            "ef-gpu2",
            ExperimentConfig(
                data_folder="EF_ESC50",
                dataset_dir="ESC50",
                gpu=2,
                batch_size=16,
                extract=False,
                train=True,
                train_folds=True,
                predict=True,
                use_hpss=True,
                model_dir="out_model",
                prediction_model_dir="out_model/best",
            ),
        ),
        (
            "ef-gpu3",
            ExperimentConfig(
                data_folder="EF_ESC50",
                dataset_dir="ESC50",
                gpu=3,
                batch_size=24,
                extract=False,
                train=True,
                train_folds=True,
                predict=True,
                use_hpss=True,
                model_dir="out_model",
                prediction_model_dir="out_model/best",
            ),
        ),
        (
            "noch-gpu0",
            ExperimentConfig(
                data_folder="NOCH_EF_ESC50",
                dataset_dir="ESC50",
                gpu=0,
                batch_size=20,
                extract=True,
                train=True,
                train_folds=True,
                predict=True,
                use_hpss=False,
                model_dir="out_model",
                prediction_model_dir="out_model/best",
            ),
        ),
        (
            "prediction-test",
            ExperimentConfig(
                data_folder="TEST_EF_ESC50",
                dataset_dir="ESC50",
                batch_size=32,
                extract=True,
                train=False,
                train_folds=False,
                predict=False,
                use_hpss=True,
                cpu_only=True,
                dense_l2=False,
                prediction_model_dir="test_model",
            ),
        ),
    ]
)

PROFILE_ALIASES = {
    "main1": "ef-gpu1",
    "main2": "ef-gpu2",
    "main3": "ef-gpu3",
    "main": "noch-gpu0",
    "noch": "noch-gpu0",
    "test": "prediction-test",
}


def parse_launcher_args() -> tuple[ExperimentConfig, list[str]]:
    parser = argparse.ArgumentParser(
        description="Run one unified ESC-50 experiment profile.",
        epilog=(
            "Examples:\n"
            "  python main.py --profile ef-gpu2 --ef 5 --no-extract\n"
            "  python main.py --profile noch-gpu0 --ef 0\n"
            "  python main.py --profile ef-gpu1 --pipeline-help"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--profile",
        default="ef-gpu1",
        choices=list(PROFILES.keys()) + list(PROFILE_ALIASES.keys()),
        help="Default experiment settings to use.",
    )
    parser.add_argument("--list-profiles", action="store_true", help="Print profile defaults and exit.")
    parser.add_argument("--pipeline-help", action="store_true", help="Show all lower-level pipeline options.")

    launcher_args, pipeline_args = parser.parse_known_args()
    profile_name = PROFILE_ALIASES.get(launcher_args.profile, launcher_args.profile)
    config = PROFILES[profile_name]

    if launcher_args.list_profiles:
        for name, profile in PROFILES.items():
            feature_mode = "hpss" if profile.use_hpss else "no-hpss"
            print(
                f"{name}: data_folder={profile.data_folder}, dataset_dir={profile.dataset_dir}, "
                f"gpu={profile.gpu}, batch={profile.batch_size}, extract={profile.extract}, "
                f"train={profile.train}, predict={profile.predict}, feature={feature_mode}"
            )
        raise SystemExit(0)

    if launcher_args.pipeline_help:
        pipeline_args.append("--help")

    return config, pipeline_args


def main() -> None:
    config, pipeline_args = parse_launcher_args()
    sys.argv = [sys.argv[0], *pipeline_args]
    run_experiment(config)


if __name__ == "__main__":
    main()

