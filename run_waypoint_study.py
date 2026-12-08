"""Prepare UAV-Flow features or run the waypoint imitation study."""

import argparse
from dataclasses import replace
import json
from pathlib import Path

from waypoint_imitation.config import Config


def parse_args(argv=None):
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--output", type=Path, required=True, help="Writable output directory")
    common.add_argument("--scratch", type=Path, required=True, help="Writable data and model cache")
    common.add_argument("--previous", type=Path, help="Saved output for the same stage")
    common.add_argument("--device", default="cuda:0")
    common.add_argument("--session-hours", type=float, default=11.5)
    common.add_argument("--no-download", action="store_true")

    parser = argparse.ArgumentParser(description=__doc__)
    stages = parser.add_subparsers(dest="stage", required=True)
    prepare = stages.add_parser("prepare", parents=[common], help="Cache frozen visual features")
    prepare.add_argument("--parquet", type=Path, help="Local copy of the official parquet shards")
    prepare.add_argument("--vision-checkpoint", type=Path, help="Local official V-JEPA 2.1 checkpoint")
    study = stages.add_parser("study", parents=[common], help="Train and evaluate the paper variants")
    study.add_argument("--features", type=Path, required=True, help="Complete feature cache")
    study.add_argument("--seed", type=int, help="Restrict the study to one seed")
    study.add_argument("--variants", nargs="+", help="Restrict the study to the listed variants")
    study.add_argument("--smoke", action="store_true", help="One epoch on ten episodes")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    common = dict(
        output_root=str(args.output.resolve()),
        temp_root=str(args.scratch.resolve()),
        device=args.device,
        session_hours=args.session_hours,
        allow_download=not args.no_download,
    )
    if args.stage == "prepare":
        from waypoint_imitation.checkpoint_compatibility import source_matches
        from waypoint_imitation.pipeline import restore_output, run
        from waypoint_imitation.util import source_identity

        cfg = Config(
            **common,
            resume_root=str(args.previous.resolve()) if args.previous else "",
            local_parquet_root=str(args.parquet.resolve()) if args.parquet else "",
            vjepa_weights=str(args.vision_checkpoint.resolve()) if args.vision_checkpoint else "",
            feature_min_batch_size=32,
        )
        if cfg.resume_root and cfg.resume_root != cfg.output_root:
            previous = Path(cfg.resume_root)
            output = Path(cfg.output_root)
            if output.is_relative_to(previous) or previous.is_relative_to(output):
                raise ValueError("Use separate directories for the saved input and writable output.")
            identity = previous / "code_identity.json"
            if not identity.is_file() or not source_matches(json.loads(identity.read_text()), source_identity()):
                raise ValueError("Continue preparation with the release that created the saved output.")
            # Restore before the pipeline writes new session metadata.
            restore_output(cfg)
            cfg = replace(cfg, resume_root=cfg.output_root)
        status = run(cfg, stage="prepare", mode="resume" if args.previous else "fresh")
        if status["status"] == "prepared":
            print("Attach this feature cache for the study stage.")
        elif status["status"] == "paused":
            print("Attach this saved output to continue the prepare stage.")
        return status

    from waypoint_imitation.closeout import VARIANTS, run
    from waypoint_imitation.util import stop_on_signal

    cfg = Config(
        **common,
        cached_data_root=str(args.features.resolve()),
        epochs=1 if args.smoke else 20,
        batch_size=512,
        task_min_batch_size=32,
        feature_min_batch_size=32,
        checkpoint_steps=25,
    )
    with stop_on_signal() as stop:
        return run(
            cfg,
            smoke=args.smoke,
            seed=args.seed,
            variants=tuple(args.variants) if args.variants else VARIANTS,
            previous=args.previous.resolve() if args.previous else None,
            stop_check=stop,
        )


if __name__ == "__main__":
    main()
