#!/usr/bin/env python3
"""Generate a fine-tuning sweep by scanning existing log run directories.

Each generated experiment loads the run's saved args.yaml and explicitly
reuses its current directory through output_run_dir. This remains valid when
run directories have been manually renamed. Source runs may have stage=all;
generated experiments always run only the fine-tuning stage.
"""

import argparse
import os
from pathlib import Path

import yaml


class NoAliasDumper(yaml.SafeDumper):
    def ignore_aliases(self, data):
        return True


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "log_dirs",
        nargs="+",
        help="Directories containing run folders with args.yaml files.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Generated sweep YAML path.",
    )
    parser.add_argument(
        "--name_contains",
        default="",
        help="Only include run directory names containing this text.",
    )
    parser.add_argument("--model_arch", default="")
    parser.add_argument(
        "--source_stage",
        "--stage",
        dest="source_stage",
        default="",
        help="Optional source args.yaml stage filter. Generated runs are always finetune.",
    )
    parser.add_argument(
        "--finetune_method",
        choices=["train", "knn"],
        default="",
        help=(
            "Optional fine-tuning method filter. Without this option, each "
            "run keeps the method saved in its args.yaml."
        ),
    )
    parser.add_argument("--finetune_shot", type=int)
    parser.add_argument("--knn_reference_split", default="")
    parser.add_argument(
        "--finetune_data_ids",
        nargs="+",
        help=(
            "Replace the saved fine-tuning dataset list, for example "
            "--finetune_data_ids NEW_DATASET."
        ),
    )
    return parser


def load_args(path):
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file)
    return data if isinstance(data, dict) else {}


def matches(saved_args, run_dir, args):
    if args.name_contains and args.name_contains not in run_dir.name:
        return False
    filters = {
        "model_arch": (args.model_arch, ""),
        "stage": (args.source_stage, ""),
        "finetune_method": (args.finetune_method, "train"),
        "knn_reference_split": (args.knn_reference_split, "val"),
    }
    for key, (expected, default) in filters.items():
        if expected and str(saved_args.get(key, default)) != expected:
            return False
    if (
        args.finetune_shot is not None
        and int(saved_args.get("finetune_shot", 0)) != args.finetune_shot
    ):
        return False
    return True


def display_path(path, start):
    return Path(os.path.relpath(str(path), str(start))).as_posix()


def resolve_pretrained_path(saved_args, run_dir):
    configured = str(saved_args.get("pretrained_path", "") or "").strip()
    if configured:
        return configured

    checkpoint = run_dir / "pretrain" / "best_pretrain.pt"
    if checkpoint.is_file():
        return display_path(checkpoint, Path.cwd().resolve())

    raise ValueError(
        "No pretrained_path in %s and no checkpoint found at %s"
        % (run_dir / "args.yaml", checkpoint)
    )


def collect_runs(args, output_path):
    runs = []
    seen_names = set()
    output_parent = output_path.parent.resolve()
    cwd = Path.cwd().resolve()

    for log_dir_text in args.log_dirs:
        log_dir = Path(log_dir_text).resolve()
        for args_path in sorted(log_dir.glob("*/args.yaml")):
            run_dir = args_path.parent
            saved_args = load_args(args_path)
            if not matches(saved_args, run_dir, args):
                continue

            name = run_dir.name
            if name in seen_names:
                raise ValueError("Duplicate run directory name: %s" % name)
            seen_names.add(name)

            overrides = {
                "config": display_path(args_path, output_parent),
                "output_run_dir": display_path(run_dir, cwd),
                "stage": "finetune",
                "finetune_method": str(
                    saved_args.get("finetune_method", "train")
                ),
                "finetune_dataset_subdirs": True,
                "pretrained_path": resolve_pretrained_path(saved_args, run_dir),
                "pretrained_run": "",
            }
            if args.finetune_data_ids:
                overrides["finetune_data_ids"] = args.finetune_data_ids

            runs.append({"name": name, "overrides": overrides})
    return runs


def main():
    args = build_parser().parse_args()
    output_path = Path(args.output)
    runs = collect_runs(args, output_path)
    if not runs:
        raise SystemExit("No matching log runs found.")

    document = {
        "base": {
            "stage": "finetune",
            "finetune_dataset_subdirs": True,
        },
        "experiments": runs,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        file.write(
            "# Generated from existing log directories. Each run reuses its "
            "explicit output_run_dir.\n"
        )
        yaml.dump(
            document,
            file,
            Dumper=NoAliasDumper,
            sort_keys=False,
            allow_unicode=True,
        )
    print("Saved %d runs to %s" % (len(runs), output_path))


if __name__ == "__main__":
    main()
