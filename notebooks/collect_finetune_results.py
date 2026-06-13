#!/usr/bin/env python3
"""Collect finetune final_result.txt files for selected experiment runs.

Examples:
  python notebooks/collect_finetune_results.py --model_arch timefreq
  python notebooks/collect_finetune_results.py --run_names ab_base ab_no_freq_tail
  python notebooks/collect_finetune_results.py --run_names sens_ --match_mode prefix --csv results.csv
  python notebooks/collect_finetune_results.py --exclude_datasets WT PU
"""

import argparse
import csv
import math
import re
from pathlib import Path

try:
    import yaml
except ImportError:  # pragma: no cover
    yaml = None


METRIC_KEYS = [
    "best_val_macro_f1",
    "test_accuracy",
    "test_macro_f1",
    "test_loss",
]

ARG_KEYS = [
    "data_normalize",
    "time_data_normalize",
    "freq_fft_source_normalize",
    "freq_data_normalize",
    "freq_tail_stats",
    "freq_position_encoding",
    "time_patch_attention",
    "time_self_contrast_weight",
    "freq_self_contrast_weight",
]

DATASET_STATS_ORDER = [
    "PU",
    "SEU_Bearing",
    "SEU_Gear",
    "SDUST_Bearing",
    "SDUST_Gear",
    "WT",
    "MCC5",
    "ALL_datasets",
]

DATASET_STATS_ALIASES = {
    "MCC5-THU-Motor": "MCC5",
    "ALL_DATASETS": "ALL_datasets",
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log_root", default="log", help="Log root directory.")
    parser.add_argument(
        "--model_arch",
        default="unifault",
        help="timefreq,TF_ProFM, unifault,Model arch folder to search. Use 'all' to search all arch folders.",
    )
    parser.add_argument(
        "--run_names",
        nargs="*",
        default=["unifault_default"],
        help="timefreq,tf_profm, unifault, Run names/prefixes/fragments to include. Empty means all matched runs.",
    )
    parser.add_argument(
        "--match_mode",
        choices=["prefix", "exact", "contains"],
        default="prefix",
        help="How --run_names are matched against run dirs and args.yaml run_name.",
    )
    parser.add_argument(
        "--no_legacy_tpfft",
        action="store_true",
        help="Do not also search log/TPFFT for old runs.",
    )
    parser.add_argument(
        "--exclude_datasets",
        nargs="*",
        default=[],
        help=(
            "Dataset names to exclude from results, summaries, and CSV output. "
            "Names are matched exactly, for example: --exclude_datasets WT PU."
        ),
    )
    parser.add_argument(
        "--dataset_stats",
        "--datasets_stats",
        dest="dataset_stats",
        action="store_true",
        help=(
            "Print only test-accuracy mean/sample-standard-deviation for each dataset "
            "across runs. ALL_DATASETS first averages datasets within each "
            "run, then reports mean/sample-standard-deviation across runs."
        ),
    )
    parser.add_argument(
        "--dataset_stats_csv",
        default="",
        help="Optional CSV output path for --dataset_stats rows.",
    )
    parser.add_argument("--csv", default="", help="Optional CSV output path.")
    return parser.parse_args()


def coerce_value(value):
    value = value.strip()
    if value in {"True", "False"}:
        return value == "True"
    try:
        if re.fullmatch(r"[-+]?\d+", value):
            return int(value)
        return float(value)
    except ValueError:
        return value


def parse_kv_file(path):
    values = {}
    text = path.read_text(encoding="utf-8", errors="replace")
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, raw_value = line.split(":", 1)
        key = key.strip()
        if key:
            values[key] = coerce_value(raw_value)

    match = re.search(
        r"loss\s+([-+0-9.eE]+)\s+acc\s+([-+0-9.eE]+)\s+f1\s+([-+0-9.eE]+)",
        text,
    )
    if match:
        values.setdefault("test_loss", float(match.group(1)))
        values.setdefault("test_accuracy", float(match.group(2)))
        values.setdefault("test_macro_f1", float(match.group(3)))
    return values


def read_yaml(path):
    if not path.exists() or yaml is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    return data if isinstance(data, dict) else {}


def arch_dirs(log_root, model_arch, include_legacy):
    roots = [Path(log_root)]
    if include_legacy:
        legacy = Path(log_root) / "TPFFT"
        if legacy not in roots:
            roots.append(legacy)

    seen = set()
    for root in roots:
        if not root.exists():
            continue
        if model_arch == "all":
            candidates = [p for p in root.iterdir() if p.is_dir()]
        else:
            candidates = [root / model_arch]
        for candidate in candidates:
            if not candidate.exists() or not candidate.is_dir():
                continue
            resolved = candidate.resolve()
            if resolved in seen:
                continue
            seen.add(resolved)
            yield candidate


def matches_run(run_dir, args, targets, mode):
    if not targets:
        return True
    fields = [run_dir.name, str(args.get("run_name", ""))]
    for target in targets:
        if mode == "exact" and any(field == target for field in fields):
            return True
        if mode == "prefix" and any(field.startswith(target) for field in fields):
            return True
        if mode == "contains" and any(target in field for field in fields):
            return True
    return False


def dataset_name(result_path, run_dir):
    rel = result_path.relative_to(run_dir / "finetune")
    if len(rel.parts) == 1:
        return "default"
    return rel.parts[0]


def load_run_args(run_dir):
    args = read_yaml(run_dir / "args.yaml")
    if args:
        return args
    result_files = sorted((run_dir / "finetune").glob("**/final_result.txt"))
    if result_files:
        return parse_kv_file(result_files[0])
    return {}


def collect(
    log_root,
    model_arch,
    run_names,
    match_mode,
    include_legacy,
    exclude_datasets=None,
):
    rows = []
    seen_runs = set()
    excluded = set(exclude_datasets or [])
    for arch_dir in arch_dirs(log_root, model_arch, include_legacy):
        for run_dir in sorted(p for p in arch_dir.iterdir() if p.is_dir()):
            if not (run_dir / "finetune").exists():
                continue
            resolved = run_dir.resolve()
            if resolved in seen_runs:
                continue
            seen_runs.add(resolved)

            args = load_run_args(run_dir)
            if not matches_run(run_dir, args, run_names, match_mode):
                continue

            for result_path in sorted((run_dir / "finetune").glob("**/final_result.txt")):
                dataset = dataset_name(result_path, run_dir)
                if dataset in excluded:
                    continue
                metrics = parse_kv_file(result_path)
                row = {
                    "run_name": args.get("run_name", metrics.get("run_name", run_dir.name)),
                    "run_dir": run_dir.name,
                    "dataset": dataset,
                    "result_path": str(result_path),
                }
                for key in METRIC_KEYS:
                    row[key] = metrics.get(key, "")
                for key in ARG_KEYS:
                    row[key] = args.get(key, metrics.get(key, ""))
                rows.append(row)
    return rows


def mean(values):
    nums = [float(value) for value in values if value != ""]
    return sum(nums) / len(nums) if nums else ""


def numeric_values(values):
    return [float(value) for value in values if value != ""]


def sample_variance(nums):
    if len(nums) < 2:
        return ""
    avg = sum(nums) / len(nums)
    return sum((value - avg) ** 2 for value in nums) / (len(nums) - 1)


def sample_std(nums):
    variance = sample_variance(nums)
    return math.sqrt(variance) if variance != "" else ""


def summarize(rows):
    grouped = {}
    for row in rows:
        grouped.setdefault(row["run_name"], []).append(row)
    summary = []
    for run_name, run_rows in grouped.items():
        summary.append(
            {
                "run_name": run_name,
                "datasets": len({row["dataset"] for row in run_rows}),
                "mean_test_macro_f1": mean(row["test_macro_f1"] for row in run_rows),
                "mean_test_accuracy": mean(row["test_accuracy"] for row in run_rows),
                "mean_best_val_macro_f1": mean(
                    row["best_val_macro_f1"] for row in run_rows
                ),
            }
        )
    summary.sort(key=lambda row: row["mean_test_macro_f1"] or -1, reverse=True)
    return summary


def summarize_by_dataset(rows):
    selected_datasets = set(DATASET_STATS_ORDER[:-1])
    grouped = {}
    for row in rows:
        dataset = DATASET_STATS_ALIASES.get(row["dataset"], row["dataset"])
        if dataset not in selected_datasets:
            continue
        grouped.setdefault(dataset, []).append(row)

    summary = []
    for dataset, dataset_rows in grouped.items():
        test_acc = numeric_values(row["test_accuracy"] for row in dataset_rows)
        if not test_acc:
            continue
        summary.append(
            {
                "dataset": dataset,
                "mean_test_accuracy": sum(test_acc) / len(test_acc),
                "std_test_accuracy": sample_std(test_acc),
            }
        )
    run_groups = {}
    for row in rows:
        if row["test_accuracy"] == "":
            continue
        dataset = DATASET_STATS_ALIASES.get(row["dataset"], row["dataset"])
        if dataset not in selected_datasets:
            continue
        run_key = row.get("run_dir", row["run_name"])
        run_groups.setdefault(run_key, []).append(
            float(row["test_accuracy"])
        )
    run_means = [
        sum(values) / len(values)
        for values in run_groups.values()
        if values
    ]
    if run_means:
        summary.append(
            {
                "dataset": "ALL_datasets",
                "mean_test_accuracy": sum(run_means) / len(run_means),
                "std_test_accuracy": sample_std(run_means),
            }
        )
    order = {
        dataset: index
        for index, dataset in enumerate(DATASET_STATS_ORDER)
    }
    summary.sort(
        key=lambda row: (
            order.get(row["dataset"], len(order)),
            row["dataset"],
        )
    )
    return summary


def format_dataset_stats_latex(rows):
    by_dataset = {row["dataset"]: row for row in rows}
    cells = []
    for dataset in DATASET_STATS_ORDER:
        row = by_dataset.get(dataset)
        if row is None:
            cells.append("N/A")
            continue
        mean_accuracy = row["mean_test_accuracy"]
        std_accuracy = row["std_test_accuracy"]
        if mean_accuracy == "":
            cells.append("N/A")
            continue
        std_text = (
            "%.2f" % (100.0 * std_accuracy)
            if std_accuracy != ""
            else "N/A"
        )
        cells.append(
            "%.2f $\\pm$ %s"
            % (100.0 * mean_accuracy, std_text)
        )
    return "& " + " & ".join(cells)


def format_value(value):
    if isinstance(value, float):
        return "%.6f" % value
    return str(value)


def print_table(rows, columns):
    if not rows:
        print("No rows.")
        return
    widths = {
        col: max(len(col), *(len(format_value(row.get(col, ""))) for row in rows))
        for col in columns
    }
    header = " | ".join(col.ljust(widths[col]) for col in columns)
    sep = "-+-".join("-" * widths[col] for col in columns)
    print(header)
    print(sep)
    for row in rows:
        print(" | ".join(format_value(row.get(col, "")).ljust(widths[col]) for col in columns))


def write_csv(path, rows):
    if not rows:
        return
    columns = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def main():
    args = parse_args()
    rows = collect(
        args.log_root,
        args.model_arch,
        args.run_names,
        args.match_mode,
        include_legacy=not args.no_legacy_tpfft,
        exclude_datasets=args.exclude_datasets,
    )
    rows.sort(
        key=lambda row: (
            row["dataset"],
            -(float(row["test_macro_f1"]) if row["test_macro_f1"] != "" else -1.0),
        )
    )

    print("Matched finetune rows: %d" % len(rows))
    print()
    print("Summary by run:")
    print_table(
        summarize(rows),
        [
            "run_name",
            "datasets",
            "mean_test_macro_f1",
            "mean_test_accuracy",
            "mean_best_val_macro_f1",
        ],
    )
    print()
    print("Per-dataset results:")
    print_table(
        rows,
        [
            "run_name",
            "dataset",
            "test_macro_f1",
            "test_accuracy",
            "best_val_macro_f1",
            "run_dir",
        ],
    )

    if args.dataset_stats:
        dataset_stats = summarize_by_dataset(rows)
        print()
        print("Test accuracy statistics (sample standard deviation):")
        print_table(
            dataset_stats,
            [
                "dataset",
                "mean_test_accuracy",
                "std_test_accuracy",
            ],
        )
        print()
        print("LaTeX row (percentage, mean $\\pm$ std):")
        print(format_dataset_stats_latex(dataset_stats))
        if args.dataset_stats_csv:
            write_csv(args.dataset_stats_csv, dataset_stats)
            print()
            print("Saved dataset stats CSV: %s" % args.dataset_stats_csv)

    if args.csv:
        write_csv(args.csv, rows)
        print()
        print("Saved CSV: %s" % args.csv)


if __name__ == "__main__":
    main()
