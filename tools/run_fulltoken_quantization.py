#!/usr/bin/env python3
r"""Benchmark full-token TransUNet segmentation on three datasets with four inference methods.

Example from the repository root in the benchmark Python environment:

    python tools/run_fulltoken_quantization.py \
      --synapse_ckpt ckpt/ckpt_Synapse/SELoss_Synapse__best_val_dice_0.7899280190467834_epoch_100_20260930_173838.pth \
      --acdc_ckpt ckpt/ckpt_ACDC/SELoss_ACDC__best_val_dice_0.8992649912834167_epoch_76_20260930_153247.pth \
      --cataract1k_ckpt ckpt/ckpt_Cataract1k/SELoss_Cataract1k__best_val_dice_0.9352729377647241_epoch_214_20260930_193032.pth \
      --gpus 1,2,3 \
      --output_directory ./fulltoken_results
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import io
import json
import os
from pathlib import Path
from queue import Empty, SimpleQueue
import subprocess
import sys
from tempfile import TemporaryDirectory

if __package__:
    from . import generate_quantization_table as table
else:
    import generate_quantization_table as table


ROOT = Path(__file__).resolve().parents[1]
DATASETS = ("Synapse", "ACDC", "Cataract1k")
REPETITIONS = 10
METHOD_OPTIONS = {
    "fp32": {"batch_size": 24},
    "fp16": {"drop_se_block": True, "fp16_projections": True},
    "awq": {"quantize": True, "quantize_backend": "inc_awq_packed", "quantize_calibrate_batch_size": 8},
    "se_aux": {"batch_size": 24, "quantize": True, "quantize_calibrate_batch_size": 8},
}
METHODS = tuple(METHOD_OPTIONS)
METHOD_DESCRIPTIONS = {
    "fp32": "FP32 inference with SE blocks retained",
    "fp16": "FP16 Transformer projections with auxiliary SE blocks removed",
    "awq": "packed INT4 AWQ calibrated on the test split",
    "se_aux": "SE-AUX INT4 quantization with SE-guided calibration on the test split",
}


def gpu_ids(value: str) -> list[str]:
    ids = [item.strip() for item in value.split(",")]
    if not all(item.isascii() and item.isdecimal() for item in ids):
        raise argparse.ArgumentTypeError("expected comma-separated nonnegative GPU IDs")
    ids = [str(int(item)) for item in ids]
    if len(set(ids)) != len(ids):
        raise argparse.ArgumentTypeError("each GPU ID must appear only once")
    return ids


def read_result(path: Path) -> table.Result:
    with path.open(encoding="utf-8") as stream:
        return table.Result(path, json.load(stream, object_pairs_hook=table.unique_keys))


def validate_result(result: table.Result, options: dict[str, str | int | bool]) -> None:
    # Full-token and precision defaults that are deliberately omitted from the CLI.
    arguments = {
        "topk_attn": 0.0, "use_ats": False, "use_gumbel_topk": False,
        "drop_se_block": False, "fp16_projections": False,
        "quantize": False, "quantize_backend": "legacy",
        **options,
    }
    expected = {f"arguments.{key}": value for key, value in arguments.items()}
    expected.update({
        "description": options["description"],
        "notes.checkpoint": options["ckpt"],
        "notes.quantized_model": arguments["quantize"],
        "notes.precision_configuration.fp16_projections": arguments["fp16_projections"],
        "metrics.repeated_runs": REPETITIONS,
    })
    for field, value in expected.items():
        actual = result.get(field)
        if actual != value or isinstance(actual, bool) != isinstance(value, bool):
            raise ValueError(f"{field} expected {value!r}, got {actual!r}")

    # The percentile series are recorded per repetition; the reported B=1 SD is pooled.
    for series in ("throughput_img_s", "latency_ms_mean", "latency_ms_p50",
                   "latency_ms_p90", "latency_ms_p95", "latency_ms_p99"):
        field = f"metrics.{series}_runs"
        runs = result.get(field)
        if not isinstance(runs, list) or len(runs) != REPETITIONS:
            raise ValueError(f"{field} must contain {REPETITIONS} timing repetitions")
        if not all(table.finite_number(sample) and sample >= 0 for sample in runs):
            raise ValueError(f"{field} contains an invalid timing")


def run_experiment(dataset: str, method: str, checkpoint: Path, gpu: str, output: Path) -> None:
    directory = output / dataset
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"{method}_{dataset}.json"
    with TemporaryDirectory(prefix=f".{method}-", dir=directory) as work:
        options = {
            "dataset": dataset, "vit_name": "R50-ViT-B_16", "img_size": 224,
            "repeated_runs": REPETITIONS, "use_se_block": True,
            "ckpt_dir": str(checkpoint.parent), "ckpt": checkpoint.name,
            "benchmark_dict": work + os.sep,
            "description": f"Full-token TransUNet on {dataset} using {METHOD_DESCRIPTIONS[method]}.",
            **METHOD_OPTIONS[method],
        }
        if dataset == "ACDC" and method == "awq":
            options["acdc_zspacing"] = 5
        command = [sys.executable, str(ROOT / "test.py")]
        for key, value in options.items():
            command.append(f"--{key}")
            if value is not True:
                command.append(str(value))
        print(f"Running {dataset} / {method} on GPU {gpu}", flush=True)
        subprocess.run(command, check=True, cwd=ROOT, env={**os.environ, "CUDA_VISIBLE_DEVICES": gpu})

        files = list((Path(work) / dataset).glob("*.json"))
        if len(files) != 1:
            raise ValueError(f"expected one native benchmark JSON, found {len(files)}")
        result = read_result(files[0])
        validate_result(result, options)
        split = None
        if options.get("quantize"):
            split = "test" if dataset == "Cataract1k" else "test_vol"
        result.data["benchmark_run"] = {
            "checkpoint": str(checkpoint), "gpu": gpu, "command": command, "cwd": str(ROOT),
            "calibration_source": "test split" if split else None, "calibration_split": split,
        }
        # Stage on the destination filesystem so readers only see complete results.
        with result.path.open("w", encoding="utf-8") as stream:
            json.dump(result.data, stream, indent=2)
            stream.write("\n")
        result.path.replace(destination)


def run_experiments(checkpoints: dict[str, Path], gpus: list[str], output: Path) -> int:
    """Reserve each GPU for a whole dataset, then let it claim the next one."""
    remaining = SimpleQueue()
    for dataset in DATASETS[len(gpus):]:
        remaining.put(dataset)

    def worker(gpu: str, dataset: str) -> int:
        failures = 0
        while True:
            for method in METHODS:
                try:
                    run_experiment(dataset, method, checkpoints[dataset], gpu, output)
                except (OSError, ValueError, subprocess.CalledProcessError) as exc:
                    print(f"Failed {dataset} / {method} on GPU {gpu}: {exc}", file=sys.stderr, flush=True)
                    failures += 1
            try:
                dataset = remaining.get_nowait()
            except Empty:
                return failures

    with ThreadPoolExecutor(max_workers=min(len(gpus), len(DATASETS))) as pool:
        return sum(pool.map(worker, gpus, DATASETS))


METHOD_LABELS = {
    "fp32": "Non-quantized (FP32)",
    "fp16": "FP16 Projections",
    "awq": "AWQ",
    "se_aux": "SE-AUX (ours)",
}
THROUGHPUT_FIELDS = ("metrics.throughput_img_s_mean", "metrics.throughput_img_s_std")
LATENCY_FIELDS = ("metrics.latency_ms_mean_single", "metrics.latency_ms_std_single")
CSV_COLUMNS = (
    "dataset", "method", "dice_percent", "iou_percent", "hd95",
    "throughput_img_s_mean", "throughput_img_s_std",
    "latency_ms_mean_single", "latency_ms_std_single",
    "model_size_mib", "peak_allocated_memory_mib",
)

LATEX_START = r"""% Requires graphicx and multirow in the parent document.
\begin{table*}[t]
\centering
\caption{Full-token segmentation accuracy and runtime by inference method.}
\label{tab:fulltoken_quantization}
\resizebox{\linewidth}{!}{%
\begin{tabular}{llrrrrrrr}
\hline
Dataset & Method & Dice (\%) $\uparrow$ & IoU (\%) $\uparrow$ & HD95 $\downarrow$ &
\shortstack{Throughput\\(img/s) $\uparrow$} &
\shortstack{Single-image latency\\(ms) $\downarrow$} &
\shortstack{Model size\\(MiB) $\downarrow$} &
\shortstack{Peak allocated memory\\(MiB) $\downarrow$} \\
\hline"""
LATEX_END = r"""\end{tabular}%
}
\par\smallskip
\begin{minipage}{\linewidth}
\footnotesize Throughput and single-image latency are reported as mean (SD).
Throughput SD is calculated across the ten repetition-level throughput values.
Single-image latency SD is calculated across the individual timed batch-one
forwards pooled over those ten repetitions.
\end{minipage}
\end{table*}
"""


def required_number(result: table.Result, field: str) -> int | float:
    value = table.number(result, field)
    if value is None:
        raise ValueError(f"{result.path}: expected a nonnegative finite number in {field}")
    return value


def write_tables(output_directory: Path) -> None:
    """Read the twelve archived native results in publication order."""
    csv_text = io.StringIO(newline="")
    writer = csv.writer(csv_text, lineterminator="\n")
    writer.writerow(CSV_COLUMNS)
    latex = [LATEX_START]
    sources = []
    for dataset in DATASETS:
        directory = output_directory / dataset
        name = table.dataset_name(directory)
        latex.append(rf"\multirow{{{len(METHODS)}}}{{*}}{{{name}}}")
        for method in METHODS:
            path = directory / f"{method}_{dataset}.json"
            sources.append(path)
            result = read_result(path)
            label = METHOD_LABELS[method]
            dice = 100 * required_number(result, "accuracy.mean_dice")
            iou = 100 * required_number(result, "accuracy.mean_iou")
            hd95 = required_number(result, "accuracy.mean_hd95")
            size = required_number(result, "model_size.total_bytes") / 2**20
            memory = required_number(result, "model_runtime_memory.peak_allocated_bytes") / 2**20
            timings = [required_number(result, field) for field in THROUGHPUT_FIELDS + LATENCY_FIELDS]
            writer.writerow([name, label, dice, iou, hd95, *timings, size, memory])
            cells = [
                label, f"{dice:.2f}", f"{iou:.2f}", f"{hd95:.3f}",
                table.format_statistic(result, *THROUGHPUT_FIELDS),
                table.format_statistic(result, *LATENCY_FIELDS),
                f"{size:.1f}", f"{memory:.1f}",
            ]
            latex.append("& " + " & ".join(cells) + r" \\")
        latex.append(r"\hline")
    latex.append(LATEX_END)
    table.write_table(output_directory / "fulltoken_quantization.csv", csv_text.getvalue(), sources)
    table.write_table(output_directory / "fulltoken_quantization.tex", "\n".join(latex), sources)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for dataset in DATASETS:
        parser.add_argument(f"--{dataset.lower()}_ckpt", required=True, type=Path,
                            help=f"checkpoint shared by all four {dataset} experiments")
    parser.add_argument("--gpus", required=True, type=gpu_ids,
                        help="comma-separated GPU IDs in initial dataset order, e.g. 1,2,3")
    parser.add_argument("--output_directory", required=True, type=Path,
                        help="directory for the twelve benchmark JSONs and both comparison tables")
    args = parser.parse_args(argv)

    checkpoints = {}
    for dataset in DATASETS:
        checkpoint = getattr(args, f"{dataset.lower()}_ckpt").expanduser().absolute()
        if not checkpoint.is_file():
            parser.error(f"{dataset} checkpoint does not exist or is not a file: {checkpoint}")
        checkpoints[dataset] = checkpoint
    output = args.output_directory.expanduser().resolve()
    try:
        failures = run_experiments(checkpoints, args.gpus, output)
        if failures:
            print(f"{failures} experiments failed. Successful JSONs are in {output}. "
                  "Table generation skipped.", file=sys.stderr)
            return 1
        write_tables(output)
    except (OSError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print(f"Saved 12 benchmark JSONs, fulltoken_quantization.csv and fulltoken_quantization.tex in {output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
