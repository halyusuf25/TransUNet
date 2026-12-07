#!/usr/bin/env python3
r"""Evaluate three SE checkpoints and compare paired segmentation scores.

python tools/paired_significance.py \
  --gpus 1,2,3 \
  --synapse_ckpt ckpt/Synapse/synapse_FP32checkpoint.pth \
  --acdc_ckpt ckpt/ACDC/acdc_FP32checkpoint.pth \
  --cataract1k_ckpt ckpt/Cataract1k/cataract1k_FP32checkpoint.pth \
  --output_directory ./paired_results

By default the first eight test loader batches calibrate SE-AUX, as in test.py.
To reproduce held-out training calibration, add --calibration_manifest DATASET=FILE
for each applicable dataset. FILE is an ordered JSON array of original
inputs, e.g. [{"id":"patient031_frame01","path":"train/patient031_frame01.h5"}].
The quantizer uses its first eight entries (or all if fewer). Paths are relative
to FILE or absolute. Supply the original image as .npy, the 'image' array in
.npz or HDF5, or a Cataract1k PNG. Volumes have shape [Z,H,W],
single slices [H,W], and RGB frames [H,W,3]. The quantizer applies its usual resize.

A rerun moves the previous evaluation files and tables into a previous-* directory
beneath the output directory before writing the first report.
"""

from __future__ import annotations

import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from contextlib import contextmanager
import csv
import ctypes
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import uuid


DATASETS = ("Synapse", "ACDC", "Cataract1k")
METHODS = ("fp32", "se_aux")
TABLE_NAMES = ("paired_cases.csv", "paired_cases.tex", "paired_summary.csv", "paired_summary.tex")
SCRIPT = Path(__file__).resolve()
_TEST_SPLITS = {"Synapse": "test_vol", "ACDC": "test_vol", "Cataract1k": "test"}
_METRICS = ("dice", "iou", "hd95")
_HD_UNITS = {"Synapse": "voxels", "ACDC": "mm", "Cataract1k": "pixels"}
_PAIR_UNITS = {"Synapse": "scan", "ACDC": "patient", "Cataract1k": "surgery"}
_BOOTSTRAP_DRAWS = 20_000
_PERMUTATION_DRAWS = 100_000
_MAX_EXACT_NONZERO = 20
_HOLM_FAMILY = "All 9 planned dataset-by-metric tests"


def report_path(output_directory, dataset, method):
    return Path(output_directory) / dataset / f"{method}_{dataset}.json"


def _parse_gpu_ids(value):
    tokens = [part.strip() for part in value.split(",")]
    if not all(re.fullmatch(r"[0-9]+", token) for token in tokens):
        raise argparse.ArgumentTypeError("--gpus requires comma-separated nonnegative machine GPU IDs")
    ids = [int(token) for token in tokens]
    if len(set(ids)) != len(ids):
        raise argparse.ArgumentTypeError(f"duplicate GPU ID in --gpus {value}")
    return ids


def _visible_cuda_uuids():
    """Ask the driver under the inherited environment, including CUDA's device order."""
    try:
        driver = ctypes.CDLL("libcuda.so.1")
    except OSError as exc:
        raise RuntimeError(f"Cannot enumerate allocated CUDA devices: {exc}") from exc

    def check(status, api):
        if status == 100:  # CUDA_ERROR_NO_DEVICE
            raise RuntimeError("No CUDA GPU is visible within the current device allocation")
        if status:
            raise RuntimeError(f"{api} failed with CUDA error {status} under the current GPU allocation")

    check(driver.cuInit(0), "cuInit")
    count = ctypes.c_int()
    check(driver.cuDeviceGetCount(ctypes.byref(count)), "cuDeviceGetCount")
    get_uuid = getattr(driver, "cuDeviceGetUuid_v2", None) or driver.cuDeviceGetUuid
    for ordinal in range(count.value):
        device = ctypes.c_int()
        check(driver.cuDeviceGet(ctypes.byref(device), ordinal), "cuDeviceGet")
        raw = (ctypes.c_ubyte * 16)()
        check(get_uuid(ctypes.byref(raw), device), "cuDeviceGetUuid")
        yield str(uuid.UUID(bytes=bytes(raw)))


def _machine_inventory():
    try:
        result = subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True, check=True)
    except subprocess.CalledProcessError as exc:
        detail = (exc.stderr or exc.stdout or str(exc)).strip()
        raise RuntimeError(f"Cannot list machine GPUs with nvidia-smi: {detail}") from exc

    inventory = {}
    parent_id = None
    for line in result.stdout.splitlines():
        gpu = re.match(r"GPU (\d+):.*\(UUID: (GPU-[^)]+)\)", line)
        mig = re.match(r"\s+MIG .*\(UUID: (MIG-[^)]+)\)", line)
        if gpu:
            parent_id = int(gpu[1])
            inventory[gpu[2]] = parent_id
        elif mig and parent_id is not None:
            inventory[mig[1]] = parent_id
    return inventory


def _allocation_allows(mask, machine_id, device_uuid, inventory):
    if mask is None or mask.strip().lower() == "all":
        return True
    # Container and Slurm allocations may be narrower than the CUDA driver view.
    for entry in map(str.strip, mask.split(",")):
        if entry == str(machine_id):
            return True
        bounds = re.fullmatch(r"(\d+)-(\d+)", entry)
        if bounds and int(bounds[1]) <= machine_id <= int(bounds[2]):
            return True
        if entry.startswith(("GPU-", "MIG-")):
            matches = [token for token in inventory if token.startswith(entry)]
            if len(matches) == 1 and inventory[matches[0]] == machine_id:
                if matches[0].startswith("GPU-") or matches[0] == device_uuid:
                    return True
    return False


def select_gpus(requested):
    inventory = _machine_inventory()
    visible = {}
    masks = [os.environ.get(key) for key in
             ("NVIDIA_VISIBLE_DEVICES", "SLURM_JOB_GPUS", "SLURM_STEP_GPUS")]
    for suffix in _visible_cuda_uuids():
        device_uuid = next((key for key in ("GPU-" + suffix, "MIG-" + suffix) if key in inventory), None)
        if device_uuid is None:
            raise RuntimeError(f"Cannot match visible CUDA device UUID {suffix} to nvidia-smi -L")
        machine_id = inventory[device_uuid]
        if all(_allocation_allows(mask, machine_id, device_uuid, inventory) for mask in masks):
            visible.setdefault(machine_id, device_uuid)

    if not visible:
        raise ValueError("No CUDA GPU is visible within the current device allocation")
    ids = list(visible)[:1] if requested is None else requested
    missing = [i for i in ids if i not in visible]
    if missing:
        raise ValueError(f"Machine GPU IDs {missing} are unavailable or excluded. Visible IDs: {list(visible)}")
    return [(i, visible[i]) for i in ids[:len(DATASETS)]]


def schedule_workers(devices, run):
    """Start datasets in order, then give the next dataset to the first free GPU."""
    pending = iter(DATASETS)
    failures = []
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        running = {}

        def start_next(device):
            dataset = next(pending, None)
            if dataset is not None:
                running[pool.submit(run, dataset, device)] = (dataset, device)

        for device in devices:
            start_next(device)
        while running:
            done, _ = wait(running, return_when=FIRST_COMPLETED)
            for finished in done:
                dataset, device = running.pop(finished)
                try:
                    finished.result()
                except Exception as exc:
                    failures.append(f"{dataset} on GPU {device[0]}: {exc}")
                start_next(device)
    if failures:
        raise RuntimeError("Dataset evaluation failed:\n" + "\n".join(failures))


def _paths(output_directory):
    return [report_path(output_directory, dataset, method) for dataset in DATASETS for method in METHODS] + [
        output_directory / name for name in TABLE_NAMES
    ]


@contextmanager
def _output_session(directory):
    directory.mkdir(parents=True, exist_ok=True)
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"Another paired evaluation is using {directory}") from exc
        previous = [path for path in _paths(directory) if os.path.lexists(path)]
        if previous:
            if any(not path.is_file() for path in previous):
                raise ValueError(f"Expected regular report files at the output paths in {directory}")
            backup = Path(tempfile.mkdtemp(prefix="previous-", dir=directory))
            for path in previous:
                target = backup / path.relative_to(directory)
                target.parent.mkdir(parents=True, exist_ok=True)
                path.rename(target)
            print(f"Previous results saved in {backup}", flush=True)
        yield fd
    finally:
        os.close(fd)


def _write_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(report, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def _source_stamp(path):
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _checkpoint_stamp(checkpoint):
    sidecar = Path(str(checkpoint) + ".se_aux.json")
    return _source_stamp(checkpoint), _source_stamp(sidecar) if sidecar.exists() else None


def _run_dataset(job):
    dataset = job["dataset"]
    checkpoint = Path(job["checkpoint"])
    manifest = Path(job["manifest"]) if job["manifest"] else None
    stamp = _checkpoint_stamp(checkpoint)
    digest = hashlib.sha256()
    with checkpoint.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    for method in METHODS:
        print(f"{dataset} on GPU {job['machine_gpu_id']} evaluating {method}", flush=True)
        result = evaluate_method(dataset, method, checkpoint, manifest)
        if _checkpoint_stamp(checkpoint) != stamp:
            raise ValueError(f"{dataset}: checkpoint or SE metadata changed during evaluation: {checkpoint}")
        result.update(dataset=dataset, method=method, run_id=job["run_id"],
                      machine_gpu_id=job["machine_gpu_id"], cuda_device="cuda:0",
                      cuda_visible_devices=os.environ.get("CUDA_VISIBLE_DEVICES"),
                      checkpoint={"path": str(checkpoint), "sha256": digest.hexdigest()})
        _write_report(report_path(job["output_directory"], dataset, method), result)


def _input_path(raw):
    path = Path(raw).expanduser().absolute()
    if not path.is_file():
        raise ValueError(f"Input file does not exist: {path}")
    return path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--gpus", type=_parse_gpu_ids, help="Machine GPU IDs in scheduling order (default: first visible)")
    for dataset in DATASETS:
        parser.add_argument(f"--{dataset.lower()}_ckpt", required=True, help=f"Full path to the {dataset} FP32 SE checkpoint")
    parser.add_argument("--output_directory", required=True, type=Path)
    parser.add_argument("--calibration_manifest", action="append", default=[], metavar="DATASET=FILE",
                        help="Ordered held-out training inputs for one dataset (repeatable)")
    options = parser.parse_args(argv)
    checkpoints = {dataset: _input_path(getattr(options, dataset.lower() + "_ckpt")) for dataset in DATASETS}
    manifests = {}
    for spec in options.calibration_manifest:
        dataset, sep, value = spec.partition("=")
        if not sep or dataset not in DATASETS or dataset in manifests:
            parser.error(f"expected one DATASET=FILE per dataset {DATASETS}, got {spec!r}")
        manifests[dataset] = str(_input_path(value))
    devices = select_gpus(options.gpus)
    directory = options.output_directory.expanduser().resolve()
    run_id = uuid.uuid4().hex
    with _output_session(directory) as lock_fd:
        def launch(dataset, device):
            machine_id, device_uuid = device
            job = dict(dataset=dataset, checkpoint=str(checkpoints[dataset]), manifest=manifests.get(dataset),
                       output_directory=str(directory), machine_gpu_id=machine_id, run_id=run_id)
            # A fresh interpreter inherits only this device before Python imports torch.
            subprocess.run([sys.executable, str(SCRIPT), "--worker"], input=json.dumps(job), text=True,
                           cwd=SCRIPT.parents[1],  # the model opens its config relative to the repository
                           env={**os.environ, "CUDA_VISIBLE_DEVICES": device_uuid}, check=True,
                           pass_fds=(lock_fd,))

        schedule_workers(devices, launch)
        generate_comparisons(directory, run_id)
        print("\nOutput files", *map(str, _paths(directory)), sep="\n")


def _report_scores(values, undefined_reason):
    """Convert the evaluator's (Dice, HD95, IoU) tuple to unrounded reporting units."""
    row = {}
    reasons = {}
    for metric, value, scale in zip(("dice", "hd95", "iou"), values, (100, 1, 100)):
        value = float(value)
        if math.isfinite(value):
            row[metric] = scale * value
        else:
            row[metric] = None
            reasons[metric] = undefined_reason
    if reasons:
        row["undefined_reasons"] = reasons
    return row


def collect_accuracy(args, model):
    """Collect member scores during test.inference's single pass through its native loader."""
    from unittest.mock import patch

    import numpy as np
    import test as evaluator

    is_frame = args.dataset == "Cataract1k"
    helper_name = "test_single_frame_present_classes" if is_frame else "test_single_volume"
    infer_sample = getattr(evaluator, helper_name)
    cases = []
    seen = set()

    def record_sample(*inputs, **kwargs):
        case_id = kwargs["case"]
        if not case_id or case_id in seen:
            raise ValueError(f"{args.dataset}: empty or duplicate test member ID {case_id!r}")
        seen.add(case_id)
        case = {"id": case_id}
        if is_frame or args.dataset == "ACDC":
            group_id = evaluator._case_group_name(case_id)
            suffix = case_id.partition("_")[2]
            if not group_id or not suffix:
                raise ValueError(f"{args.dataset}: cannot extract group and member from {case_id!r}")
            if is_frame:
                case["surgery_id"] = group_id
            else:
                case.update(patient_id=group_id, phase_id=suffix, voxelspacing_zyx=kwargs["voxelspacing"])

        result = infer_sample(*inputs, **kwargs)
        if is_frame:
            scores = result["frame_metrics"]
            reason = "No ground-truth foreground in frame." if result["discounted_frame"] else "No defined present-class score."
        else:
            # Keep all digits returned by the volume metric helper. test.inference itself
            # handles the float32, class-first reduction used for its published headline.
            per_class = np.asarray(result, dtype=np.float64)
            scores = [np.nan if np.all(np.isnan(col)) else np.nanmean(col) for col in per_class.T]
            reason = "No defined foreground-class score under the evaluator's empty-mask rules."
        case.update(_report_scores(scores, reason))
        cases.append(case)
        return result

    # Only the worker's module reference is wrapped. The original helper still performs
    # preprocessing, inference and scoring once, with the exact arguments from test.py.
    with patch.object(evaluator, helper_name, record_sample):
        headline = evaluator.inference(args, model, test_save_path=None)

    def aggregate(entry, reason):
        return _report_scores((entry["mean_dice"], entry["mean_hd95"], entry["mean_iou"]), reason)

    report = {
        "metric_units": {"dice": "%", "iou": "%", "hd95": _HD_UNITS[args.dataset]},
        "overall": aggregate(headline, "No defined scores for this evaluator aggregate."),
        "overall_aggregation": (
            "Evaluator mean across test frames, excluding undefined frame scores."
            if is_frame else
            "Evaluator mean across foreground classes after averaging each class across test volumes, ignoring NaNs."
        ),
        "cases": cases,
    }
    if is_frame:
        report["surgeries"] = {
            surgery_id: {
                "frame_count": group["num_frames"],
                **aggregate(group, "No defined frame scores for this surgery."),
            }
            for surgery_id, group in headline["per_case_group"].items()
        }
    return report


def _held_out_batches(manifest, dataset):
    """Load original, ordered inputs before the quantizer's own resize/conversion."""
    import numpy as np
    import torch

    entries = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"{manifest}: expected a nonempty JSON array of held-out inputs")
    for entry in entries:
        if not isinstance(entry, dict) or not all(
            isinstance(entry.get(k), str) and entry[k].strip() for k in ("id", "path")
        ):
            raise ValueError(f"{manifest}: each entry needs a nonempty string id and path")
        sample_id = entry["id"]
        path = (manifest.parent / Path(entry["path"]).expanduser()).resolve(strict=True)
        ext = path.suffix.lower()
        if ext == ".npy":
            image = np.load(path, allow_pickle=False)
        elif ext == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                image = archive["image"]
        elif ext in (".h5", ".hdf5"):
            import h5py
            with h5py.File(path, "r") as archive:
                image = archive["image"][:]
        elif ext == ".png" and dataset == "Cataract1k":
            import cv2
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise ValueError(f"Cannot decode calibration frame {path}")
            image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        else:
            raise ValueError(f"Unsupported {dataset} calibration file: {path}")
        if dataset != "Cataract1k" and image.ndim == 2:
            image = image[None, ...]  # A single training slice is a one-slice volume.
        if image.ndim != 3 or 0 in image.shape or (dataset == "Cataract1k" and image.shape[-1] != 3):
            shape = "H x W x 3 (RGB)" if dataset == "Cataract1k" else "Z x H x W or H x W"
            raise ValueError(f"{path}: expected {shape}, found {image.shape}")
        yield {"case_name": [sample_id], "image": torch.from_numpy(image).unsqueeze(0),
               "source_path": str(path)}


def _quantize_for_evaluation(model, args, split, manifest):
    from torch.utils.data import DataLoader
    from networks.quantizer import AWQViTSegQuantizer
    from src.se_auxiliary import DEFAULT_SE_AUX_CONFIG, validate_se_calibration_config

    if manifest is None:
        kwargs = {"base_dir": args.volume_path, "split": split}
        if args.dataset != "Cataract1k":
            kwargs["list_dir"] = args.list_dir
        batches = DataLoader(args.Dataset(**kwargs), batch_size=1, shuffle=False, num_workers=1)
    else:
        batches = _held_out_batches(manifest, args.dataset)

    sample_ids, source_paths = [], []

    def record_inputs():
        for batch in batches:
            sample_ids.append(str(batch["case_name"][0]))
            if manifest is not None:
                source_paths.append(batch["source_path"])
            yield batch

    config = DEFAULT_SE_AUX_CONFIG
    validate_se_calibration_config(model, bits=config["bits"], group_size=config["group_size"],
                                   zero_point=config["zero_point"])
    quantizer = AWQViTSegQuantizer(
        model=model, calib_loader=record_inputs(), w_bit=config["bits"],
        q_group_size=config["group_size"], n_calib_batches=args.quantize_calibrate_batch_size,
        device="cuda:0", args=args,
    )
    model = quantizer.quantize()
    # test.py removes the calibration-only predictors before quantized inference.
    encoder = model.transformer.encoder
    del encoder.SELayer
    encoder.args.drop_se_block = True
    calibration = {
        "split": split if manifest is None else "held_out_train",
        "sample_ids": sample_ids, "requested_batches": args.quantize_calibrate_batch_size,
        "actual_batches": len(sample_ids), "loader_batch_size": 1,
        "quantizer": "AWQViTSegQuantizer", "bits": config["bits"],
        "group_size": config["group_size"], "zero_point": config["zero_point"],
    }
    if manifest is not None:
        calibration.update(manifest=str(manifest), source_paths=source_paths)
    return model, calibration


def evaluate_method(dataset, method, checkpoint, calibration_manifest=None):
    """Run one accuracy pass with a fresh copy of the dataset's SE checkpoint."""
    import torch
    from src.test_helpers import build_test_arg_parser
    from tools.benchmark_checkpoint_repeats import (
        _set_reproducibility, build_test_model, prepare_test_args,
    )

    argv = ["--dataset", dataset, "--vit_name", "R50-ViT-B_16", "--batch_size", "24",
            "--img_size", "224", "--repeated_runs", "10", "--use_se_block",
            "--ckpt_dir", str(checkpoint.parent), "--ckpt", checkpoint.name]
    if method == "se_aux":
        argv.extend(["--quantize", "--quantize_calibrate_batch_size", "8"])
    args = build_test_arg_parser().parse_args(argv)
    prepare_test_args(args)
    if args.list_dir is not None:
        args.list_dir = str((SCRIPT.parents[1] / args.list_dir).resolve())
    _set_reproducibility(args)
    model = build_test_model(args, device="cuda:0", map_location="cpu")

    # build_test_model strictly loads the state and applies the adjacent SE sidecar,
    # including the repository's mean-pooling fallback for legacy checkpoints.
    encoder = model.transformer.encoder
    sidecar = Path(str(checkpoint) + ".se_aux.json")
    se_metadata = {
        "sidecar": json.loads(sidecar.read_text(encoding="utf-8")) if sidecar.is_file() else None,
        "source": str(sidecar) if sidecar.is_file() else "legacy checkpoint defaults",
        "pooling_mode": encoder.args.se_pooling_mode, "target_config": dict(encoder.se_aux_config),
        "num_blocks": len(encoder.SELayer),
    }
    split = _TEST_SPLITS[dataset]
    calibration = {"split": None, "sample_ids": [], "actual_batches": 0, "reason": "FP32"}
    if args.quantize:
        model, calibration = _quantize_for_evaluation(model, args, split, calibration_manifest)
        torch.cuda.empty_cache()

    keys = ("vit_name", "batch_size", "img_size", "repeated_runs", "use_se_block",
            "topk_attn", "use_ats", "use_gumbel_topk", "use_shsa", "n_skip", "vit_patches_size",
            "quantize", "quantize_backend", "quantize_calibrate_batch_size", "fp16_projections",
            "normalize_present_class_eval", "deterministic", "volume_path", "list_dir",
            "num_classes", "z_spacing", "acdc_zspacing")
    settings = {key: getattr(args, key) for key in keys}
    settings.update(accuracy_batch_size=1, accuracy_passes=1, accuracy_num_workers=1,
                    accuracy_shuffle=False, benchmark_executed=False,
                    se_modules_at_inference=getattr(encoder, "SELayer", None) is not None)
    return {
        "split": split, "seed": args.seed, "settings": settings, "se_metadata": se_metadata,
        "calibration": calibration, **collect_accuracy(args, model),
    }


def _check_ids(expected, actual, description):
    missing = sorted(set(expected) - set(actual))
    extra = sorted(set(actual) - set(expected))
    if missing or extra:
        raise ValueError(f"{description} mismatch: missing {missing}, extra {extra}")


def _score(row, metric, context):
    if metric not in row:
        raise ValueError(f"{context}: missing {metric} score")
    value = row[metric]
    if value is None:
        if not row.get("undefined_reasons", {}).get(metric):
            raise ValueError(f"{context}: null {metric} needs a reason")
    elif isinstance(value, bool) or not isinstance(value, (float, int)) or not math.isfinite(value):
        raise ValueError(f"{context}: invalid {metric} score {value!r}")
    return value


def _index_members(report):
    dataset = report["dataset"]
    context = f'{dataset}/{report["method"]}'
    groups = {}
    member_groups = {}
    phases = set()
    for row in report["cases"]:
        member = row.get("id")
        if not isinstance(member, str) or not member or member in member_groups:
            raise ValueError(f"{context}: missing or duplicate member ID {member!r}")
        unit = member
        if dataset == "ACDC":
            unit = row.get("patient_id")
            phase = row.get("phase_id")
            if not isinstance(phase, str) or not phase or (unit, phase) in phases:
                raise ValueError(f"{context}: missing or duplicate phase {phase!r} for {unit}")
            phases.add((unit, phase))
        elif dataset == "Cataract1k":
            unit = row.get("surgery_id")
        if not isinstance(unit, str) or not unit:
            raise ValueError(f"{context}: invalid independent-unit ID for {member}")
        for metric in _METRICS:
            _score(row, metric, f"{context}/{member}")
        groups.setdefault(unit, {})[member] = row
        member_groups[member] = unit
    if not groups:
        raise ValueError(f"{context}: empty test split")
    if dataset == "Cataract1k":
        _check_ids(groups, report["surgeries"], f"{context} saved surgery IDs")
        for unit, members in groups.items():
            saved_count = report["surgeries"][unit]["frame_count"]
            if saved_count != len(members):
                raise ValueError(f"{context}/{unit}: saved frame count {saved_count}, found {len(members)} frame IDs")
    return groups, member_groups


def _load_pair(directory, dataset, run_id):
    reports, groups, memberships = [], [], []
    for method in METHODS:
        path = report_path(directory, dataset, method)
        with path.open(encoding="utf-8") as handle:
            report = json.load(handle)
        expected = {"dataset": dataset, "method": method, "run_id": run_id, "split": _TEST_SPLITS[dataset],
                    "metric_units": {"dice": "%", "iou": "%", "hd95": _HD_UNITS[dataset]}}
        for key, value in expected.items():
            if report.get(key) != value:
                raise ValueError(f"{path}: expected {key}={value!r}, got {report.get(key)!r}")
        if not all(report.get("checkpoint", {}).get(key) for key in ("path", "sha256")):
            raise ValueError(f"{path}: missing source checkpoint path or SHA-256 identity")
        if "se_metadata" not in report:
            raise ValueError(f"{path}: missing SE metadata")
        for metric in _METRICS:
            _score(report["overall"], metric, f"{path} evaluator headline")
        cases, member_groups = _index_members(report)
        reports.append(report)
        groups.append(cases)
        memberships.append(member_groups)
    for key in ("checkpoint", "se_metadata", "seed"):
        if reports[0].get(key) != reports[1].get(key):
            raise ValueError(f"{dataset}: FP32 and SE-AUX {key} mismatch: "
                             f"{reports[0].get(key)!r} vs {reports[1].get(key)!r}")
    _check_ids(memberships[0], memberships[1], f"{dataset} SE-AUX member IDs relative to FP32")
    for member, unit in memberships[0].items():
        other = memberships[1][member]
        if unit != other:
            raise ValueError(f"{dataset}/{member}: different group IDs (FP32 {unit!r}, SE-AUX {other!r})")
        if dataset == "ACDC":
            left, right = (group[unit][member]["phase_id"] for group in groups)
            if left != right:
                raise ValueError(f"{dataset}/{member}: different phase IDs (FP32 {left!r}, SE-AUX {right!r})")
            spacing = [group[unit][member].get("voxelspacing_zyx") for group in groups]
            if spacing[0] != spacing[1]:
                raise ValueError(f"{dataset}/{member}: different HD95 voxel spacing {spacing}")
    return reports, groups


def _paired_resampling(differences, seed):
    import numpy as np

    n = len(differences)
    result = dict(ci95_low=None, ci95_high=None, permutation_p=None,
                  bootstrap_draws=0, bootstrap_seed=None, permutation_method=None,
                  permutation_draws=0, permutation_seed=None, inference_status="fewer than two valid pairs")
    if n < 2:
        return result
    values = np.asarray(differences, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(_BOOTSTRAP_DRAWS)
    chunk = max(1, 262144 // n)
    for start in range(0, len(means), chunk):
        count = min(chunk, len(means) - start)
        sample = rng.integers(n, size=(count, n))
        means[start:start + count] = values[sample].mean(axis=1)
    low, high = np.percentile(means, (2.5, 97.5))
    result.update(ci95_low=float(low), ci95_high=float(high), bootstrap_draws=len(means),
                  bootstrap_seed=seed, inference_status="ok")

    # Swapping a zero difference leaves every statistic unchanged. Dropping
    # zeroes removes identical copies of the sign distribution, preserving p.
    nonzero = values[values != 0]
    k = len(nonzero)
    observed = abs(math.fsum(nonzero))
    # Account for summation error when counting permutations tied at the boundary.
    tolerance = np.finfo(np.float64).eps * max(k, 1) * math.fsum(abs(nonzero)) * 4
    threshold = observed - tolerance
    if k <= _MAX_EXACT_NONZERO:
        sums = np.array([0.0])
        for delta in nonzero:
            sums = np.concatenate((sums + delta, sums - delta))
        hits = np.count_nonzero(np.abs(sums) >= threshold)
        result.update(permutation_method="exact", permutation_draws=len(sums), permutation_p=hits / len(sums))
    else:
        rng = np.random.default_rng(seed + 1)
        chunk = max(1, 262144 // k)
        hits = 0
        for start in range(0, _PERMUTATION_DRAWS, chunk):
            count = min(chunk, _PERMUTATION_DRAWS - start)
            signs = 2 * rng.integers(2, size=(count, k), dtype=np.int8) - 1
            sums = (signs * nonzero).sum(axis=1)
            hits += np.count_nonzero(np.abs(sums) >= threshold)
        result.update(permutation_method="Monte Carlo (+1)", permutation_draws=_PERMUTATION_DRAWS,
                      permutation_seed=seed + 1, permutation_p=(hits + 1) / (_PERMUTATION_DRAWS + 1))
    return result


def _dataset_comparison(dataset, reports, groups, dataset_index):
    case_rows = []
    excluded_members = {metric: {} for metric in _METRICS}
    for unit in sorted(groups[0]):
        row = {"dataset": dataset, "case_id": unit}
        for metric in _METRICS:
            pairs = []
            for member in sorted(groups[0][unit]):
                left, right = (group[unit][member] for group in groups)
                if left[metric] is None or right[metric] is None:
                    reasons = {method: item["undefined_reasons"][metric]
                               for method, item in zip(METHODS, (left, right)) if item[metric] is None}
                    excluded_members[metric].setdefault(unit, {})[member] = reasons
                else:
                    pairs.append((left[metric], right[metric]))
            # Both method means use exactly the same phases/frames for this metric.
            fp = aux = difference = None
            if pairs:
                fp = math.fsum(left for left, right in pairs) / len(pairs)
                aux = math.fsum(right for left, right in pairs) / len(pairs)
                difference = aux - fp
            row.update({f"{metric}_fp32": fp, f"{metric}_se_aux": aux,
                        f"{metric}_difference": difference})
        case_rows.append(row)

    summary = []
    for i, metric in enumerate(_METRICS):
        valid = [r for r in case_rows if r[f"{metric}_difference"] is not None]
        excluded = [r["case_id"] for r in case_rows if r[f"{metric}_difference"] is None]
        differences = [r[f"{metric}_difference"] for r in valid]
        unit = reports[0]["metric_units"][metric]
        row = dict(dataset=dataset, metric=metric, independent_unit=_PAIR_UNITS[dataset],
                   score_unit=unit, difference_unit="percentage points" if unit == "%" else unit,
                   valid_pairs=len(valid), excluded_pairs=len(excluded),
                   matched_fp32_mean=None, matched_se_aux_mean=None, mean_paired_difference=None)
        if valid:
            row.update(matched_fp32_mean=math.fsum(r[f"{metric}_fp32"] for r in valid) / len(valid),
                       matched_se_aux_mean=math.fsum(r[f"{metric}_se_aux"] for r in valid) / len(valid),
                       mean_paired_difference=math.fsum(differences) / len(valid))
        row.update(_paired_resampling(differences, 1234 + 2 * (3 * dataset_index + i)))
        row.update(holm_adjusted_p=None, holm_family=_HOLM_FAMILY,
                   evaluator_fp32_mean=reports[0]["overall"][metric], evaluator_se_aux_mean=reports[1]["overall"][metric],
                   evaluator_aggregation=reports[0]["overall_aggregation"],
                   bootstrap_method="95% paired percentile, sampling independent units with replacement",
                   permutation_statistic="absolute sum of paired differences, two-sided with ties included",
                   exact_max_nonzero_pairs=_MAX_EXACT_NONZERO,
                   excluded_case_ids=json.dumps(excluded), excluded_members=json.dumps(excluded_members[metric], sort_keys=True))
        summary.append(row)
    return case_rows, summary


def _adjust_holm(rows):
    # Retain all nine tests in the family, including untestable hypotheses.
    order = sorted((r for r in rows if r["permutation_p"] is not None), key=lambda r: r["permutation_p"])
    previous = 0.0
    for rank, row in enumerate(order):
        previous = max(previous, min(1.0, (len(rows) - rank) * row["permutation_p"]))
        row["holm_adjusted_p"] = previous


def _latex_escape(value):
    escape = {"\\": r"\textbackslash{}", "{": r"\{", "}": r"\}", "#": r"\#", "$": r"\$",
              "%": r"\%", "&": r"\&", "_": r"\_", "^": r"\textasciicircum{}", "~": r"\textasciitilde{}"}
    return "".join(escape.get(char, char) for char in str(value))


def _display(value, digits=3):
    return "--" if value is None else f"{value:.{digits}f}"


def _p_value(value):
    return "--" if value is None else f"{value:.5g}"


def _tex_tables(case_rows, summary):
    prefix = [r"\begingroup", r"\scriptsize", r"\setlength{\tabcolsep}{2.5pt}"]
    case_lines = list(prefix)
    for dataset in DATASETS:
        rows = [r for r in case_rows if r["dataset"] == dataset]
        # Short tabulars permit page breaks between datasets or long blocks,
        # without requiring a LaTeX package or an external floating environment.
        for start in range(0, len(rows), 24):
            case_lines.extend([r"\par\noindent\begin{tabular}{ll*{9}{r}}\hline",
                               r"& & \multicolumn{3}{c}{Dice (\%)} & \multicolumn{3}{c}{IoU (\%)} & "
                               + rf"\multicolumn{{3}}{{c}}{{HD95 ({_HD_UNITS[dataset]})}} \\",
                               r"Dataset & Case ID & FP32 & SE-AUX & $\Delta$ & FP32 & SE-AUX & $\Delta$ & "
                               r"FP32 & SE-AUX & $\Delta$ \\ \hline"])
            for row in rows[start:start + 24]:
                cells = [_latex_escape(row["dataset"]), _latex_escape(row["case_id"])]
                cells.extend(_display(row[f"{metric}_{field}"]) for metric in _METRICS
                             for field in ("fp32", "se_aux", "difference"))
                case_lines.append(" & ".join(cells) + r" \\")
            case_lines.append(r"\hline\end{tabular}\par\medskip")
    case_lines.extend([r"\noindent $\Delta$ is SE-AUX minus FP32. Dice and IoU changes are percentage points.\par",
                       r"\endgroup"])

    summary_lines = prefix + [
        r"\par\noindent\begin{tabular}{ll*{10}{r}}\hline",
        r"& & \multicolumn{2}{c}{Pairs} & \multicolumn{2}{c}{Evaluator} & \multicolumn{2}{c}{Matched} "
        r"& \multicolumn{2}{c}{Paired difference} & \multicolumn{2}{c}{Permutation} \\",
        r"Dataset & Metric & Valid & Excl. & FP32 & SE-AUX & FP32 & SE-AUX & Mean & 95\% CI & $p$ & "
        r"$p_{\mathrm{Holm}}$ \\ \hline"]
    for row in summary:
        metric = {"dice": "Dice", "iou": "IoU", "hd95": "HD95"}[row["metric"]]
        ci = "--" if row["ci95_low"] is None else f"[{_display(row['ci95_low'])}, {_display(row['ci95_high'])}]"
        cells = [_latex_escape(row["dataset"]), metric, str(row["valid_pairs"]), str(row["excluded_pairs"])]
        cells.extend(_display(row[key]) for key in ("evaluator_fp32_mean", "evaluator_se_aux_mean",
                                                    "matched_fp32_mean", "matched_se_aux_mean", "mean_paired_difference"))
        summary_lines.append(" & ".join(cells + [ci, _p_value(row["permutation_p"]), _p_value(row["holm_adjusted_p"])]) + r" \\")
    summary_lines.extend([r"\hline\end{tabular}\par\smallskip",
                          r"\noindent Dice and IoU are percentages with changes in percentage points. "
                          r"HD95 uses voxels for Synapse, mm for ACDC and pixels for Cataract1k. "
                          r"Changes are SE-AUX minus FP32. Matched means weight each scan, patient or surgery equally. "
                          r"The Cataract1k evaluator weights each eligible frame equally. "
                          r"Intervals use a 95\% paired percentile bootstrap. Permutation tests are two-sided. "
                          r"Holm adjustment covers all nine planned dataset-by-metric tests.\par",
                          r"\endgroup"])
    return "\n".join(case_lines) + "\n", "\n".join(summary_lines) + "\n"


def generate_comparisons(output_directory, run_id):
    """Reopen the six successful runs, verify membership, then write the four tables."""
    directory = Path(output_directory)
    case_rows, summary = [], []
    for i, dataset in enumerate(DATASETS):
        reports, groups = _load_pair(directory, dataset, run_id)
        cases, tests = _dataset_comparison(dataset, reports, groups, i)
        case_rows.extend(cases)
        summary.extend(tests)
    _adjust_holm(summary)
    tex_cases, tex_summary = _tex_tables(case_rows, summary)
    with tempfile.TemporaryDirectory(dir=directory) as tmp:
        stage = Path(tmp)
        for name, rows, latex in (("paired_cases", case_rows, tex_cases), ("paired_summary", summary, tex_summary)):
            with (stage / f"{name}.csv").open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            (stage / f"{name}.tex").write_text(latex, encoding="utf-8")
        for path in sorted(stage.iterdir()):
            path.replace(directory / path.name)

    print("SE-AUX minus FP32, paired by scan, patient or surgery. Holm adjustment covers nine dataset-by-metric tests.")
    print("Dataset     Metric  Valid/Excluded   FP32    SE-AUX   Difference [95% CI] (unit)   p   Holm p")
    for row in summary:
        print(f'{row["dataset"]:11} {row["metric"]:5} {row["valid_pairs"]:4}/{row["excluded_pairs"]:<4} '
              f'{_display(row["matched_fp32_mean"]):>8} {_display(row["matched_se_aux_mean"]):>8}  '
              f'{_display(row["mean_paired_difference"])} [{_display(row["ci95_low"])}, {_display(row["ci95_high"])}] '
              f'({row["difference_unit"]})   {_p_value(row["permutation_p"])}   {_p_value(row["holm_adjusted_p"])}')


if __name__ == "__main__":
    if sys.argv[1:] == ["--worker"]:
        sys.path.insert(0, str(SCRIPT.parents[1]))
        _run_dataset(json.load(sys.stdin))
    else:
        try:
            main()
        except (OSError, RuntimeError, ValueError) as error:
            sys.exit(str(error))
