#!/usr/bin/env python3
"""Learning-rate and batch-size search for the ANSS MAGNET model.

Each cell trains once for ``--max-epochs``. Validation loss at every epoch is
read from ``history.csv``, so the epoch axis is the learning curve of that
run (the trainer writes weights from the last epoch only).

Splits and Kumaraswamy support are required to match the ANSS FINE model
loaded by ``config/rolling_continuation_anss_comcat_bayona.json``:

  train / validation / test times
  CatalogDomain.user_magnitude_threshold  (shift, completeness 3.95)
  pdf_support_stretch                     (4.25 → support [3.95, 8.2])

Architecture, L2 penalties, encoders, depth, and the above-Mc catalog filter
stay at that model's gin. L2 is not in this grid.

Usage::

  python runnable_code/grid_search_anss_magnet.py list
  python runnable_code/grid_search_anss_magnet.py run --index 0
  python runnable_code/grid_search_anss_magnet.py run --lr 1e-4 --batch-size 256
  python runnable_code/grid_search_anss_magnet.py summarize
"""

from __future__ import annotations

import argparse
import fcntl
import json
import pathlib
import shutil
import sys

import gin_text_utils

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "config" / "rolling_continuation_anss_comcat_bayona.json"
# Experiment directory of the MAGNET checkpoint the ANSS FINE walks load.
DEFAULT_REFERENCE = (
    REPO_ROOT
    / "outputs/rolling_continuation_anss_comcat_bayona/_base_magnet"
    / "magnet/model_906859d750f0f7fe08634c2e686d86185e1dd5d5/_repetition_0"
)
DEFAULT_GRID_ROOT = REPO_ROOT / "outputs" / "anss_magnet_hparam_grid"

# Centered on the FINE gin (1e-4, batch 256, 150 epochs).
LEARNING_RATES: tuple[float, ...] = (1e-5, 3e-5, 1e-4, 3e-4)
BATCH_SIZES: tuple[int, ...] = (64, 128, 256, 512)
DEFAULT_MAX_EPOCHS = 300

LOCK_KEYS: tuple[str, ...] = (
    "train_start_time",
    "validation_start_time",
    "test_start_time",
    "test_end_time",
    "CatalogDomain.user_magnitude_threshold",
    "train_and_evaluate_magnitude_prediction_model.pdf_support_stretch",
)
TRAINER_SCOPE = "train_and_evaluate_magnitude_prediction_model"


def grid_cells() -> list[tuple[float, int]]:
    return [(lr, batch) for lr in LEARNING_RATES for batch in BATCH_SIZES]


def cell_name(learning_rate: float, batch_size: int) -> str:
    return f"lr_{learning_rate:.0e}_bs_{batch_size}"


def flat_bindings(gin_path: pathlib.Path) -> dict:
    parsed = gin_text_utils.parse_gin_config(gin_text_utils.read_text_file(gin_path))
    return gin_text_utils.flatten_gin_bindings(parsed.get("bindings", {}))


def locked_support(gin_path: pathlib.Path) -> dict[str, float]:
    """Domain times, completeness shift, and Kumaraswamy stretch."""
    flat = flat_bindings(gin_path)
    missing = [key for key in LOCK_KEYS if key not in flat]
    if missing:
        raise KeyError(f"{gin_path} is missing locked MAGNET keys: {missing}")
    return {key: float(flat[key]) for key in LOCK_KEYS}


def assert_same_support(candidate: pathlib.Path, reference: pathlib.Path) -> dict[str, float]:
    """Reject a working gin whose splits or Kumaraswamy support differ."""
    ref = locked_support(reference)
    got = locked_support(candidate)
    mismatches: list[str] = []
    for key in LOCK_KEYS:
        if abs(got[key] - ref[key]) > 1e-6:
            mismatches.append(f"{key}: working={got[key]} reference={ref[key]}")
    if mismatches:
        raise ValueError(
            "Working gin diverges from the ANSS FINE model on splits or "
            "Kumaraswamy support:\n  " + "\n  ".join(mismatches)
        )
    return got


def history_summary(history_csv: pathlib.Path, learning_rate: float, batch_size: int) -> dict:
    import pandas as pd

    frame = pd.read_csv(history_csv)
    if "val_loss" not in frame.columns:
        raise ValueError(f"{history_csv} has no val_loss column")
    best_row = int(frame["val_loss"].idxmin())
    best_epoch_count = best_row + 1
    summary = {
        "learning_rate": learning_rate,
        "batch_size": batch_size,
        "epochs_trained": int(len(frame)),
        "best_epoch": best_epoch_count,
        "best_val_loss": float(frame.loc[best_row, "val_loss"]),
        "best_train_loss": float(frame.loc[best_row, "loss"]),
        "final_val_loss": float(frame["val_loss"].iloc[-1]),
        "final_train_loss": float(frame["loss"].iloc[-1]),
    }
    for epoch_count in (50, 100, 150, 200, 300):
        index = epoch_count - 1
        if index < len(frame):
            summary[f"val_loss_epoch_{epoch_count}"] = float(frame["val_loss"].iloc[index])
    return summary


def _append_jsonl(path: pathlib.Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        handle.write(json.dumps(row) + "\n")
        fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def _seed_feature_cache(cache_dir: pathlib.Path, reference_gin: pathlib.Path) -> None:
    """Copy the ANSS FINE feature cache when this grid cache is still empty.

    Filenames include the domain id, so a split or support change misses these
    files and the feature script rebuilds them.
    """
    if _feature_cache_ready(cache_dir):
        return
    source = reference_gin.parent.parent / "features_scalers_encoders"
    if not _feature_cache_ready(source):
        return
    print(f"Seeding feature cache from {source}", flush=True)
    cache_dir.mkdir(parents=True, exist_ok=True)
    for path in source.iterdir():
        dest = cache_dir / path.name
        if dest.exists():
            continue
        if path.is_file():
            shutil.copy2(path, dest)


def _feature_cache_ready(cache_dir: pathlib.Path) -> bool:
    if not cache_dir.is_dir():
        return False
    names = [path.name for path in cache_dir.iterdir()]
    return any(name.endswith("_train") for name in names) and any(
        name.endswith("_validation") for name in names
    )


def train_cell(
    *,
    learning_rate: float,
    batch_size: int,
    max_epochs: int,
    repo_root: pathlib.Path,
    config_path: pathlib.Path,
    reference_gin: pathlib.Path,
    grid_root: pathlib.Path,
    force: bool,
) -> dict:
    import MAGNET_ETAS_pipeline as pipeline
    import run_continuation_models as runner

    if not reference_gin.is_file():
        raise FileNotFoundError(f"ANSS FINE reference gin not found: {reference_gin}")

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    magnet = runner.magnet_section(cfg)
    magnet["mode"] = "train"
    magnet["epochs"] = int(max_epochs)
    magnet["batch_size"] = int(batch_size)
    magnet["post_train_report"] = False

    cell_dir = grid_root / cell_name(learning_rate, batch_size)
    work_gin = cell_dir / "magnet_generated" / "working_magnet.gin"
    work_gin.parent.mkdir(parents=True, exist_ok=True)
    template = runner.resolve_gin_for_train(cfg, magnet, repo_root, cell_dir)
    work_gin.write_text(template.read_text(encoding="utf-8"), encoding="utf-8")
    runner.apply_continuation_overrides_to_magnet_gin(
        work_gin,
        cfg,
        repo_root=repo_root,
        magnet=magnet,
        catalog_work_dir=work_gin.parent,
    )
    pipeline.update_gin_parameters(
        str(work_gin),
        {f"{TRAINER_SCOPE}.learning_rate": float(learning_rate)},
    )
    support = assert_same_support(work_gin, reference_gin)
    hypers = gin_text_utils.trainer_hyperparams_from_gin_text(work_gin)
    if abs(float(hypers["learning_rate"]) - learning_rate) > 1e-12:
        raise ValueError(f"learning_rate was not applied: {hypers}")
    if int(hypers["batch_size"]) != int(batch_size) or int(hypers["epochs"]) != int(max_epochs):
        raise ValueError(f"batch/epochs were not applied: {hypers}")

    print(
        "Locked to ANSS FINE support: "
        + ", ".join(f"{key}={value}" for key, value in support.items()),
        flush=True,
    )

    model_parent = cell_dir / "magnet"
    history_csv = model_parent / "_repetition_0" / "history.csv"
    if history_csv.is_file() and not force:
        existing = history_summary(history_csv, learning_rate, batch_size)
        if existing["epochs_trained"] >= max_epochs:
            print(f"Skipping finished cell {cell_dir}", flush=True)
            existing["support"] = support
            existing["history_csv"] = str(history_csv)
            existing["model_dir"] = str(history_csv.parent)
            (cell_dir / "summary.json").write_text(
                json.dumps(existing, indent=2) + "\n", encoding="utf-8"
            )
            return existing

    feature_cache = grid_root / "feature_cache"
    feature_cache.mkdir(parents=True, exist_ok=True)
    lock_path = grid_root / "feature_cache.lock"
    with lock_path.open("a", encoding="utf-8") as lock_handle:
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_EX)
        _seed_feature_cache(feature_cache, reference_gin)
        if force or not _feature_cache_ready(feature_cache):
            print(f"Stage: MAGNET features → {feature_cache}", flush=True)
            pipeline.run_feature_computation(str(work_gin), cache_dir=str(feature_cache))
        else:
            print(f"Reusing MAGNET feature cache {feature_cache}", flush=True)
        fcntl.flock(lock_handle.fileno(), fcntl.LOCK_UN)

    print(f"Stage: train lr={learning_rate} batch={batch_size} epochs={max_epochs}", flush=True)
    # A cancelled run can leave model/ + domain with a short history. The
    # trainer would then skip. Force a new run unless history is already full.
    pipeline.run_magnet_trainer_or_load(
        str(work_gin),
        model_parent,
        cache_dir=str(feature_cache),
        force_retrain=True,
    )
    if not history_csv.is_file():
        raise FileNotFoundError(f"Trainer finished without {history_csv}")
    summary = history_summary(history_csv, learning_rate, batch_size)
    summary["support"] = support
    summary["history_csv"] = str(history_csv)
    summary["model_dir"] = str(model_parent / "_repetition_0")
    (cell_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    _append_jsonl(grid_root / "results.jsonl", summary)
    print(
        f"best_epoch={summary['best_epoch']} best_val_loss={summary['best_val_loss']:.6f} "
        f"final_val_loss={summary['final_val_loss']:.6f}",
        flush=True,
    )
    return summary


def summarize(grid_root: pathlib.Path) -> int:
    rows: list[dict] = []
    for path in sorted(grid_root.glob("*/summary.json")):
        rows.append(json.loads(path.read_text(encoding="utf-8")))
    if not rows:
        print(f"No summary.json under {grid_root}")
        return 1
    rows.sort(key=lambda row: row["best_val_loss"])
    header = (
        f"{'lr':>10} {'batch':>6} {'best_ep':>8} {'best_val':>10} "
        f"{'final_val':>10} {'epochs':>7}"
    )
    print(header)
    for row in rows:
        print(
            f"{row['learning_rate']:>10.1e} {row['batch_size']:>6} "
            f"{row['best_epoch']:>8} {row['best_val_loss']:>10.6f} "
            f"{row['final_val_loss']:>10.6f} {row['epochs_trained']:>7}"
        )
    return 0


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("list", "run", "summarize"))
    parser.add_argument("--index", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-epochs", type=int, default=DEFAULT_MAX_EPOCHS)
    parser.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG)
    parser.add_argument("--reference-gin", type=pathlib.Path, default=DEFAULT_REFERENCE / "config.gin")
    parser.add_argument("--grid-root", type=pathlib.Path, default=DEFAULT_GRID_ROOT)
    parser.add_argument("--repo-root", type=pathlib.Path, default=REPO_ROOT)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    cells = grid_cells()
    if args.command == "list":
        for index, (lr, batch) in enumerate(cells):
            print(f"{index:2d}  {cell_name(lr, batch)}  max_epochs={args.max_epochs}")
        return 0
    if args.command == "summarize":
        return summarize(args.grid_root)
    if args.index is not None:
        if args.index < 0 or args.index >= len(cells):
            raise SystemExit(f"--index {args.index} outside 0..{len(cells) - 1}")
        learning_rate, batch_size = cells[args.index]
    else:
        if args.lr is None or args.batch_size is None:
            raise SystemExit("run requires --index or both --lr and --batch-size")
        learning_rate, batch_size = args.lr, args.batch_size
    train_cell(
        learning_rate=learning_rate,
        batch_size=batch_size,
        max_epochs=args.max_epochs,
        repo_root=args.repo_root,
        config_path=args.config,
        reference_gin=args.reference_gin,
        grid_root=args.grid_root,
        force=args.force,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
