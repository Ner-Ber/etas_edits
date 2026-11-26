#!/usr/bin/env python3
"""Part 3 end-to-end verification: NumPy vs TFP magnitude sampler + integer ingest.

Runs matched FINE rolling continuations with identical Nov 20 ETAS fits and MAGNET
checkpoint (`mc_depth/_repetition_0`) into a dedicated output directory
(`outputs/verify_numpy_sampler_20261126/`) — never touching v3 or Nov 20 outputs.

Modes:
  --mode prepare   Create configs and pre-copy cached Nov 20 ETAS inversions.
  --mode run       Run one worker slice (scenario, sampler, horizons, seeds) and
                   record exact per-window wall-clock + ThinningTimers CSV.
  --mode evaluate  Score -log p via MAGNET, compute Part 3A/3B/3C metrics,
                   check acceptance criteria (<=2 SEM & KS p>0.01), and save
                   summary CSVs + comparison figure.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNABLE_DIR = REPO_ROOT / "runnable_code"
for _p in (str(REPO_ROOT), str(RUNNABLE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import etas.rolling_analysis as rolling_analysis
import rolling_continuation as rolling

NOV20_ROOT = REPO_ROOT / "outputs/verify_step_rng_seed_fix/hauksson_56d"
NOV20_CFG_PATH = REPO_ROOT / "outputs/verify_step_rng_seed_fix/hauksson_56d_config.json"
DEFAULT_OUT_ROOT = REPO_ROOT / "outputs/verify_numpy_sampler_20261126"
RESULTS_DIR = REPO_ROOT / "results/verify_numpy_sampler_20261126"

RIDGECREST_START = "2019-07-06 04:00:00"
RIDGECREST_END = "2019-07-13 04:00:00"
SEEDS_DEFAULT = list(range(10, 20))


def _load_nov20_base_cfg() -> dict:
    return json.loads(NOV20_CFG_PATH.read_text(encoding="utf-8"))


def _build_scenario_cfg(
    *,
    scenario: str,
    sampler: str,
    out_root: Path,
) -> dict:
    cfg = _load_nov20_base_cfg()
    cfg["methods"] = ["FINE"]
    cfg["seed"] = 10
    cfg["n_runs"] = 10
    cfg["inversion_cache_leader_seed"] = None
    cfg["magnet"] = dict(cfg["magnet"])
    cfg["magnet"]["magnitude_sampler"] = sampler
    cfg["output_root"] = str((out_root / f"{scenario}_{sampler}").resolve())
    if scenario == "quiet":
        cfg["timewindow_end"] = "2016-05-23 23:05:46"
        cfg["testwindow_end"] = "2016-07-18 23:05:46"
    elif scenario == "ridgecrest":
        cfg["timewindow_end"] = RIDGECREST_START
        cfg["testwindow_end"] = RIDGECREST_END
        cfg["reuse_inversion_from_step"] = str(
            (NOV20_ROOT / "horizon_7d" / "step_000").resolve()
        )
    else:
        raise ValueError(f"Unknown scenario: {scenario}")
    return cfg


def _preseed_quiet_inversion(scenario_dir: Path, horizon_days: float) -> None:
    """Copy Nov 20 step_000 cached ETAS inversion so zero re-inversion runs."""
    h_name = rolling.horizon_dir_name(horizon_days)
    src_step0 = NOV20_ROOT / h_name / "step_000"
    dst_step0 = scenario_dir / h_name / "step_000"
    src_inv = src_step0 / "inversions"
    dst_inv = dst_step0 / "inversions"
    dst_step0.mkdir(parents=True, exist_ok=True)
    if not dst_inv.exists():
        shutil.copytree(src_inv, dst_inv)
    active_src = json.loads((src_step0 / "active_inversion.json").read_text(encoding="utf-8"))
    inv_id = active_src["inv_id"]
    params_path = dst_inv / f"inv_{inv_id}" / f"parameters_{inv_id}.json"
    assert params_path.is_file(), f"Missing copied params JSON: {params_path}"
    (dst_step0 / "active_inversion.json").write_text(
        json.dumps({"inv_id": inv_id, "parameters_json": str(params_path)}),
        encoding="utf-8",
    )


def prepare_all(out_root: Path) -> None:
    cfg_dir = out_root / "configs"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    for scenario in ("quiet", "ridgecrest"):
        for sampler in ("tfp", "numpy"):
            cfg = _build_scenario_cfg(
                scenario=scenario,
                sampler=sampler,
                out_root=out_root,
            )
            (cfg_dir / f"{scenario}_{sampler}.json").write_text(
                json.dumps(cfg, indent=2) + "\n",
                encoding="utf-8",
            )
            scen_dir = Path(cfg["output_root"])
            scen_dir.mkdir(parents=True, exist_ok=True)
            if scenario == "quiet":
                for h in (0.5, 7.0):
                    _preseed_quiet_inversion(scen_dir, h)
    print(f"Prepared configs and cached inversions under {out_root}", flush=True)


def run_worker(
    *,
    out_root: Path,
    scenario: str,
    sampler: str,
    horizons: list[float],
    seeds: list[int],
    tag: str,
) -> None:
    cfg_path = out_root / "configs" / f"{scenario}_{sampler}.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    scen_dir = Path(cfg["output_root"])
    model_dir = (REPO_ROOT / cfg["magnet"]["model_dir"]).resolve()
    inv_interval = pd.Timedelta(days=float(cfg.get("inversion_interval", 365)))

    timing_dir = out_root / "timings"
    timing_dir.mkdir(parents=True, exist_ok=True)
    timer_tmp = timing_dir / f"_tmp_timer_{tag}_{os.getpid()}.json"
    csv_path = timing_dir / f"timings_{tag}.csv"

    os.environ["ETAS_FINE_THINNING_TIMERS"] = "1"
    os.environ["ETAS_FINE_THINNING_TIMERS_JSON"] = str(timer_tmp)
    os.environ["ETAS_FINE_AH_GPU"] = "1"

    fieldnames = [
        "scenario",
        "sampler",
        "horizon_days",
        "step_index",
        "seed",
        "window_start",
        "window_end",
        "n_events",
        "step_wall_s",
        "thinning_total_s",
        "thinning_a_h_miss_s",
        "thinning_lambda_s",
        "thinning_magnet_s",
        "thinning_other_s",
    ]
    rows: list[dict] = []

    for h in horizons:
        h_dir = scen_dir / rolling.horizon_dir_name(h)
        h_dir.mkdir(parents=True, exist_ok=True)
        steps = rolling.compute_rolling_steps(
            timewindow_start=cfg["timewindow_start"],
            timewindow_end=cfg["timewindow_end"],
            testwindow_end=cfg["testwindow_end"],
            horizon_days=h,
        )
        print(
            f"\n[{tag}] scenario={scenario} sampler={sampler} "
            f"horizon={h:g}d steps={len(steps)} seeds={seeds}",
            flush=True,
        )

        # In quiet mode, step_000 has the copied Nov 20 inversion and all later steps reuse it.
        # In ridgecrest mode, step_000 reuses Nov 20 horizon_7d/step_000 directly.
        fixed_reuse = cfg.get("reuse_inversion_from_step")
        step0_dir = h_dir / rolling.step_dir_name(0)

        for seed in seeds:
            for step in steps:
                s_dir = h_dir / rolling.step_dir_name(step.step_index)
                if fixed_reuse:
                    reuse_dir = Path(fixed_reuse)
                elif step.step_index == 0:
                    reuse_dir = None
                else:
                    reuse_dir = step0_dir

                if timer_tmp.exists():
                    timer_tmp.unlink()

                t0 = time.perf_counter()
                rolling.execute_rolling_step(
                    base_cfg=cfg,
                    step_window=step,
                    step_output_dir=s_dir,
                    repo_root=REPO_ROOT,
                    methods=["FINE"],
                    magnet_model_dir=model_dir,
                    force_inversion=False,
                    force_rerun=False,
                    seed=seed,
                    write_summary=False,
                    reuse_inversion_from_step=reuse_dir,
                )
                wall_s = time.perf_counter() - t0

                timers = {}
                if timer_tmp.is_file():
                    timers = json.loads(timer_tmp.read_text(encoding="utf-8"))

                cat_files = list(s_dir.glob(f"FINE/inv_*/seed_{seed}/forecast_catalog.csv"))
                n_events = 0
                if cat_files:
                    n_events = len(pd.read_csv(cat_files[0]))

                rows.append(
                    {
                        "scenario": scenario,
                        "sampler": sampler,
                        "horizon_days": h,
                        "step_index": step.step_index,
                        "seed": seed,
                        "window_start": str(step.forecast_start),
                        "window_end": str(step.forecast_end),
                        "n_events": n_events,
                        "step_wall_s": f"{wall_s:.6f}",
                        "thinning_total_s": f"{float(timers.get('total', np.nan)):.6f}",
                        "thinning_a_h_miss_s": f"{float(timers.get('a_h_miss', np.nan)):.6f}",
                        "thinning_lambda_s": f"{float(timers.get('lambda_s_total', np.nan)):.6f}",
                        "thinning_magnet_s": f"{float(timers.get('magnet', np.nan)):.6f}",
                        "thinning_other_s": f"{float(timers.get('other', np.nan)):.6f}",
                    }
                )
                # Flush CSV after every step for crash resilience & live monitoring
                with csv_path.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fieldnames)
                    w.writeheader()
                    w.writerows(rows)

    if timer_tmp.exists():
        timer_tmp.unlink()
    print(f"[{tag}] COMPLETE: wrote {len(rows)} rows to {csv_path}", flush=True)


def _finalize_and_score_horizon(
    *,
    horizon_dir: Path,
    cfg_path: Path,
    horizon_days: float,
) -> Path:
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    steps = rolling.compute_rolling_steps(
        timewindow_start=cfg["timewindow_start"],
        timewindow_end=cfg["timewindow_end"],
        testwindow_end=cfg["testwindow_end"],
        horizon_days=horizon_days,
    )
    cached_catalog = rolling._load_parsed_catalog(cfg, REPO_ROOT)
    for step in steps:
        s_dir = horizon_dir / rolling.step_dir_name(step.step_index)
        rolling.finalize_rolling_step(
            base_cfg=cfg,
            step_window=step,
            step_output_dir=s_dir,
            repo_root=REPO_ROOT,
            methods=["FINE"],
            raw_catalog=cached_catalog,
        )
    rolling_analysis.update_cache(
        horizon_dir,
        config_path=cfg_path,
        repo_root=REPO_ROOT,
        methods=["FINE"],
        dh=0.1,
        num_simulations=50,
        progress=lambda msg: print(f"  [score {horizon_dir.parent.name}/{horizon_dir.name}] {msg}", flush=True),
    )
    return horizon_dir / "analysis_cache" / "magnitude_likelihoods.csv"


def _horizon_metrics(horizon_dir: Path, horizon_days: float) -> dict:
    ml_path = horizon_dir / "analysis_cache" / "magnitude_likelihoods.csv"
    df = pd.read_csv(ml_path)
    fine = df[(df["population"] == "forecast") & (df["source"] == "FINE")].copy()
    fine["nll"] = -np.log(fine["fine_likelihood"])

    per_seed_nll = fine.groupby("seed")["nll"].mean()
    per_seed_cnt = fine.groupby("seed").size().reindex(SEEDS_DEFAULT, fill_value=0)

    n_total = int(len(fine))
    n_m5 = int((fine["magnitude"] >= 5.0).sum())
    frac_m5 = n_m5 / n_total if n_total else np.nan
    frac_m5_se = np.sqrt(frac_m5 * (1.0 - frac_m5) / n_total) if n_total else np.nan

    # Time-bin CV over 10 equal bins of [0, horizon_days] relative to each step's window start
    dts = []
    for mf in sorted(horizon_dir.glob("step_*/FINE/inv_*/seed_*/realization_meta.json")):
        meta = json.loads(mf.read_text(encoding="utf-8"))
        t0 = pd.Timestamp(meta["timewindow_end"])
        cat = pd.read_csv(mf.parent / "forecast_catalog.csv")
        if len(cat):
            t = pd.to_datetime(cat["time"])
            dts.append(((t - t0) / pd.Timedelta("1D")).to_numpy())
    dts_all = np.concatenate(dts) if dts else np.array([], dtype=float)
    counts_10, _ = np.histogram(dts_all, bins=np.linspace(0.0, float(horizon_days), 11))
    time_bin_cv = float(counts_10.std(ddof=0) / counts_10.mean()) if counts_10.mean() > 0 else np.nan

    return {
        "n_events": n_total,
        "count_per_seed_mean": float(per_seed_cnt.mean()),
        "count_per_seed_sem": float(per_seed_cnt.std(ddof=1) / np.sqrt(len(per_seed_cnt))),
        "nll_seed_mean": float(per_seed_nll.mean()),
        "nll_seed_sem": float(per_seed_nll.std(ddof=1) / np.sqrt(len(per_seed_nll))),
        "nll_pooled_mean": float(fine["nll"].mean()),
        "nll_pooled_sem": float(fine["nll"].std(ddof=1) / np.sqrt(n_total)) if n_total > 1 else np.nan,
        "n_m5": n_m5,
        "frac_m5": float(frac_m5),
        "frac_m5_se": float(frac_m5_se),
        "time_bin_cv": time_bin_cv,
        "time_bin_counts": counts_10.tolist(),
        "magnitudes": fine["magnitude"].to_numpy(dtype=np.float64),
        "per_seed_counts": per_seed_cnt.to_dict(),
        "per_seed_nll": per_seed_nll.to_dict(),
    }


def _z_diff(m1: float, se1: float, m2: float, se2: float) -> float:
    denom = float(np.hypot(se1, se2))
    if denom == 0.0:
        return 0.0 if m1 == m2 else float("inf")
    return abs(m1 - m2) / denom


def evaluate_all(out_root: Path, results_dir: Path) -> int:
    results_dir.mkdir(parents=True, exist_ok=True)
    cfg_dir = out_root / "configs"

    # 1. Finalize + score all 6 horizon dirs
    scored_dirs: dict[tuple[str, str, float], Path] = {}
    for scenario, horizons in (("quiet", (0.5, 7.0)), ("ridgecrest", (7.0,))):
        for sampler in ("tfp", "numpy"):
            cfg_path = cfg_dir / f"{scenario}_{sampler}.json"
            scen_dir = out_root / f"{scenario}_{sampler}"
            for h in horizons:
                h_dir = scen_dir / rolling.horizon_dir_name(h)
                _finalize_and_score_horizon(
                    horizon_dir=h_dir,
                    cfg_path=cfg_path,
                    horizon_days=h,
                )
                scored_dirs[(scenario, sampler, h)] = h_dir

    # 2. Compute Part 3A metrics (quiet 0.5d & 7d: nov20 vs tfp vs numpy)
    quiet_rows = []
    checks = []
    quiet_metrics: dict[tuple[str, float], dict] = {}
    for h in (0.5, 7.0):
        nov20_m = _horizon_metrics(NOV20_ROOT / rolling.horizon_dir_name(h), h)
        tfp_m = _horizon_metrics(scored_dirs[("quiet", "tfp", h)], h)
        np_m = _horizon_metrics(scored_dirs[("quiet", "numpy", h)], h)
        quiet_metrics[("nov20", h)] = nov20_m
        quiet_metrics[("tfp", h)] = tfp_m
        quiet_metrics[("numpy", h)] = np_m

        for arm_name, m in (("nov20_fixed", nov20_m), ("tfp", tfp_m), ("numpy", np_m)):
            quiet_rows.append(
                {
                    "horizon_days": h,
                    "arm": arm_name,
                    "n_events": m["n_events"],
                    "events_per_seed_mean": m["count_per_seed_mean"],
                    "events_per_seed_sem": m["count_per_seed_sem"],
                    "mean_neg_log_p": m["nll_seed_mean"],
                    "sem_neg_log_p": m["nll_seed_sem"],
                    "pooled_neg_log_p": m["nll_pooled_mean"],
                    "n_m_ge_5": m["n_m5"],
                    "frac_m_ge_5_pct": m["frac_m5"] * 100.0,
                    "frac_m_ge_5_se_pct": m["frac_m5_se"] * 100.0,
                    "time_bin_cv": m["time_bin_cv"],
                }
            )

        ks_q = stats.ks_2samp(np_m["magnitudes"], tfp_m["magnitudes"])
        z_cnt = _z_diff(
            np_m["count_per_seed_mean"],
            np_m["count_per_seed_sem"],
            tfp_m["count_per_seed_mean"],
            tfp_m["count_per_seed_sem"],
        )
        z_nll = _z_diff(
            np_m["nll_seed_mean"],
            np_m["nll_seed_sem"],
            tfp_m["nll_seed_mean"],
            tfp_m["nll_seed_sem"],
        )
        z_m5 = _z_diff(
            np_m["frac_m5"], np_m["frac_m5_se"], tfp_m["frac_m5"], tfp_m["frac_m5_se"]
        )
        checks.extend(
            [
                ("quiet", h, "events_per_seed_z", z_cnt, z_cnt <= 2.0),
                ("quiet", h, "mean_neg_log_p_z", z_nll, z_nll <= 2.0),
                ("quiet", h, "frac_m_ge_5_z", z_m5, z_m5 <= 2.0),
                ("quiet", h, "mag_ks_pvalue", float(ks_q.pvalue), float(ks_q.pvalue) > 0.01),
            ]
        )

    # 3. Compute Part 3B metrics (Ridgecrest 7d: tfp vs numpy)
    rc_tfp = _horizon_metrics(scored_dirs[("ridgecrest", "tfp", 7.0)], 7.0)
    rc_np = _horizon_metrics(scored_dirs[("ridgecrest", "numpy", 7.0)], 7.0)
    rc_ks = stats.ks_2samp(rc_np["magnitudes"], rc_tfp["magnitudes"])
    rc_z_cnt = _z_diff(
        rc_np["count_per_seed_mean"],
        rc_np["count_per_seed_sem"],
        rc_tfp["count_per_seed_mean"],
        rc_tfp["count_per_seed_sem"],
    )
    rc_z_nll = _z_diff(
        rc_np["nll_seed_mean"],
        rc_np["nll_seed_sem"],
        rc_tfp["nll_seed_mean"],
        rc_tfp["nll_seed_sem"],
    )
    rc_z_m5 = _z_diff(
        rc_np["frac_m5"], rc_np["frac_m5_se"], rc_tfp["frac_m5"], rc_tfp["frac_m5_se"]
    )
    checks.extend(
        [
            ("ridgecrest", 7.0, "events_per_seed_z", rc_z_cnt, rc_z_cnt <= 2.0),
            ("ridgecrest", 7.0, "mean_neg_log_p_z", rc_z_nll, rc_z_nll <= 2.0),
            ("ridgecrest", 7.0, "frac_m_ge_5_z", rc_z_m5, rc_z_m5 <= 2.0),
            ("ridgecrest", 7.0, "mag_ks_pvalue", float(rc_ks.pvalue), float(rc_ks.pvalue) > 0.01),
        ]
    )

    rc_rows = []
    for arm_name, m in (("tfp", rc_tfp), ("numpy", rc_np)):
        rc_rows.append(
            {
                "window": f"{RIDGECREST_START} -> {RIDGECREST_END}",
                "arm": arm_name,
                "n_events_total": m["n_events"],
                "events_per_realization_mean": m["count_per_seed_mean"],
                "events_per_realization_sem": m["count_per_seed_sem"],
                "mean_neg_log_p": m["nll_seed_mean"],
                "sem_neg_log_p": m["nll_seed_sem"],
                "pooled_neg_log_p": m["nll_pooled_mean"],
                "n_m_ge_5": m["n_m5"],
                "frac_m_ge_5_pct": m["frac_m5"] * 100.0,
                "frac_m_ge_5_se_pct": m["frac_m5_se"] * 100.0,
                "ks_stat_vs_tfp": float(rc_ks.statistic) if arm_name == "numpy" else 0.0,
                "ks_pvalue_vs_tfp": float(rc_ks.pvalue) if arm_name == "numpy" else 1.0,
            }
        )

    # 4. Part 3C wall-clock summary from timing CSVs
    timing_files = sorted((out_root / "timings").glob("timings_*.csv"))
    tdf = pd.concat([pd.read_csv(p) for p in timing_files], ignore_index=True)
    for col in (
        "step_wall_s",
        "thinning_total_s",
        "thinning_a_h_miss_s",
        "thinning_lambda_s",
        "thinning_magnet_s",
        "thinning_other_s",
    ):
        tdf[col] = pd.to_numeric(tdf[col], errors="coerce")
    # Warm-A_h windows: exclude the single one-time cold A_h GPU precomputation (>20s a_h_miss)
    tdf["is_cold_ah"] = tdf["thinning_a_h_miss_s"] > 20.0

    wall_rows = []
    for (scenario, h), grp in tdf.groupby(["scenario", "horizon_days"]):
        tfp_g = grp[grp["sampler"] == "tfp"]
        np_g = grp[grp["sampler"] == "numpy"]
        tfp_warm = tfp_g[~tfp_g["is_cold_ah"]]
        np_warm = np_g[~np_g["is_cold_ah"]]
        wall_rows.append(
            {
                "scenario": scenario,
                "horizon_days": h,
                "n_windows_tfp": len(tfp_g),
                "n_windows_numpy": len(np_g),
                "n_warm_tfp": len(tfp_warm),
                "n_warm_numpy": len(np_warm),
                "mean_step_wall_all_tfp_s": float(tfp_g["step_wall_s"].mean()),
                "mean_step_wall_all_numpy_s": float(np_g["step_wall_s"].mean()),
                "speedup_step_wall_all": float(
                    tfp_g["step_wall_s"].mean() / np_g["step_wall_s"].mean()
                ),
                "mean_step_wall_warm_tfp_s": float(tfp_warm["step_wall_s"].mean()),
                "mean_step_wall_warm_numpy_s": float(np_warm["step_wall_s"].mean()),
                "speedup_step_wall_warm": float(
                    tfp_warm["step_wall_s"].mean() / np_warm["step_wall_s"].mean()
                ),
                "mean_thinning_warm_tfp_s": float(tfp_warm["thinning_total_s"].mean()),
                "mean_thinning_warm_numpy_s": float(np_warm["thinning_total_s"].mean()),
                "speedup_thinning_warm": float(
                    tfp_warm["thinning_total_s"].mean() / np_warm["thinning_total_s"].mean()
                ),
                "mean_magnet_warm_tfp_s": float(tfp_warm["thinning_magnet_s"].mean()),
                "mean_magnet_warm_numpy_s": float(np_warm["thinning_magnet_s"].mean()),
                "speedup_magnet_warm": float(
                    tfp_warm["thinning_magnet_s"].mean() / np_warm["thinning_magnet_s"].mean()
                ),
                "ms_per_event_magnet_tfp": float(
                    1e3 * tfp_warm["thinning_magnet_s"].sum() / max(1, tfp_warm["n_events"].sum())
                ),
                "ms_per_event_magnet_numpy": float(
                    1e3 * np_warm["thinning_magnet_s"].sum() / max(1, np_warm["n_events"].sum())
                ),
            }
        )

    quiet_df = pd.DataFrame(quiet_rows)
    rc_df = pd.DataFrame(rc_rows)
    wall_df = pd.DataFrame(wall_rows)
    checks_df = pd.DataFrame(
        checks, columns=["scenario", "horizon_days", "metric", "value", "passed"]
    )

    quiet_df.to_csv(results_dir / "part3a_quiet_comparison.csv", index=False)
    rc_df.to_csv(results_dir / "part3b_ridgecrest_comparison.csv", index=False)
    wall_df.to_csv(results_dir / "part3c_wallclock_comparison.csv", index=False)
    tdf.to_csv(results_dir / "part3c_per_window_timings.csv", index=False)
    checks_df.to_csv(results_dir / "part3_acceptance_checks.csv", index=False)

    # 5. Plot summary comparison figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6))

    # Panel A: mean -log p across quiet 0.5d, quiet 7d, ridgecrest 7d
    ax = axes[0]
    labels = ["Quiet 0.5 d", "Quiet 7 d", "Ridgecrest 7 d"]
    x = np.arange(len(labels))
    w = 0.25
    tfp_means = [
        quiet_metrics[("tfp", 0.5)]["nll_seed_mean"],
        quiet_metrics[("tfp", 7.0)]["nll_seed_mean"],
        rc_tfp["nll_seed_mean"],
    ]
    tfp_sems = [
        quiet_metrics[("tfp", 0.5)]["nll_seed_sem"],
        quiet_metrics[("tfp", 7.0)]["nll_seed_sem"],
        rc_tfp["nll_seed_sem"],
    ]
    np_means = [
        quiet_metrics[("numpy", 0.5)]["nll_seed_mean"],
        quiet_metrics[("numpy", 7.0)]["nll_seed_mean"],
        rc_np["nll_seed_mean"],
    ]
    np_sems = [
        quiet_metrics[("numpy", 0.5)]["nll_seed_sem"],
        quiet_metrics[("numpy", 7.0)]["nll_seed_sem"],
        rc_np["nll_seed_sem"],
    ]
    nov_means = [
        quiet_metrics[("nov20", 0.5)]["nll_seed_mean"],
        quiet_metrics[("nov20", 7.0)]["nll_seed_mean"],
        np.nan,
    ]
    nov_sems = [
        quiet_metrics[("nov20", 0.5)]["nll_seed_sem"],
        quiet_metrics[("nov20", 7.0)]["nll_seed_sem"],
        0.0,
    ]
    ax.bar(x - w, nov_means, width=w, yerr=nov_sems, capsize=3, color="#8c8c8c", label="Nov 20 (TFP)")
    ax.bar(x, tfp_means, width=w, yerr=tfp_sems, capsize=3, color="#4c78a8", label="TFP (re-run)")
    ax.bar(x + w, np_means, width=w, yerr=np_sems, capsize=3, color="#f58518", label="NumPy + int")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Mean −log p(m) ± SEM (seeds 10..19)")
    ax.set_title("A. Forecast Magnitude NLL Parity")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3)

    # Panel B: Ridgecrest pooled magnitude CCDF (tail check)
    ax = axes[1]
    m_tfp = np.sort(rc_tfp["magnitudes"])
    m_np = np.sort(rc_np["magnitudes"])
    ccdf_tfp = 1.0 - np.arange(len(m_tfp)) / max(1, len(m_tfp))
    ccdf_np = 1.0 - np.arange(len(m_np)) / max(1, len(m_np))
    ax.step(m_tfp, ccdf_tfp, where="post", color="#4c78a8", lw=1.8, label=f"TFP (n={len(m_tfp)})")
    ax.step(m_np, ccdf_np, where="post", color="#f58518", lw=1.8, ls="--", label=f"NumPy (n={len(m_np)})")
    ax.axvline(5.0, color="crimson", ls=":", lw=1.0, alpha=0.8, label="M = 5.0")
    ax.set_yscale("log")
    ax.set_xlabel("Simulated magnitude M")
    ax.set_ylabel("P(M ≥ m) (CCDF)")
    ax.set_title(f"B. Ridgecrest 7 d Tail (KS p={rc_ks.pvalue:.3f})")
    ax.legend(fontsize=8)
    ax.grid(True, which="both", alpha=0.25)

    # Panel C: Warm thinning & MAGNET wall-clock per window on Ridgecrest 7d + Quiet 7d
    ax = axes[2]
    rc_row = wall_df[(wall_df["scenario"] == "ridgecrest") & (wall_df["horizon_days"] == 7.0)].iloc[0]
    q7_row = wall_df[(wall_df["scenario"] == "quiet") & (wall_df["horizon_days"] == 7.0)].iloc[0]
    q05_row = wall_df[(wall_df["scenario"] == "quiet") & (wall_df["horizon_days"] == 0.5)].iloc[0]
    cats = ["Quiet 0.5 d\n(MAGNET)", "Quiet 7 d\n(MAGNET)", "Ridgecrest 7 d\n(MAGNET)", "Ridgecrest 7 d\n(Warm step)"]
    tfp_vals = [
        q05_row["mean_magnet_warm_tfp_s"],
        q7_row["mean_magnet_warm_tfp_s"],
        rc_row["mean_magnet_warm_tfp_s"],
        rc_row["mean_step_wall_warm_tfp_s"],
    ]
    np_vals = [
        q05_row["mean_magnet_warm_numpy_s"],
        q7_row["mean_magnet_warm_numpy_s"],
        rc_row["mean_magnet_warm_numpy_s"],
        rc_row["mean_step_wall_warm_numpy_s"],
    ]
    xc = np.arange(len(cats))
    ax.bar(xc - 0.18, tfp_vals, width=0.35, color="#4c78a8", label="TFP + Timestamp")
    ax.bar(xc + 0.18, np_vals, width=0.35, color="#f58518", label="NumPy + int")
    for idx_c, (tv, nv) in enumerate(zip(tfp_vals, np_vals)):
        if nv > 0:
            ax.text(
                idx_c,
                max(tv, nv) * 1.06,
                f"{tv / nv:.1f}×",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
    ax.set_xticks(xc)
    ax.set_xticklabels(cats, fontsize=8)
    ax.set_ylabel("Mean seconds / window (warm A_h)")
    ax.set_yscale("log")
    ax.set_title("C. End-to-End Wall-Clock Speedup")
    ax.legend(fontsize=8)
    ax.grid(axis="y", which="both", alpha=0.25)

    fig.tight_layout()
    fig_path = results_dir / "part3_numpy_vs_tfp_verification.png"
    fig.savefig(fig_path, dpi=160)
    plt.close(fig)

    print("\n=== PART 3A: QUIET 56-DAY COMPARISON ===", flush=True)
    print(quiet_df.to_string(index=False), flush=True)
    print("\n=== PART 3B: RIDGECREST 7-DAY COMPARISON ===", flush=True)
    print(rc_df.to_string(index=False), flush=True)
    print("\n=== PART 3C: WALL-CLOCK COMPARISON ===", flush=True)
    print(wall_df.to_string(index=False), flush=True)
    print("\n=== ACCEPTANCE CHECKS (<=2 SEM & KS p>0.01) ===", flush=True)
    print(checks_df.to_string(index=False), flush=True)

    all_passed = bool(checks_df["passed"].all())
    print(f"\nOVERALL ACCEPTANCE VERDICT: {'PASS' if all_passed else 'FAIL'}", flush=True)
    print(f"Figure written to: {fig_path}", flush=True)
    return 0 if all_passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["prepare", "run", "evaluate"], required=True)
    parser.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    parser.add_argument("--results-dir", type=Path, default=RESULTS_DIR)
    parser.add_argument("--scenario", choices=["quiet", "ridgecrest"], default="quiet")
    parser.add_argument("--sampler", choices=["tfp", "numpy"], default="numpy")
    parser.add_argument("--horizons", default="0.5,7")
    parser.add_argument("--seeds", default="10,11,12,13,14,15,16,17,18,19")
    parser.add_argument("--tag", default="worker")
    args = parser.parse_args()

    if args.mode == "prepare":
        prepare_all(args.out_root.resolve())
        return 0
    if args.mode == "run":
        horizons = [float(x) for x in args.horizons.split(",") if x.strip()]
        seeds = [int(x) for x in args.seeds.split(",") if x.strip()]
        run_worker(
            out_root=args.out_root.resolve(),
            scenario=args.scenario,
            sampler=args.sampler,
            horizons=horizons,
            seeds=seeds,
            tag=args.tag,
        )
        return 0
    return evaluate_all(args.out_root.resolve(), args.results_dir.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
