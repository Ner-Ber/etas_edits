#!/usr/bin/env python3
"""Statistical comparison of the NumPy and TFP Kumaraswamy-mixture magnitude samplers.

Both samplers are checked against the analytic mixture CDF, not against each other
only, so a shared bias would still show up.

Modes:
  synthetic   Fixed and random mixture parameter vectors (n = 1, 2, 3 components).
  magnet      Per-event mixture parameters predicted by a trained MAGNET model on its
              own test split (real conditional distributions, incl. aftershock bursts).

Per case and sampler: probability integral transform (PIT) of every draw under the
analytic CDF -> one-sample KS and Cramer-von Mises vs Uniform(0, 1); binomial z-tests
on both tails at p = 1e-2, 1e-3, 1e-4; z-test of the sample mean against the
analytic mean; two-sample KS between samplers; count of draws exactly on 0 or 1.

TFP draws use float32 parameters, as on the old FINE path; NumPy draws use the same
float32-rounded parameters cast to float64, as on the new path.

Example:
  python runnable_code/compare_kumaraswamy_samplers.py synthetic --out results/sampler_comparison_20261130
  python runnable_code/compare_kumaraswamy_samplers.py magnet --out results/sampler_comparison_20261130 \
      --model-dir outputs/benchmark_matrix/.../_repetition_0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
from pathlib import Path
import sys
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import special
from scipy import stats
import tensorflow as tf

from eq_mag_prediction.forecasting import metrics
from eq_mag_prediction.forecasting import one_region_model

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import etas.kumaraswamy_sampling as kumaraswamy_sampling
import etas.magnet_inference as magnet_inference
import etas.magnet_inference_cache as magnet_inference_cache

logging.getLogger("matplotlib").setLevel(logging.WARNING)

TAIL_PROBS = (1e-2, 1e-3, 1e-4)
RIDGECREST_UNIX = int(pd.Timestamp("2019-07-04").timestamp())


def split_params(params: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return a, b and normalized weights, each shaped (M, n), from (M, 3n) rows."""
    arr = np.atleast_2d(np.asarray(params, dtype=np.float64))
    n = arr.shape[1] // 3
    weights = arr[:, 2 * n:]
    return arr[:, :n], arr[:, n:2 * n], weights / weights.sum(axis=1, keepdims=True)


def mixture_cdf_and_sf(x: np.ndarray, params: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Analytic mixture CDF and survival function.

    ``x`` is (K, M) and ``params`` is (M, 3n); row m of ``params`` applies to column m of
    ``x``. Both tails are computed directly so neither loses precision near 0 or 1.
    """
    a, b, w = split_params(params)
    x = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    cdf = np.zeros_like(x)
    sf = np.zeros_like(x)
    with np.errstate(divide="ignore"):
        for k in range(a.shape[1]):
            log_tail = b[:, k] * np.log1p(-np.power(x, a[:, k]))
            cdf += w[:, k] * -np.expm1(log_tail)
            sf += w[:, k] * np.exp(log_tail)
    return cdf, sf


def mixture_moment(params: np.ndarray, order: int) -> np.ndarray:
    """E[X^order] per row; Kumaraswamy moment is b * B(1 + order / a, b)."""
    a, b, w = split_params(params)
    comp = np.exp(np.log(b) + special.betaln(1.0 + order / a, b))
    return np.sum(w * comp, axis=1)


def mixture_log_density(x: np.ndarray, params: np.ndarray) -> np.ndarray:
    """Analytic log density of the mixture in normalized (0, 1) space."""
    a, b, w = split_params(params)
    x = np.asarray(x, dtype=np.float64)
    terms = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for k in range(a.shape[1]):
            log_xa = a[:, k] * np.log(x)
            terms.append(
                np.log(w[:, k]) + np.log(a[:, k]) + np.log(b[:, k])
                + (a[:, k] - 1.0) * np.log(x)
                + (b[:, k] - 1.0) * np.log1p(-np.exp(log_xa))
            )
    return special.logsumexp(np.stack(terms, axis=0), axis=0)


def draw_numpy(params32: np.ndarray, n_draws: int, seed: int) -> np.ndarray:
    """(n_draws, M) draws with the production NumPy sampler."""
    rng = np.random.default_rng(seed)
    tiled = np.tile(params32.astype(np.float64), (n_draws, 1))
    flat = kumaraswamy_sampling.sample_kumaraswamy_mixture(tiled, rng)
    return flat.reshape(n_draws, params32.shape[0])


def draw_tfp(params32: np.ndarray, n_draws: int, seed: int) -> np.ndarray:
    """(n_draws, M) draws with the production TFP mixture (float32)."""
    instance = metrics.kumaraswamy_mixture_instance(params32.astype(np.float32))
    draws = instance.sample(n_draws, seed=seed).numpy()
    return np.asarray(draws, dtype=np.float64).reshape(n_draws, params32.shape[0])


def binomial_z(count: int, n: int, p: float) -> float:
    return (count - n * p) / np.sqrt(n * p * (1.0 - p))


def sampler_tests(draws: np.ndarray, params: np.ndarray) -> dict[str, float]:
    """Exactness tests of draws (K, M) against the analytic mixture of each column."""
    cdf, sf = mixture_cdf_and_sf(draws, params)
    pit = cdf.reshape(-1)
    n = pit.size
    out: dict[str, float] = {
        "n_draws": n,
        "ks_pvalue": float(stats.kstest(pit, "uniform").pvalue),
        "cvm_pvalue": float(stats.cramervonmises(pit, "uniform").pvalue),
        "n_exact_0": int(np.sum(draws <= 0.0)),
        "n_exact_1": int(np.sum(draws >= 1.0)),
        "max_draw": float(draws.max()),
        "min_draw": float(draws.min()),
    }
    for p in TAIL_PROBS:
        out[f"upper_z_{p:g}"] = binomial_z(int(np.sum(sf.reshape(-1) < p)), n, p)
        out[f"lower_z_{p:g}"] = binomial_z(int(np.sum(pit < p)), n, p)
    mean_true = mixture_moment(params, 1)
    var_true = mixture_moment(params, 2) - mean_true ** 2
    k = draws.shape[0]
    se = np.sqrt(np.sum(var_true) * k) / n
    out["mean_z"] = float((draws.mean() - np.mean(mean_true)) / se)
    return out


def compare_case(params32: np.ndarray, n_draws: int, seed: int) -> dict[str, float]:
    params64 = params32.astype(np.float64)
    row: dict[str, float] = {}
    draws = {}
    for name, fn in (("numpy", draw_numpy), ("tfp", draw_tfp)):
        start = time.perf_counter()
        draws[name] = fn(params32, n_draws, seed)
        row[f"{name}_seconds"] = time.perf_counter() - start
        for key, value in sampler_tests(draws[name], params64).items():
            row[f"{name}_{key}"] = value
    row["two_sample_ks_pvalue"] = float(
        stats.ks_2samp(draws["numpy"].reshape(-1), draws["tfp"].reshape(-1)).pvalue
    )
    return row


def synthetic_cases(n_random: int, seed: int) -> list[tuple[str, np.ndarray]]:
    designed = [
        ("uniform a1 b1", [1.0], [1.0], [1.0]),
        ("U-shape a0.5 b0.5", [0.5], [0.5], [1.0]),
        ("a2 b5", [2.0], [5.0], [1.0]),
        ("a5 b2", [5.0], [2.0], [1.0]),
        ("GR-like a1 b20", [1.0], [20.0], [1.0]),
        ("sharp at 0 a0.8 b60", [0.8], [60.0], [1.0]),
        ("small a a0.2 b3", [0.2], [3.0], [1.0]),
        ("near 1 a20 b0.5", [20.0], [0.5], [1.0]),
        ("peaked a10 b500", [10.0], [500.0], [1.0]),
        ("2-mix 70/30", [1.2, 3.0], [30.0, 8.0], [0.7, 0.3]),
        ("2-mix rare 1% comp", [1.0, 2.0], [20.0, 5.0], [0.99, 0.01]),
        ("2-mix 50/50", [0.7, 1.5], [15.0, 40.0], [0.5, 0.5]),
        ("3-mix", [1.0, 2.0, 0.5], [10.0, 50.0, 3.0], [0.2, 0.5, 0.3]),
    ]
    cases = [(name, np.array([*a, *b, *w])) for name, a, b, w in designed]
    rng = np.random.default_rng(seed)
    for i in range(n_random):
        n = int(rng.integers(1, 4))
        a = np.exp(rng.uniform(np.log(0.3), np.log(20.0), n))
        b = np.exp(rng.uniform(np.log(0.3), np.log(300.0), n))
        w = rng.dirichlet(np.ones(n))
        cases.append((f"random {i:02d} (n={n})", np.concatenate([a, b, w])))
    return cases


def run_synthetic(out_dir: Path, n_draws: int, n_random: int, seed: int) -> pd.DataFrame:
    rows = []
    cases = synthetic_cases(n_random, seed)
    for i, (name, params) in enumerate(cases):
        params32 = params.astype(np.float32)[None, :]
        row = {"case": name, "n_components": params.size // 3, "params": json.dumps(params32[0].tolist())}
        row.update(compare_case(params32, n_draws, seed + i))
        rows.append(row)
        print(f"[synthetic] {i + 1}/{len(cases)} {name}: "
              f"KS numpy={row['numpy_ks_pvalue']:.3f} tfp={row['tfp_ks_pvalue']:.3f} "
              f"2-sample={row['two_sample_ks_pvalue']:.3f}", flush=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(out_dir / "synthetic_cases.csv", index=False)
    plot_synthetic(frame, cases, n_draws, seed, out_dir)
    return frame


def pvalue_qq(ax, pvalues: dict[str, tuple[np.ndarray, str]], title: str) -> None:
    for label, (values, color) in pvalues.items():
        values = np.sort(np.asarray(values, dtype=float))
        expected = (np.arange(1, values.size + 1) - 0.5) / values.size
        ax.plot(expected, values, "o", ms=3, color=color, label=label)
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set_xlabel("Uniform quantile")
    ax.set_ylabel("Sorted p-value")
    ax.set_title(title)
    ax.legend(fontsize=8)


def plot_synthetic(frame, cases, n_draws, seed, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    pvalue_qq(axes[0], {
        "NumPy KS vs analytic": (frame["numpy_ks_pvalue"], "tab:orange"),
        "TFP KS vs analytic": (frame["tfp_ks_pvalue"], "tab:blue"),
        "NumPy vs TFP (2-sample KS)": (frame["two_sample_ks_pvalue"], "tab:green"),
    }, f"A. KS p-values over {len(frame)} parameter sets")
    pvalue_qq(axes[1], {
        "NumPy CvM vs analytic": (frame["numpy_cvm_pvalue"], "tab:orange"),
        "TFP CvM vs analytic": (frame["tfp_cvm_pvalue"], "tab:blue"),
    }, "B. Cramer-von Mises p-values")
    z_cols = [c for c in frame.columns if c.startswith("numpy_") and ("_z_" in c or c.endswith("mean_z"))]
    labels = [c.removeprefix("numpy_") for c in z_cols]
    positions = np.arange(len(z_cols))
    for offset, name, color in ((-0.15, "numpy", "tab:orange"), (0.15, "tfp", "tab:blue")):
        for j, col in enumerate(z_cols):
            vals = frame[f"{name}_{col.removeprefix('numpy_')}"].to_numpy(dtype=float)
            axes[2].plot(np.full(vals.size, j + offset), vals, "o", ms=2.5, color=color, alpha=0.6,
                         label=("NumPy" if name == "numpy" else "TFP") if j == 0 else None)
    axes[2].axhspan(-3, 3, color="0.9", zorder=0)
    axes[2].set_xticks(positions, labels, rotation=45, ha="right", fontsize=8)
    axes[2].set_ylabel("z vs analytic")
    axes[2].set_title("C. Tail exceedance and mean z-scores (grey = |z|<3)")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "synthetic_pvalues.png", dpi=130)
    plt.close(fig)

    examples = [c for c in cases if c[0] in (
        "GR-like a1 b20", "near 1 a20 b0.5", "2-mix rare 1% comp", "3-mix", "U-shape a0.5 b0.5", "peaked a10 b500",
    )]
    fig, axes = plt.subplots(2, len(examples), figsize=(3.2 * len(examples), 6))
    for j, (name, params) in enumerate(examples):
        params32 = params.astype(np.float32)[None, :]
        grid = np.linspace(1e-4, 1 - 1e-4, 400)
        dens = np.exp(mixture_log_density(grid[:, None], params32.astype(np.float64)))[:, 0]
        for sampler, fn, color in (("NumPy", draw_numpy, "tab:orange"), ("TFP", draw_tfp, "tab:blue")):
            draws = fn(params32, n_draws, seed)[:, 0]
            axes[0, j].hist(draws, bins=120, density=True, histtype="step", color=color, label=sampler)
            xs = np.sort(draws)
            cdf, _ = mixture_cdf_and_sf(xs[:, None], params32.astype(np.float64))
            ecdf = np.arange(1, xs.size + 1) / xs.size
            axes[1, j].plot(xs, ecdf - cdf[:, 0], color=color, lw=0.8, label=sampler)
        axes[0, j].plot(grid, dens, "k--", lw=1, label="analytic")
        axes[0, j].set_ylim(0, min(np.nanmax(dens) * 1.3, 50))
        axes[0, j].set_title(name, fontsize=9)
        band = 1.36 / np.sqrt(n_draws)
        axes[1, j].axhspan(-band, band, color="0.9", zorder=0)
        axes[1, j].set_xlabel("u (normalized magnitude)")
    axes[0, 0].legend(fontsize=7)
    axes[0, 0].set_ylabel("density")
    axes[1, 0].set_ylabel("ECDF - analytic CDF\n(grey = 95% KS band)")
    fig.tight_layout()
    fig.savefig(out_dir / "synthetic_examples.png", dpi=130)
    plt.close(fig)


def magnet_test_predictions(model_dir: Path, cache_path: Path) -> dict[str, np.ndarray]:
    """Mixture parameters for every event in the model's own test split (cached)."""
    if cache_path.is_file():
        with np.load(cache_path) as data:
            return {key: data[key] for key in data.files}
    for device in tf.config.list_physical_devices("GPU"):
        tf.config.experimental.set_memory_growth(device, True)
    session = magnet_inference.get_magnet_generator(str(model_dir)).session
    session.warm()
    domain = session.original_domain
    features_and_models = one_region_model.load_features_and_construct_models(
        domain, session.all_encoders, str(model_dir),
        cache_dir=str(session.cache_dir), scaler_saving_dir=None,
    )
    predictions = np.asarray(session.loaded_model.predict(
        one_region_model.features_in_order(features_and_models, 2), verbose=0,
    ), dtype=np.float32)
    times = np.asarray(magnet_inference_cache.catalog_times_to_unix_seconds(domain.event_times), dtype=np.int64)
    mask = (times >= int(domain.test_start_time)) & (times < int(domain.test_end_time))
    result = {
        "predictions": predictions,
        "time_unix": times[mask],
        "magnitude": np.asarray(domain.event_magnitudes, dtype=float)[mask],
        "shift": np.float64(session.magnitude_shift),
        "stretch": np.float64(session.pdf_support_stretch),
    }
    if result["magnitude"].size != predictions.shape[0]:
        raise RuntimeError(f"{predictions.shape[0]} predictions vs {result['magnitude'].size} test events")
    np.savez(cache_path, **result)
    return result


def run_magnet(out_dir: Path, model_dir: Path, draws_per_event: int, seed: int) -> dict:
    data = magnet_test_predictions(model_dir, out_dir / "magnet_test_predictions.npz")
    params32 = data["predictions"].astype(np.float32)
    params64 = params32.astype(np.float64)
    shift, stretch = float(data["shift"]), float(data["stretch"])
    times = data["time_unix"]
    print(f"[magnet] {params32.shape[0]} test events, {params32.shape[1] // 3} components, "
          f"{draws_per_event} draws/event, shift={shift} stretch={stretch}", flush=True)

    draws, seconds = {}, {}
    for name, fn in (("numpy", draw_numpy), ("tfp", draw_tfp)):
        start = time.perf_counter()
        draws[name] = fn(params32, draws_per_event, seed)
        seconds[name] = time.perf_counter() - start

    subsets = {
        "all test": np.ones(times.size, dtype=bool),
        "before Ridgecrest": times < RIDGECREST_UNIX,
        "Ridgecrest onward": times >= RIDGECREST_UNIX,
    }
    rows = []
    for subset, mask in subsets.items():
        row = {"subset": subset, "n_events": int(mask.sum())}
        for name in ("numpy", "tfp"):
            for key, value in sampler_tests(draws[name][:, mask], params64[mask]).items():
                row[f"{name}_{key}"] = value
        row["two_sample_ks_pvalue"] = float(stats.ks_2samp(
            draws["numpy"][:, mask].reshape(-1), draws["tfp"][:, mask].reshape(-1)).pvalue)
        rows.append(row)
    tests = pd.DataFrame(rows)
    tests.to_csv(out_dir / "magnet_exactness_tests.csv", index=False)

    tail_rows = []
    n_total = draws["numpy"].size
    for m in (3.0, 4.0, 5.0, 6.0, 7.0):
        u = (m - shift) / stretch
        _, sf = mixture_cdf_and_sf(np.full((1, params64.shape[0]), u), params64)
        expected = float(sf.mean())
        row = {"magnitude_threshold": m, "analytic_fraction": expected,
               "observed_catalog_fraction": float(np.mean(data["magnitude"] >= m))}
        for name in ("numpy", "tfp"):
            count = int(np.sum(draws[name] * stretch + shift >= m))
            row[f"{name}_fraction"] = count / n_total
            row[f"{name}_z"] = (count - n_total * expected) / np.sqrt(np.sum(sf * (1 - sf)) * draws_per_event)
        tail_rows.append(row)
    tails = pd.DataFrame(tail_rows)
    tails.to_csv(out_dir / "magnet_tail_fractions.csv", index=False)

    nll = {}
    for name in ("numpy", "tfp"):
        x = np.clip(draws[name], 1e-300, 1 - 1e-16)
        values = -(mixture_log_density(x, params64) - np.log(stretch))
        nll[name] = (float(values.mean()), float(values.std(ddof=1) / np.sqrt(values.size)))
    summary = {
        "n_test_events": int(params32.shape[0]),
        "draws_per_event": draws_per_event,
        "shift": shift,
        "stretch": stretch,
        "seconds": seconds,
        "mean_neg_log_p_of_draws": {k: {"mean": v[0], "sem": v[1]} for k, v in nll.items()},
        "neg_log_p_diff_z": (nll["numpy"][0] - nll["tfp"][0]) / np.hypot(nll["numpy"][1], nll["tfp"][1]),
        "observed_mean_neg_log_p": float(np.mean(-(mixture_log_density(
            np.clip((data["magnitude"][None, :] - shift) / stretch, 1e-10, 1 - 1e-10), params64)[0]
            - np.log(stretch)))),
    }
    (out_dir / "magnet_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    plot_magnet(draws, params64, data, shift, stretch, tails, out_dir)
    print(tests.to_string(), "\n", tails.to_string(), "\n", json.dumps(summary, indent=2), flush=True)
    return summary


def plot_magnet(draws, params64, data, shift, stretch, tails, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    bins = np.linspace(0, 1, 51)
    for name, color, label in (("numpy", "tab:orange", "NumPy"), ("tfp", "tab:blue", "TFP")):
        pit, _ = mixture_cdf_and_sf(draws[name], params64)
        axes[0].hist(pit.reshape(-1), bins=bins, density=True, histtype="step", color=color, label=label)
        mags = np.sort(draws[name].reshape(-1) * stretch + shift)
        ccdf = 1.0 - np.arange(mags.size) / mags.size
        axes[1].semilogy(mags, ccdf, color=color, lw=1, label=f"{label} draws")
    axes[0].axhline(1.0, color="k", ls="--", lw=1)
    axes[0].set_ylim(0.9, 1.1)
    axes[0].set_xlabel("PIT of draw under its event's MAGNET distribution")
    axes[0].set_title("A. PIT (flat = exact sampler)")
    axes[0].legend(fontsize=8)
    grid = np.linspace(shift, shift + stretch - 1e-6, 300)
    _, sf = mixture_cdf_and_sf(np.repeat(((grid - shift) / stretch)[:, None], params64.shape[0], axis=1), params64)
    axes[1].semilogy(grid, sf.mean(axis=1), "k--", lw=1, label="analytic (mean over events)")
    obs = np.sort(data["magnitude"])
    axes[1].semilogy(obs, 1.0 - np.arange(obs.size) / obs.size, color="0.5", lw=1, label="observed test catalog")
    axes[1].set_xlim(shift, 8)
    axes[1].set_ylim(1e-7, 1.1)
    axes[1].set_xlabel("magnitude")
    axes[1].set_ylabel("P(M >= m)")
    axes[1].set_title("B. Pooled magnitude CCDF")
    axes[1].legend(fontsize=8)
    x = np.arange(len(tails))
    axes[2].bar(x - 0.18, tails["numpy_z"], 0.36, color="tab:orange", label="NumPy")
    axes[2].bar(x + 0.18, tails["tfp_z"], 0.36, color="tab:blue", label="TFP")
    axes[2].axhspan(-3, 3, color="0.9", zorder=0)
    axes[2].set_xticks(x, [f"M>={m:g}" for m in tails["magnitude_threshold"]])
    axes[2].set_ylabel("z vs analytic exceedance")
    axes[2].set_title("C. Tail exceedance z-scores")
    axes[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "magnet_comparison.png", dpi=130)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("mode", choices=("synthetic", "magnet"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20261130)
    parser.add_argument("--n-draws", type=int, default=200_000, help="synthetic: draws per parameter set")
    parser.add_argument("--n-random", type=int, default=60, help="synthetic: random parameter sets")
    parser.add_argument("--model-dir", type=Path, help="magnet: trained model _repetition_N directory")
    parser.add_argument("--draws-per-event", type=int, default=50, help="magnet: draws per test event")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.mode == "synthetic":
        run_synthetic(args.out, args.n_draws, args.n_random, args.seed)
    else:
        if args.model_dir is None:
            parser.error("magnet mode needs --model-dir")
        run_magnet(args.out, args.model_dir.resolve(), args.draws_per_event, args.seed)


if __name__ == "__main__":
    main()
