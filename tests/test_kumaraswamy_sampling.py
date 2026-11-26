"""Tests for NumPy Kumaraswamy-mixture magnitude sampling and integer-timestamp ingest.

Covers:
- Unit correctness, analytic CDF KS, TFP agreement, numerical stability, and
  seed independence / global RNG isolation (tests 1–5).
- Integration parity: integer-vs-Timestamp ingest on Ridgecrest, bit-exact TFP
  mode reproduction against pre-change reference, and config-switch smoke (tests 6–8).
- Benchmarks: single-draw sampler speedup, ingest speedup, and 500-event
  per-event MAGNET path speedup writing CSVs to ``results/bench/`` (tests 9–11).
"""

from __future__ import annotations

import csv
import hashlib
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import pytest
from scipy import optimize, stats

import etas.kumaraswamy_sampling as kumaraswamy_sampling
import etas.utility_functions as utility_functions

REPO_ROOT = Path(__file__).resolve().parents[1]
RUNNABLE_DIR = REPO_ROOT / "runnable_code"
FIXTURES_DIR = REPO_ROOT / "tests" / "fixtures"
BENCH_RESULTS_DIR = REPO_ROOT / "results" / "bench"

SIDECAR_PARAMS_PATH = FIXTURES_DIR / "fine_sidecar_kumaraswamy_params.npy"
TFP_PARITY_REF_PATH = FIXTURES_DIR / "tfp_parity_reference_20160523_0p5d.json"
DEFAULT_MODEL_DIR = (
    REPO_ROOT
    / "outputs/benchmark_matrix/benchmark_full_20260801/hauksson/FINE_variants/"
    "mc_depth/magnet/model_9e2618ba26305201f75f50f798fd38c26f05bd5b/_repetition_0"
)
HAUKSSON_CATALOG_PATH = REPO_ROOT / "input_data" / "etas_converted_hauksson.csv"
HAUKSSON_POLYGON_PATH = REPO_ROOT / "input_data" / "hauksson_polygon_from_notebook.npy"


def _load_runnable(name: str):
    if str(RUNNABLE_DIR) not in sys.path:
        sys.path.insert(0, str(RUNNABLE_DIR))
    return importlib.import_module(name)


def _kumaraswamy_mixture_pdf(u: np.ndarray, params_1d: np.ndarray) -> np.ndarray:
    """Analytic mixture PDF f(u) = sum_k w_k a_k b_k u^(a_k - 1) (1 - u^a_k)^(b_k - 1)."""
    p = np.asarray(params_1d, dtype=np.float64).reshape(-1)
    n = p.size // 3
    a = p[:n]
    b = p[n : 2 * n]
    w = p[2 * n :]
    w = w / np.sum(w)
    u_arr = np.asarray(u, dtype=np.float64)
    pdf = np.zeros_like(u_arr, dtype=np.float64)
    for ak, bk, wk in zip(a, b, w):
        ua = np.power(u_arr, ak)
        pdf += wk * ak * bk * np.power(u_arr, ak - 1.0) * np.power(1.0 - ua, bk - 1.0)
    return pdf


def _kumaraswamy_mixture_quantile(q: float, params_1d: np.ndarray) -> float:
    """Exact quantile via root-finding on the analytic mixture CDF."""
    lo = 1e-15
    hi = 1.0 - 1e-15
    return float(
        optimize.brentq(
            lambda x: float(kumaraswamy_sampling.kumaraswamy_mixture_cdf(x, params_1d)) - q,
            lo,
            hi,
            xtol=1e-13,
            rtol=1e-13,
        )
    )


def _build_test_parameter_vectors() -> list[tuple[str, np.ndarray]]:
    """Build >= 15 parameter vectors covering key regimes + committed FINE sidecar."""
    vectors: list[tuple[str, np.ndarray]] = [
        ("n1_a_lt_1", np.array([0.65, 3.5, 1.0], dtype=np.float64)),
        ("n1_b_approx_20", np.array([1.25, 20.5, 2.5], dtype=np.float64)),
        ("n2_a_lt_1_mixed", np.array([0.55, 0.85, 6.0, 22.0, 0.7, 0.3], dtype=np.float64)),
        ("n2_b_approx_20", np.array([1.1, 2.3, 19.8, 21.5, 0.4, 0.6], dtype=np.float64)),
        ("n2_unequal_99_01", np.array([0.9, 2.2, 18.0, 4.0, 0.99, 0.01], dtype=np.float64)),
        ("n2_unequal_01_99_unnorm", np.array([0.75, 1.8, 5.0, 24.0, 0.05, 4.95], dtype=np.float64)),
    ]
    sidecar = np.load(SIDECAR_PARAMS_PATH)
    assert sidecar.ndim == 2 and sidecar.shape[1] == 6 and sidecar.shape[0] >= 12
    for idx in range(sidecar.shape[0]):
        vectors.append((f"sidecar_{idx:02d}", np.asarray(sidecar[idx], dtype=np.float64)))
    return vectors


def _build_tfp_mixture(params_2d: np.ndarray):
    """Build TFP MixtureSameFamily using eq_mag_prediction when available, else TFP."""
    try:
        from eq_mag_prediction.forecasting import metrics

        return metrics.kumaraswamy_mixture_instance(params_2d)
    except ImportError:
        tf = pytest.importorskip("tensorflow")
        tfp = pytest.importorskip("tensorflow_probability")
        t = tf.convert_to_tensor(params_2d)
        n = t.shape[1] // 3
        a = t[:, :n]
        b = t[:, n : 2 * n]
        w = t[:, -n:]
        w = w / tf.expand_dims(tf.reduce_sum(w, axis=1), 1)
        return tfp.distributions.MixtureSameFamily(
            mixture_distribution=tfp.distributions.Categorical(probs=w),
            components_distribution=tfp.distributions.Kumaraswamy(
                a, b, validate_args=True
            ),
            validate_args=True,
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_eq_mag_prediction_and_model() -> Path:
    pytest.importorskip("eq_mag_prediction")
    if not DEFAULT_MODEL_DIR.is_dir():
        pytest.skip(f"MAGNET checkpoint not present: {DEFAULT_MODEL_DIR}")
    return DEFAULT_MODEL_DIR


def _ridgecrest_history_and_replay(session, n_replay: int):
    """Split Hauksson catalog from session.original_domain at 2019-07-04 00:00:00."""
    cat = session.original_domain.earthquakes_catalog.copy()
    cat = cat.sort_values("time", kind="mergesort").reset_index(drop=True)
    split_ts = int(pd.Timestamp("2019-07-04 00:00:00").value // 10**9)
    hist = cat.loc[cat["time"] < split_ts].reset_index(drop=True)
    replay = cat.loc[cat["time"] >= split_ts].iloc[:n_replay].reset_index(drop=True)
    assert len(replay) == n_replay
    assert float(replay["magnitude"].max()) >= 6.4, (
        "Replay slice must include the July 2019 Ridgecrest sequence (M>=6.4)"
    )
    return hist, replay


# ---------------------------------------------------------------------------
# Part 2: Unit tests (1–5)
# ---------------------------------------------------------------------------


@pytest.mark.unit
def test_parameter_layout_and_component_frequencies() -> None:
    """Test 1: layout [a_1..a_n, b_1..b_n, w_1..w_n], n in {1,2}, M in {1,7}, 4-sigma freq."""
    rng = np.random.default_rng(20261126)
    n_draws = 100_000

    # n=1: M=1 and M=7 shape checks
    p_n1_m1 = np.array([[1.4, 8.0, 3.5]], dtype=np.float64)
    out_n1_m1 = kumaraswamy_sampling.sample_kumaraswamy_mixture(p_n1_m1, rng)
    assert out_n1_m1.shape == (1,)
    assert np.all((out_n1_m1 > 0.0) & (out_n1_m1 < 1.0))

    p_n1_m7 = np.column_stack(
        [
            np.linspace(0.5, 2.5, 7),
            np.linspace(2.0, 20.0, 7),
            np.linspace(0.5, 7.0, 7),
        ]
    )
    out_n1_m7 = kumaraswamy_sampling.sample_kumaraswamy_mixture(p_n1_m7, rng)
    assert out_n1_m7.shape == (7,)
    assert np.all((out_n1_m7 > 0.0) & (out_n1_m7 < 1.0))

    # n=2, M=1: well-separated components around u=0.5 with unnormalized weights [3.0, 1.0]
    p_n2_m1 = np.array([[0.25, 40.0, 40.0, 0.25, 3.0, 1.0]], dtype=np.float64)
    single_out = kumaraswamy_sampling.sample_kumaraswamy_mixture(p_n2_m1, rng)
    assert single_out.shape == (1,)
    samples_m1 = kumaraswamy_sampling.sample_kumaraswamy_mixture(
        np.repeat(p_n2_m1, n_draws, axis=0), rng
    )
    assert samples_m1.shape == (n_draws,)
    expected_w0 = 0.75
    emp_w0 = float(np.mean(samples_m1 < 0.5))
    tol = 4.0 * np.sqrt(expected_w0 * (1.0 - expected_w0) / n_draws)
    assert abs(emp_w0 - expected_w0) <= tol

    # n=2, M=7: 7 distinct unnormalized weight pairs in one batch
    raw_weights = np.array(
        [
            [0.10, 0.90],
            [1.0, 3.0],
            [2.5, 2.5],
            [6.0, 4.0],
            [7.5, 2.5],
            [9.0, 1.0],
            [19.0, 1.0],
        ],
        dtype=np.float64,
    )
    p_n2_m7 = np.column_stack(
        [
            np.full(7, 0.25),
            np.full(7, 40.0),
            np.full(7, 40.0),
            np.full(7, 0.25),
            raw_weights[:, 0],
            raw_weights[:, 1],
        ]
    )
    single_m7 = kumaraswamy_sampling.sample_kumaraswamy_mixture(p_n2_m7, rng)
    assert single_m7.shape == (7,)

    # Draw n_draws per row by tiling M=7 across n_draws
    tiled = np.tile(p_n2_m7, (n_draws, 1))
    drawn = kumaraswamy_sampling.sample_kumaraswamy_mixture(tiled, rng).reshape(
        n_draws, 7
    )
    norm_w0 = raw_weights[:, 0] / raw_weights.sum(axis=1)
    for j in range(7):
        emp = float(np.mean(drawn[:, j] < 0.5))
        sigma = np.sqrt(norm_w0[j] * (1.0 - norm_w0[j]) / n_draws)
        assert abs(emp - norm_w0[j]) <= 4.0 * sigma, (
            f"row {j}: emp={emp:.5f}, expected={norm_w0[j]:.5f}, 4sigma={4*sigma:.5f}"
        )


@pytest.mark.unit
def test_matches_analytic_cdf() -> None:
    """Test 2: >=15 vectors (no TFP), 1e5 draws, KS p > 0.01 against analytic CDF."""
    vectors = _build_test_parameter_vectors()
    assert len(vectors) >= 15
    n_draws = 100_000
    rng = np.random.default_rng(20261126)

    for label, vec in vectors:
        tiled = np.broadcast_to(vec.reshape(1, -1), (n_draws, vec.size))
        samples = kumaraswamy_sampling.sample_kumaraswamy_mixture(tiled, rng)
        assert samples.shape == (n_draws,)
        res = stats.kstest(
            samples,
            lambda u, v=vec: kumaraswamy_sampling.kumaraswamy_mixture_cdf(u, v),
        )
        assert res.pvalue > 0.01, (
            f"Analytic CDF KS failed for {label} (params={vec}): "
            f"stat={res.statistic:.5f}, p={res.pvalue:.5g}"
        )


@pytest.mark.unit
def test_agreement_with_tfp() -> None:
    """Test 3: same >=15 vectors, NumPy vs TFP 2-sample KS p>0.01 and 1/5/50/95/99% quantiles <= 3 SE."""
    tf = pytest.importorskip("tensorflow")
    pytest.importorskip("tensorflow_probability")
    vectors = _build_test_parameter_vectors()
    assert len(vectors) >= 15
    n_draws = 100_000
    probs = (0.01, 0.05, 0.50, 0.95, 0.99)

    for idx, (label, vec) in enumerate(vectors):
        rng = np.random.default_rng(20_000 + idx)
        tiled = np.broadcast_to(vec.reshape(1, -1), (n_draws, vec.size))
        np_samples = kumaraswamy_sampling.sample_kumaraswamy_mixture(tiled, rng)

        tf.random.set_seed(30_000 + idx)
        dist = _build_tfp_mixture(vec.reshape(1, -1))
        tfp_samples = np.asarray(dist.sample(n_draws).numpy(), dtype=np.float64).reshape(-1)

        ks = stats.ks_2samp(np_samples, tfp_samples)
        assert ks.pvalue > 0.01, (
            f"NumPy vs TFP KS failed for {label}: stat={ks.statistic:.5f}, p={ks.pvalue:.5g}"
        )

        np_q = np.quantile(np_samples, probs)
        tfp_q = np.quantile(tfp_samples, probs)
        for q_prob, q_np, q_tfp in zip(probs, np_q, tfp_q):
            q_true = _kumaraswamy_mixture_quantile(q_prob, vec)
            pdf_val = float(_kumaraswamy_mixture_pdf(np.array([q_true]), vec)[0])
            se_diff = np.sqrt(2.0 * q_prob * (1.0 - q_prob) / n_draws) / pdf_val
            assert abs(q_np - q_tfp) <= 3.0 * se_diff, (
                f"{label} q={q_prob}: |{q_np:.6g} - {q_tfp:.6g}|={abs(q_np - q_tfp):.6g} "
                f"> 3*SE={3.0 * se_diff:.6g}"
            )


@pytest.mark.unit
def test_support_and_numerical_stability() -> None:
    """Test 4: no NaN/inf, strictly in (0, 1) for a,b in {0.05, 50} and U in {0, 1-eps, 1}."""
    rng = np.random.default_rng(4242)
    extremes = [0.05, 50.0]
    eps = np.finfo(np.float64).eps
    edge_u = np.array(
        [0.0, np.finfo(np.float64).tiny, 1e-16, 0.5, 1.0 - eps, np.nextafter(1.0, 0.0), 1.0],
        dtype=np.float64,
    )

    for a in extremes:
        for b in extremes:
            # Direct inverse CDF on edge U values
            inv = kumaraswamy_sampling.kumaraswamy_inverse_cdf(edge_u, a, b)
            assert np.all(np.isfinite(inv)), f"Non-finite inverse CDF for a={a}, b={b}: {inv}"
            assert np.all((inv > 0.0) & (inv < 1.0)), (
                f"Out of (0,1) for a={a}, b={b}: min={inv.min()}, max={inv.max()}"
            )

            # Random draws for n=1
            p1 = np.repeat(np.array([[a, b, 1.0]], dtype=np.float64), 1000, axis=0)
            s1 = kumaraswamy_sampling.sample_kumaraswamy_mixture(p1, rng)
            assert np.all(np.isfinite(s1)) and np.all((s1 > 0.0) & (s1 < 1.0))

            # Random draws for n=2 mixing extremes
            p2 = np.repeat(
                np.array([[a, 50.0 if a == 0.05 else 0.05, b, 0.05 if b == 50.0 else 50.0, 0.5, 0.5]], dtype=np.float64),
                1000,
                axis=0,
            )
            s2 = kumaraswamy_sampling.sample_kumaraswamy_mixture(p2, rng)
            assert np.all(np.isfinite(s2)) and np.all((s2 > 0.0) & (s2 < 1.0))

    # Stub RNG forcing U = 0.0 and U = 1 - eps through sample_kumaraswamy_mixture
    class _FixedURng:
        def __init__(self, u_val: float):
            self._u_val = float(u_val)

        def random(self, size):
            return np.full(size, self._u_val, dtype=np.float64)

    p_mix = np.array(
        [
            [0.05, 50.0, 0.05, 50.0, 0.5, 0.5],
            [50.0, 0.05, 50.0, 0.05, 0.5, 0.5],
        ],
        dtype=np.float64,
    )
    for forced_u in (0.0, 1.0 - eps, np.nextafter(1.0, 0.0), 1.0):
        out = kumaraswamy_sampling.sample_kumaraswamy_mixture(p_mix, _FixedURng(forced_u))
        assert np.all(np.isfinite(out))
        assert np.all((out > 0.0) & (out < 1.0)), f"forced_u={forced_u} gave {out}"


@pytest.mark.unit
def test_determinism_seed_independence_and_global_rng_isolation() -> None:
    """Test 5: deterministic per (seed, step_index), 200 distinct steps, global np.random untouched."""
    import etas.magnet_inference as magnet_inference

    params = np.load(SIDECAR_PARAMS_PATH)[:1]

    # 1. Same (seed, step_index) -> identical draws across two runs
    rng_seed_a = utility_functions.derive_step_rng_seed(10, 7)
    rng_seed_b = utility_functions.derive_step_rng_seed(10, 7)
    assert rng_seed_a == rng_seed_b
    draws_a = [
        float(
            kumaraswamy_sampling.sample_kumaraswamy_mixture(
                params, rng_a
            )[0]
        )
        for rng_a in [utility_functions.derive_magnitude_rng(rng_seed_a)]
        for _ in range(10)
    ]
    draws_b = [
        float(
            kumaraswamy_sampling.sample_kumaraswamy_mixture(
                params, rng_b
            )[0]
        )
        for rng_b in [utility_functions.derive_magnitude_rng(rng_seed_b)]
        for _ in range(10)
    ]
    assert draws_a == draws_b

    # Same via _sample_from_model_prediction
    m1 = magnet_inference._sample_from_model_prediction(
        params,
        shift=2.4,
        stretch=7.0,
        statistic="sample",
        sampler="numpy",
        rng=utility_functions.derive_magnitude_rng(rng_seed_a),
    )
    m2 = magnet_inference._sample_from_model_prediction(
        params,
        shift=2.4,
        stretch=7.0,
        statistic="sample",
        sampler="numpy",
        rng=utility_functions.derive_magnitude_rng(rng_seed_b),
    )
    assert m1 == m2

    # 2. 200 consecutive step_index values for one seed -> 200 distinct first draws
    first_draws = []
    for step_idx in range(200):
        step_rng_seed = utility_functions.derive_step_rng_seed(10, step_idx)
        mag_rng = utility_functions.derive_magnitude_rng(step_rng_seed)
        first_draws.append(
            float(kumaraswamy_sampling.sample_kumaraswamy_mixture(params, mag_rng)[0])
        )
    assert len(set(first_draws)) == 200

    # 3. Magnitude sampling leaves global np.random state completely unchanged
    np.random.seed(987654)
    state_before = np.random.get_state()

    utility_functions.seed_magnitude_rng(rng_seed_a)
    for _ in range(50):
        _ = magnet_inference._sample_from_model_prediction(
            params,
            shift=2.4,
            stretch=7.0,
            statistic="sample",
            sampler="numpy",
            rng=utility_functions.get_magnitude_rng(),
        )
    state_after = np.random.get_state()
    assert state_before[0] == state_after[0]
    assert np.array_equal(state_before[1], state_after[1])
    assert state_before[2:] == state_after[2:]


@pytest.mark.unit
def test_magnitude_sampler_config_and_meta_wiring(tmp_path: Path) -> None:
    """Verify config validation, default 'numpy', and realization_meta cache keys."""
    runner = _load_runnable("run_continuation_models")
    ens = _load_runnable("continuation_ensemble")

    assert runner.magnet_section({})["magnitude_sampler"] == "numpy"
    assert runner.magnet_section({"magnet": {"mode": "load"}})["magnitude_sampler"] == "numpy"
    assert (
        runner.magnet_section({"magnet": {"mode": "load", "magnitude_sampler": "tfp"}})[
            "magnitude_sampler"
        ]
        == "tfp"
    )
    with pytest.raises(ValueError, match="magnitude_sampler"):
        runner.magnet_section({"magnet": {"mode": "load", "magnitude_sampler": "bogus"}})

    base_cfg = {
        "timewindow_end": "2016-05-23 23:05:46",
        "testwindow_end": "2016-05-24 11:05:46",
        "magnet": {"mode": "load", "magnitude_sampler": "numpy"},
    }
    meta_np = runner.expected_meta_for_method(
        seed=10,
        inv_id="inv1",
        method="FINE",
        cfg=base_cfg,
        a_h_resolution=500,
        magnet_model_dir=tmp_path / "m",
    )
    meta_tfp = runner.expected_meta_for_method(
        seed=10,
        inv_id="inv1",
        method="FINE",
        cfg={**base_cfg, "magnet": {"mode": "load", "magnitude_sampler": "tfp"}},
        a_h_resolution=500,
        magnet_model_dir=tmp_path / "m",
    )
    assert meta_np["magnitude_sampler"] == "numpy"
    assert meta_tfp["magnitude_sampler"] == "tfp"

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "forecast_catalog.csv").write_text("m\n2.5\n", encoding="utf-8")
    ens.write_realization_meta(run_dir, meta_tfp)
    assert ens.realization_meta_matches(run_dir, meta_tfp) is True
    assert ens.realization_meta_matches(run_dir, meta_np) is False


# ---------------------------------------------------------------------------
# Part 2: Integration parity tests (6–8)
# ---------------------------------------------------------------------------


@pytest.mark.integration
def test_integer_ingest_parity_ridgecrest() -> None:
    """Test 6: >=500 Hauksson events incl. July 2019 Ridgecrest; Timestamp vs int ingest."""
    model_dir = _require_eq_mag_prediction_and_model()
    from eq_mag_prediction.utilities import geometry
    import etas.magnet_encoder_incremental as mei
    import etas.magnet_inference as magnet_inference

    gen = magnet_inference.warm_magnet_session(model_dir)
    session = gen.session
    hist, replay = _ridgecrest_history_and_replay(session, n_replay=550)

    state_ts = mei.IncrementalEncoderState(session.all_encoders)
    state_ts.reset(hist)
    state_int = state_ts.copy()

    for row in replay.itertuples(index=False):
        t_int = int(row.time)
        lng = float(row.longitude)
        lat = float(row.latitude)
        mag = float(row.magnitude)
        depth = float(getattr(row, "depth", 0.0))
        loc = geometry.Point(lng=lng, lat=lat)

        feat_ts = state_ts.features_for_example_incremental(t_int, loc)
        feat_int = state_int.features_for_example_incremental(t_int, loc)
        assert feat_ts.keys() == feat_int.keys()
        for key in feat_ts:
            assert np.array_equal(feat_ts[key], feat_int[key]), (
                f"Feature mismatch for encoder {key!r} at time={t_int}"
            )

        altered = {t_int: [[loc]]}
        in_ts = mei.flatten_and_scale_altered_features(
            feat_ts,
            session.all_encoders,
            session.scalers,
            session.location_scalers,
            altered,
        )
        in_int = mei.flatten_and_scale_altered_features(
            feat_int,
            session.all_encoders,
            session.scalers,
            session.location_scalers,
            altered,
        )
        pred_ts = np.asarray(session._model_forward(in_ts))
        pred_int = np.asarray(session._model_forward(in_int))
        assert np.array_equal(pred_ts, pred_int), (
            f"Model prediction mismatch at time={t_int}: max_diff={np.max(np.abs(pred_ts - pred_int))}"
        )

        state_ts.append_row(
            {
                "time": pd.to_datetime(t_int, unit="s"),
                "longitude": lng,
                "latitude": lat,
                "magnitude": mag,
                "depth": depth,
            }
        )
        state_int.append_row(
            {
                "time": t_int,
                "longitude": lng,
                "latitude": lat,
                "magnitude": mag,
                "depth": depth,
            }
        )


def _run_short_fine_config(
    *,
    tmp_path: Path,
    sampler: str,
    seed_start: int,
    n_runs: int,
    inv_dir: Path,
    model_dir: Path,
    use_gpu: bool,
) -> Path:
    runner = _load_runnable("run_continuation_models")
    out_root = tmp_path / f"out_{sampler}"
    out_root.mkdir(parents=True, exist_ok=True)
    cfg = {
        "methods": ["FINE"],
        "fn_catalog": str(HAUKSSON_CATALOG_PATH),
        "shape_coords": str(HAUKSSON_POLYGON_PATH),
        "region": "california",
        "output_root": str(out_root),
        "inversion_output_dir": str(inv_dir),
        "auxiliary_start": "1981-01-01 00:00:00",
        "timewindow_start": "2009-02-03 00:00:00",
        "timewindow_end": "2016-05-23 23:05:46",
        "testwindow_end": "2016-05-24 11:05:46",
        "theta_0": {
            "log10_mu": -5.8,
            "log10_k0": -2.6,
            "a": 1.8,
            "log10_c": -2.5,
            "omega": -0.02,
            "log10_tau": 3.5,
            "log10_d": -0.85,
            "gamma": 1.3,
            "rho": 0.66,
        },
        "mc": 2.4,
        "delta_m": 0,
        "coppersmith_multiplier": 100,
        "a_h_resolution": 500,
        "seed": seed_start,
        "n_runs": n_runs,
        "store_pij": False,
        "store_distances": False,
        "gof_threshold": 1.0,
        "thinning_continuation_options": {"use_gpu": use_gpu},
        "magnet": {
            "mode": "load",
            "model_dir": str(model_dir),
            "gin_config_path": "config/magnet_hauksson_thinning_train.gin",
            "region": "california",
            "override_domain_times": True,
            "encoder_filter": "above_mc",
            "use_depth_as_feature": True,
            "save_predictions": False,
            "prediction_statistics": "sample",
            "magnitude_sampler": sampler,
        },
    }
    cfg_path = tmp_path / f"cfg_{sampler}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    rc = runner.main(
        [
            "--config",
            str(cfg_path),
            "--methods",
            "FINE",
            "--seed",
            str(seed_start),
            "--n-runs",
            str(n_runs),
        ]
    )
    assert rc == 0
    return out_root


@pytest.mark.integration
def test_exact_tfp_parity_with_pre_change_reference(tmp_path: Path) -> None:
    """Test 7: magnitude_sampler='tfp' reproduces pre-change commit 6600545 bit-identically."""
    _require_eq_mag_prediction_and_model()
    ref = json.loads(TFP_PARITY_REF_PATH.read_text(encoding="utf-8"))
    inv_dir = REPO_ROOT / ref["inversion_dir"]
    model_dir = REPO_ROOT / ref["model_dir"]
    if not inv_dir.is_dir():
        pytest.skip(f"Nov 20 reference inversion dir not present: {inv_dir}")

    out_root = _run_short_fine_config(
        tmp_path=tmp_path,
        sampler="tfp",
        seed_start=10,
        n_runs=3,
        inv_dir=inv_dir,
        model_dir=model_dir,
        use_gpu=bool(ref["use_gpu"]),
    )

    inv_id = ref["inversion_id"]
    for seed_str, expected in ref["seeds"].items():
        run_dir = out_root / "FINE" / f"inv_{inv_id}" / f"seed_{seed_str}"
        cat_path = run_dir / "forecast_catalog.csv"
        meta_path = run_dir / "realization_meta.json"
        assert cat_path.is_file(), f"Missing forecast catalog: {cat_path}"
        assert meta_path.is_file(), f"Missing realization meta: {meta_path}"

        df = pd.read_csv(cat_path)
        assert len(df) == expected["row_count"], (
            f"seed {seed_str}: row_count={len(df)} != {expected['row_count']}"
        )
        got_hash = _sha256_file(cat_path)
        assert got_hash == expected["sha256"], (
            f"seed {seed_str}: sha256={got_hash} != {expected['sha256']} "
            f"(pre-change commit {ref['generated_from_commit']})"
        )
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        assert meta["magnitude_sampler"] == "tfp"


@pytest.mark.integration
def test_config_switch_smoke_tfp_and_numpy(tmp_path: Path) -> None:
    """Test 8: short runs with 'tfp' and 'numpy' both complete and record choice in meta."""
    _require_eq_mag_prediction_and_model()
    ref = json.loads(TFP_PARITY_REF_PATH.read_text(encoding="utf-8"))
    inv_dir = REPO_ROOT / ref["inversion_dir"]
    model_dir = REPO_ROOT / ref["model_dir"]
    if not inv_dir.is_dir():
        pytest.skip(f"Nov 20 reference inversion dir not present: {inv_dir}")

    inv_id = ref["inversion_id"]
    for sampler in ("tfp", "numpy"):
        out_root = _run_short_fine_config(
            tmp_path=tmp_path,
            sampler=sampler,
            seed_start=11,
            n_runs=1,
            inv_dir=inv_dir,
            model_dir=model_dir,
            use_gpu=bool(ref["use_gpu"]),
        )
        run_dir = out_root / "FINE" / f"inv_{inv_id}" / "seed_11"
        assert (run_dir / "forecast_catalog.csv").is_file()
        meta = json.loads((run_dir / "realization_meta.json").read_text(encoding="utf-8"))
        assert meta["magnitude_sampler"] == sampler


# ---------------------------------------------------------------------------
# Part 2: Benchmarks (9–11)
# ---------------------------------------------------------------------------


def _write_bench_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


@pytest.mark.benchmark
def test_benchmark_sampler_speedup() -> None:
    """Test 9: single-draw median speedup NumPy vs TFP (>=1000 calls, 1 thread) >= 100x."""
    _require_eq_mag_prediction_and_model()

    # Run in a clean subprocess so TF & BLAS thread counts are pinned strictly to 1
    # regardless of prior tests in this pytest session.
    script = """
import json, time
import pyproj  # noqa: F401 - load conda libstdc++ before TensorFlow
import numpy as np
import tensorflow as tf
tf.config.threading.set_intra_op_parallelism_threads(1)
tf.config.threading.set_inter_op_parallelism_threads(1)
from eq_mag_prediction.forecasting import metrics
import etas.kumaraswamy_sampling as ks

params = np.load(%r)
n_warmup = 50
n_calls = 1200
rng = np.random.default_rng(20261126)

for i in range(n_warmup):
    p = params[i %% len(params) : i %% len(params) + 1]
    _ = ks.sample_kumaraswamy_mixture(p, rng)
    _ = metrics.kumaraswamy_mixture_instance(p).sample().numpy()

np_times = np.empty(n_calls, dtype=np.float64)
tfp_times = np.empty(n_calls, dtype=np.float64)
for i in range(n_calls):
    p = params[i %% len(params) : i %% len(params) + 1]
    t0 = time.perf_counter()
    _ = ks.sample_kumaraswamy_mixture(p, rng)
    np_times[i] = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    _ = metrics.kumaraswamy_mixture_instance(p).sample().numpy()
    tfp_times[i] = (time.perf_counter() - t0) * 1e3

print(json.dumps({
    "n_calls": n_calls,
    "numpy_median_ms": float(np.median(np_times)),
    "numpy_p95_ms": float(np.percentile(np_times, 95)),
    "tfp_median_ms": float(np.median(tfp_times)),
    "tfp_p95_ms": float(np.percentile(tfp_times, 95)),
}))
""" % (str(SIDECAR_PARAMS_PATH),)

    env = dict(os.environ)
    env.update(
        {
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "NUMEXPR_NUM_THREADS": "1",
            "TF_NUM_INTRAOP_THREADS": "1",
            "TF_NUM_INTEROP_THREADS": "1",
            "PYTHONUTF8": "1",
        }
    )
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=True,
    )
    last_line = [ln for ln in proc.stdout.splitlines() if ln.strip()][-1]
    res = json.loads(last_line)
    speedup = res["tfp_median_ms"] / res["numpy_median_ms"]
    _write_bench_csv(
        BENCH_RESULTS_DIR / "fine_sampler_speedup.csv",
        [
            "benchmark",
            "n_calls",
            "old_median_ms",
            "old_p95_ms",
            "new_median_ms",
            "new_p95_ms",
            "speedup_median",
        ],
        [
            {
                "benchmark": "single_draw_kumaraswamy_n2_threads1",
                "n_calls": res["n_calls"],
                "old_median_ms": f"{res['tfp_median_ms']:.6f}",
                "old_p95_ms": f"{res['tfp_p95_ms']:.6f}",
                "new_median_ms": f"{res['numpy_median_ms']:.6f}",
                "new_p95_ms": f"{res['numpy_p95_ms']:.6f}",
                "speedup_median": f"{speedup:.2f}",
            }
        ],
    )
    assert speedup >= 100.0, (
        f"Expected >=100x sampler speedup; got {speedup:.1f}x "
        f"(tfp={res['tfp_median_ms']:.4f} ms, numpy={res['numpy_median_ms']:.5f} ms)"
    )


@pytest.mark.benchmark
def test_benchmark_ingest_speedup() -> None:
    """Test 10: int vs Timestamp append_row median over >=1000 calls >= 1.5x faster."""
    model_dir = _require_eq_mag_prediction_and_model()
    import etas.magnet_encoder_incremental as mei
    import etas.magnet_inference as magnet_inference

    gen = magnet_inference.warm_magnet_session(model_dir)
    session = gen.session
    n_warmup = 50
    n_timed = 1000
    hist, replay = _ridgecrest_history_and_replay(session, n_replay=n_warmup + n_timed)

    rows = [
        (int(r.time), float(r.longitude), float(r.latitude), float(r.magnitude), float(getattr(r, "depth", 0.0)))
        for r in replay.itertuples(index=False)
    ]

    state_ts = mei.IncrementalEncoderState(session.all_encoders)
    state_ts.reset(hist)
    state_int = state_ts.copy()

    for t_int, lng, lat, mag, depth in rows[:n_warmup]:
        state_ts.append_row(
            {"time": pd.to_datetime(t_int, unit="s"), "longitude": lng, "latitude": lat, "magnitude": mag, "depth": depth}
        )
        state_int.append_row(
            {"time": t_int, "longitude": lng, "latitude": lat, "magnitude": mag, "depth": depth}
        )

    ts_times = np.empty(n_timed, dtype=np.float64)
    int_times = np.empty(n_timed, dtype=np.float64)
    for i, (t_int, lng, lat, mag, depth) in enumerate(rows[n_warmup:]):
        t0 = time.perf_counter()
        state_ts.append_row(
            {"time": pd.to_datetime(t_int, unit="s"), "longitude": lng, "latitude": lat, "magnitude": mag, "depth": depth}
        )
        ts_times[i] = (time.perf_counter() - t0) * 1e3

        t0 = time.perf_counter()
        state_int.append_row(
            {"time": t_int, "longitude": lng, "latitude": lat, "magnitude": mag, "depth": depth}
        )
        int_times[i] = (time.perf_counter() - t0) * 1e3

    ts_med = float(np.median(ts_times))
    int_med = float(np.median(int_times))
    speedup = ts_med / int_med
    _write_bench_csv(
        BENCH_RESULTS_DIR / "fine_ingest_speedup.csv",
        [
            "benchmark",
            "n_calls",
            "old_median_ms",
            "old_p95_ms",
            "new_median_ms",
            "new_p95_ms",
            "speedup_median",
        ],
        [
            {
                "benchmark": "append_row_int_vs_timestamp",
                "n_calls": n_timed,
                "old_median_ms": f"{ts_med:.6f}",
                "old_p95_ms": f"{float(np.percentile(ts_times, 95)):.6f}",
                "new_median_ms": f"{int_med:.6f}",
                "new_p95_ms": f"{float(np.percentile(int_times, 95)):.6f}",
                "speedup_median": f"{speedup:.2f}",
            }
        ],
    )
    assert speedup >= 1.5, (
        f"Expected >=1.5x ingest speedup; got {speedup:.2f}x "
        f"(timestamp={ts_med:.4f} ms, int={int_med:.4f} ms)"
    )


@pytest.mark.benchmark
def test_benchmark_per_event_magnet_path_speedup() -> None:
    """Test 11: 500-event replay (query->predict->sample->ingest) old vs new >= 3x faster."""
    model_dir = _require_eq_mag_prediction_and_model()
    from eq_mag_prediction.utilities import geometry
    import etas.magnet_encoder_incremental as mei
    import etas.magnet_inference as magnet_inference

    gen = magnet_inference.warm_magnet_session(model_dir)
    session = gen.session
    n_warmup = 20
    n_events = 500
    hist, replay = _ridgecrest_history_and_replay(session, n_replay=n_warmup + n_events)

    rows = [
        (int(r.time), float(r.longitude), float(r.latitude), float(r.magnitude), float(getattr(r, "depth", 0.0)))
        for r in replay.itertuples(index=False)
    ]

    base_state = mei.IncrementalEncoderState(session.all_encoders)
    base_state.reset(hist)

    def _run_arm(sampler: str, use_int_time: bool) -> dict[str, np.ndarray]:
        state = base_state.copy()
        rng = utility_functions.derive_magnitude_rng(20261126)
        q_ms = np.empty(n_events, dtype=np.float64)
        p_ms = np.empty(n_events, dtype=np.float64)
        s_ms = np.empty(n_events, dtype=np.float64)
        i_ms = np.empty(n_events, dtype=np.float64)
        tot_ms = np.empty(n_events, dtype=np.float64)

        for idx, (t_int, lng, lat, mag, depth) in enumerate(rows):
            loc = geometry.Point(lng=lng, lat=lat)
            altered = {t_int: [[loc]]}

            t_all0 = time.perf_counter()
            t0 = t_all0
            raw_features = state.features_for_example_incremental(t_int, loc)
            model_inputs = mei.flatten_and_scale_altered_features(
                raw_features,
                session.all_encoders,
                session.scalers,
                session.location_scalers,
                altered,
            )
            t1 = time.perf_counter()

            model_prediction = session._model_forward(model_inputs)
            t2 = time.perf_counter()

            sampled_mag = magnet_inference._sample_from_model_prediction(
                model_prediction,
                shift=session.magnitude_shift,
                stretch=session.pdf_support_stretch,
                statistic="sample",
                sampler=sampler,
                rng=rng,
            )
            t3 = time.perf_counter()

            # Replay identical historical magnitudes into FeatureState so both arms
            # process the exact same sequence of 500 events.
            _ = sampled_mag
            time_payload = t_int if use_int_time else pd.to_datetime(t_int, unit="s")
            state.append_row(
                {
                    "time": time_payload,
                    "longitude": lng,
                    "latitude": lat,
                    "magnitude": mag,
                    "depth": depth,
                }
            )
            t4 = time.perf_counter()

            if idx >= n_warmup:
                j = idx - n_warmup
                q_ms[j] = (t1 - t0) * 1e3
                p_ms[j] = (t2 - t1) * 1e3
                s_ms[j] = (t3 - t2) * 1e3
                i_ms[j] = (t4 - t3) * 1e3
                tot_ms[j] = (t4 - t_all0) * 1e3

        return {
            "query": q_ms,
            "predict": p_ms,
            "sample": s_ms,
            "ingest": i_ms,
            "total": tot_ms,
        }

    old = _run_arm(sampler="tfp", use_int_time=False)
    new = _run_arm(sampler="numpy", use_int_time=True)

    csv_rows = []
    for comp in ("query", "predict", "sample", "ingest", "total"):
        old_med = float(np.median(old[comp]))
        old_p95 = float(np.percentile(old[comp], 95))
        new_med = float(np.median(new[comp]))
        new_p95 = float(np.percentile(new[comp], 95))
        csv_rows.append(
            {
                "component": comp,
                "n_events": n_events,
                "old_median_ms": f"{old_med:.6f}",
                "old_p95_ms": f"{old_p95:.6f}",
                "new_median_ms": f"{new_med:.6f}",
                "new_p95_ms": f"{new_p95:.6f}",
                "speedup_median": f"{(old_med / new_med):.2f}",
                "speedup_p95": f"{(old_p95 / new_p95):.2f}",
            }
        )

    _write_bench_csv(
        BENCH_RESULTS_DIR / "fine_per_event_speedup.csv",
        [
            "component",
            "n_events",
            "old_median_ms",
            "old_p95_ms",
            "new_median_ms",
            "new_p95_ms",
            "speedup_median",
            "speedup_p95",
        ],
        csv_rows,
    )

    total_speedup = float(np.median(old["total"]) / np.median(new["total"]))
    assert total_speedup >= 3.0, (
        f"Expected >=3x per-event speedup; got {total_speedup:.2f}x "
        f"(old={np.median(old['total']):.3f} ms, new={np.median(new['total']):.3f} ms)"
    )
