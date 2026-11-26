"""MAGNET magnitude inference with scaler cache warm-up and per-process session reuse."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

os.environ.pop("TF_USE_LEGACY_KERAS", None)

import gin
import numpy as np
import pandas as pd
import tensorflow as tf
from eq_mag_prediction.forecasting import encoders
from eq_mag_prediction.forecasting import forecasts
from eq_mag_prediction.forecasting import metrics
from eq_mag_prediction.forecasting import one_region_model
from eq_mag_prediction.utilities import geometry
from tqdm import tqdm

import etas.kumaraswamy_sampling as kumaraswamy_sampling
import etas.magnet_encoder_incremental as magnet_encoder_incremental
import etas.magnet_inference_cache as magnet_inference_cache
import etas.utility_functions as utility_functions

logger = logging.getLogger(__name__)

_SESSIONS: dict[str, MagnetInferenceSession] = {}
# Opt-in sidecar for mixture params (config magnet.save_predictions / MAGNET_PREDICTIONS_PATH).
_RECORD_PREDICTIONS = False

feature_cache_dir = magnet_inference_cache.feature_cache_dir
load_original_domain = magnet_inference_cache.load_original_domain
magnitude_from_normalized = magnet_inference_cache.magnitude_from_normalized
pdf_support_stretch_from_gin = magnet_inference_cache.pdf_support_stretch_from_gin
prediction_recording_enabled = magnet_inference_cache.prediction_recording_enabled
prediction_sidecar_path = magnet_inference_cache.prediction_sidecar_path


def configure_prediction_recording(*, enabled: bool) -> None:
    """Enable/disable per-event ``model_prediction`` buffering on all sessions."""
    global _RECORD_PREDICTIONS
    _RECORD_PREDICTIONS = bool(enabled)
    if not _RECORD_PREDICTIONS:
        for session in _SESSIONS.values():
            session.clear_prediction_buffer()


def _prepare_earthquakes_catalog(history: pd.DataFrame) -> pd.DataFrame:
    earthquakes_catalog = history.copy()
    earthquakes_catalog["time"] = magnet_inference_cache.catalog_times_to_unix_seconds(
        earthquakes_catalog["time"]
    )
    for column, default in (
        ("depth", 0),
        ("strike", 0),
        ("rake", 0),
        ("dip", 0),
    ):
        if column not in earthquakes_catalog.columns:
            earthquakes_catalog[column] = default
    return earthquakes_catalog


def _sample_from_model_prediction(
    model_prediction: np.ndarray,
    *,
    shift: float,
    stretch: float,
    statistic: str = "sample",
    sampler: str = kumaraswamy_sampling.DEFAULT_MAGNITUDE_SAMPLER,
    rng: np.random.Generator | None = None,
) -> float:
    resolved_sampler = kumaraswamy_sampling.normalize_magnitude_sampler(sampler)
    if statistic == "sample" and resolved_sampler == "numpy":
        raw_pred = (
            model_prediction.numpy()
            if hasattr(model_prediction, "numpy")
            else model_prediction
        )
        pred_arr = np.asarray(raw_pred, dtype=np.float64)
        if pred_arr.ndim == 1:
            pred_arr = pred_arr.reshape(1, -1)
        mag_rng = rng if rng is not None else utility_functions.get_magnitude_rng()
        normalized = float(
            kumaraswamy_sampling.sample_kumaraswamy_mixture(pred_arr, mag_rng)[0]
        )
        return magnitude_from_normalized(normalized, shift=shift, stretch=stretch)

    pdf_inst = metrics.kumaraswamy_mixture_instance(model_prediction)
    if statistic == "sample":
        result = pdf_inst.sample()
    elif statistic == "mean":
        result = pdf_inst.mean()
    elif statistic == "mode":
        result = pdf_inst.mode()
    elif statistic == "median":
        result = pdf_inst.median()
    else:
        raise ValueError(f"Invalid statistic: {statistic}")
    normalized = float(result.numpy()[0].item())
    return magnitude_from_normalized(normalized, shift=shift, stretch=stretch)


class MagnetInferenceSession:
    """One warmed MAGNET checkpoint (model + scalers) per ``model_dir``."""

    magnitude_sampler: str = kumaraswamy_sampling.DEFAULT_MAGNITUDE_SAMPLER
    _magnitude_rng: np.random.Generator | None = None
    _magnitude_rng_epoch: int = -1

    def __init__(
        self,
        model_dir: str | Path,
        *,
        cache_dir_override: str | Path | None = None,
        magnitude_sampler: str = kumaraswamy_sampling.DEFAULT_MAGNITUDE_SAMPLER,
    ):
        self.model_dir = Path(model_dir).expanduser().resolve()
        self.cache_dir = feature_cache_dir(self.model_dir, cache_dir_override)
        self._warmed = False
        self.loaded_model = None
        self.original_domain = None
        self.scalers = None
        self.location_scalers = None
        self.magnitude_shift: float | None = None
        self.pdf_support_stretch: float | None = None
        self._prediction_buffer: list[dict] = []
        self.all_encoders = None
        self._incremental_state: magnet_encoder_incremental.IncrementalEncoderState | None = (
            None
        )
        self._thinning_features_warm = False
        self._thinning_snapshot: magnet_encoder_incremental.IncrementalEncoderState | None = (
            None
        )
        self._tf_predict = None
        self.magnitude_sampler = kumaraswamy_sampling.normalize_magnitude_sampler(
            magnitude_sampler
        )
        self._magnitude_rng = None
        self._magnitude_rng_epoch = -1

    def set_magnitude_sampler(self, sampler: str) -> None:
        self.magnitude_sampler = kumaraswamy_sampling.normalize_magnitude_sampler(
            sampler
        )

    def set_magnitude_rng(self, rng: np.random.Generator | None) -> None:
        self._magnitude_rng = rng
        self._magnitude_rng_epoch = utility_functions.magnitude_rng_epoch()

    def _resolve_magnitude_rng(self) -> np.random.Generator:
        if (
            self._magnitude_rng is not None
            and self._magnitude_rng_epoch == utility_functions.magnitude_rng_epoch()
        ):
            return self._magnitude_rng
        return utility_functions.get_magnitude_rng()

    def clear_prediction_buffer(self) -> None:
        self._prediction_buffer.clear()

    def clear_thinning_snapshot(self) -> None:
        """Drop the truth-tip FeatureState snapshot (full re-warm next time)."""
        self._thinning_snapshot = None
        self._incremental_state = None
        self._thinning_features_warm = False

    def capture_thinning_snapshot(self) -> None:
        """Store a copy of the current FeatureState as the per-seed restore point."""
        if self._incremental_state is None:
            return
        self._thinning_snapshot = self._incremental_state.copy()
        self._thinning_features_warm = True

    def reset_thinning_session(self) -> None:
        """Restore FeatureState from the truth-tip snapshot, or clear if none.

        Call at the start of each thinning simulation / rolling step so simulated
        history from the previous seed/window does not leak.

        After restore, ``_thinning_features_warm`` is left false so the next
        one-event predict must sync the current observed catalog (through this
        window's ``t0``) before ``skip_sync`` is allowed. Otherwise a process that
        walks many rolling windows would keep the first window's tip forever.
        Within a window, the first sync sets the flag again and later draws stay
        on the fast path.
        """
        if self._thinning_snapshot is not None:
            self._incremental_state = self._thinning_snapshot.copy()
            self._thinning_features_warm = False
        else:
            self._incremental_state = None
            self._thinning_features_warm = False

    def _model_forward(self, model_inputs):
        """Keras call (tf.function) instead of ``model.predict`` for batch-1."""
        if self._tf_predict is None:
            model = self.loaded_model

            @tf.function(reduce_retracing=True)
            def _call(inputs):
                return model(inputs, training=False)

            self._tf_predict = _call
        return self._tf_predict(model_inputs)

    def flush_prediction_buffer(self, dest: str | Path) -> Path | None:
        """Write buffered predictions to ``dest`` (``.npz``) and clear the buffer."""
        path = magnet_inference_cache.write_prediction_sidecar(
            dest, self._prediction_buffer
        )
        self.clear_prediction_buffer()
        return path

    def warm(self, *, force_recalculate: bool = False) -> None:
        if self._warmed and not force_recalculate:
            print(f"MAGNET session already warm for {self.model_dir}", flush=True)
            return

        experiment_dir = self.model_dir
        domain_path = experiment_dir / "domain"
        model_path = experiment_dir / "model"
        if not model_path.is_dir():
            raise FileNotFoundError(f"MAGNET model directory not found: {model_path}")

        print(f"Starting MAGNET warm-up for {experiment_dir}", flush=True)
        logger.info("Warming MAGNET session for %s", experiment_dir)
        print(f"  Loading MAGNET domain from {domain_path}", flush=True)
        self.original_domain = load_original_domain(domain_path)

        gin_config_path = experiment_dir / "config.gin"
        if gin_config_path.is_file():
            print(f"  Loading gin config from {gin_config_path}", flush=True)
            gin.parse_config_file(str(gin_config_path), skip_unknown=True)

        self.magnitude_shift = float(self.original_domain.magnitude_threshold)
        # gin.query_parameter misses this key unless the trainer configurable
        # is imported. Read the saved config.gin text instead.
        _, self.pdf_support_stretch = magnet_inference_cache.parse_magnet_shift_stretch(
            experiment_dir,
            fallback_mc=self.magnitude_shift,
        )
        print(
            "  MAGNET magnitude support: "
            f"shift={self.magnitude_shift}, stretch={self.pdf_support_stretch}",
            flush=True,
        )

        print("  Building MAGNET encoders", flush=True)
        all_encoders = one_region_model.build_encoders(self.original_domain)
        self.all_encoders = all_encoders
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        print(
            f"  Computing MAGNET feature/scaler cache at {self.cache_dir}"
            + (" (force rebuild)" if force_recalculate else "")
            + " — this may take several minutes on first run",
            flush=True,
        )
        logger.info(
            "Ensuring MAGNET feature/scaler cache at %s (force_recalculate=%s)",
            self.cache_dir,
            force_recalculate,
        )
        one_region_model.compute_and_cache_features_scaler_encoder(
            self.original_domain,
            all_encoders,
            cache_dir=str(self.cache_dir),
            force_recalculate=force_recalculate,
        )
        print("  Loading MAGNET scalers from cache", flush=True)
        self.scalers, self.location_scalers = one_region_model.load_scalers_from_directory(
            self.original_domain,
            all_encoders,
            str(self.cache_dir),
        )

        print(f"  Loading MAGNET Keras model from {model_path}", flush=True)
        custom_objects = {"_repeat": encoders._repeat}
        self.loaded_model = tf.keras.models.load_model(
            str(model_path),
            custom_objects=custom_objects,
            compile=False,
        )
        self._warmed = True
        print(f"MAGNET warm-up complete for {experiment_dir}", flush=True)
        logger.info("MAGNET session ready for %s", experiment_dir)

    def predict_magnitudes(
        self,
        *,
        catalog: pd.DataFrame | None,
        aftershock_df: pd.DataFrame,
    ) -> list[float]:
        """Predict magnitudes for ``aftershock_df`` rows using full available history.

        ``catalog`` must contain the training catalog plus every simulated event
        (background and triggered) that occurred before the rows in
        ``aftershock_df``. Each row in ``aftershock_df`` is scored in time order
        and appended to the working history before the next row is processed.
        """
        if not self._warmed:
            self.warm()
        if self.magnitude_shift is None or self.pdf_support_stretch is None:
            raise RuntimeError(
                "MAGNET session missing magnitude shift/stretch; call warm() first"
            )

        available_history = magnet_inference_cache.build_available_history(
            catalog,
            aftershock_df,
        )
        if catalog is not None and len(catalog):
            hist_times = magnet_inference_cache.catalog_times_to_unix_seconds(
                catalog["time"]
            )
            eval_times = magnet_inference_cache.catalog_times_to_unix_seconds(
                aftershock_df["time"]
            )
            if len(eval_times) and int(np.min(eval_times)) < int(np.max(hist_times)):
                raise ValueError(
                    "MAGNET evaluation time precedes latest catalog history event; "
                    "check time units "
                    f"(eval_min={int(np.min(eval_times))}, "
                    f"history_max={int(np.max(hist_times))})"
                )

        times, locations = magnet_inference_cache.aftershock_times_and_locations(
            aftershock_df
        )
        sorted_indices = np.argsort(times)
        sorted_times = times[sorted_indices]
        sorted_locations = locations[sorted_indices]
        sampled_magnitudes: list[float] = [0.0] * len(sorted_indices)
        record = _RECORD_PREDICTIONS
        n_events = len(sorted_indices)
        use_incremental = (
            magnet_encoder_incremental.incremental_encoders_enabled()
            and self.all_encoders is not None
        )

        if use_incremental:
            if self._incremental_state is None:
                self._incremental_state = (
                    magnet_encoder_incremental.IncrementalEncoderState(
                        self.all_encoders
                    )
                )
            base_history = catalog if catalog is not None else pd.DataFrame()
            if magnet_encoder_incremental.incremental_feature_state_enabled():
                catalog_shrank = (
                    self._thinning_features_warm
                    and catalog is not None
                    and self._incremental_state is not None
                    and len(catalog) < len(self._incremental_state.catalog)
                )
                skip_sync = (
                    self._thinning_features_warm
                    and n_events == 1
                    and not catalog_shrank
                )
                if not skip_sync:
                    self._incremental_state.sync_catalog_extension(base_history)
                    # Refresh the truth-tip snapshot after syncing observed
                    # history for this window, before any synthetic append.
                    # Rolling step k+1 then restores this tip and syncs only
                    # the newly observed events rather than a stale step-0 tip.
                    self._thinning_snapshot = self._incremental_state.copy()
                    self._thinning_features_warm = True
                # Opt-in tip table for short-horizon FeatureState debug
                # (MAGNET_DIAG_FEATURE_TIP=1). Used by two-window checks.
                if (
                    os.environ.get("MAGNET_DIAG_FEATURE_TIP", "").strip()
                    in {"1", "true", "yes"}
                    and n_events == 1
                ):
                    tip_catalog = getattr(self._incremental_state, "catalog", None)
                    tip_time = None
                    tip_mag = None
                    if isinstance(tip_catalog, pd.DataFrame) and len(tip_catalog) > 0:
                        tip_row = tip_catalog.iloc[-1]
                        tip_time = tip_row["time"] if "time" in tip_catalog.columns else None
                        tip_mag = (
                            tip_row["magnitude"]
                            if "magnitude" in tip_catalog.columns
                            else None
                        )
                    hist_end = None
                    if (
                        isinstance(catalog, pd.DataFrame)
                        and len(catalog) > 0
                        and "time" in catalog.columns
                    ):
                        hist_end = catalog["time"].max()
                    print(
                        "[MAGNET_DIAG_FEATURE_TIP] "
                        f"skip_sync={skip_sync} "
                        f"tip_time={tip_time} tip_mag={tip_mag} "
                        f"hist_end={hist_end} "
                        f"n_hist={0 if catalog is None else len(catalog)}",
                        file=sys.stderr,
                        flush=True,
                    )
            else:
                self._incremental_state.reset(base_history)
            event_iter = tqdm(
                zip(sorted_indices, sorted_times, sorted_locations),
                total=n_events,
                desc="MAGNET predictions",
                unit="event",
                file=sys.stderr,
                disable=n_events < 2,
            )
            for orig_i, time_value, location in event_iter:
                lng = float(location[0])
                lat = float(location[1])
                loc = geometry.Point(lng=lng, lat=lat)
                examples = {int(time_value): [[loc]]}
                raw_features = self._incremental_state.features_for_example(
                    int(time_value),
                    loc,
                )
                model_inputs = magnet_encoder_incremental.flatten_and_scale_altered_features(
                    raw_features,
                    self.all_encoders,
                    self.scalers,
                    self.location_scalers,
                    examples,
                )
                model_prediction = self._model_forward(model_inputs)
                sampled_magnitude = _sample_from_model_prediction(
                    model_prediction,
                    shift=self.magnitude_shift,
                    stretch=self.pdf_support_stretch,
                    statistic="sample",
                    sampler=self.magnitude_sampler,
                    rng=self._resolve_magnitude_rng(),
                )
                sampled_magnitudes[int(orig_i)] = sampled_magnitude
                if record:
                    pred_arr = np.asarray(model_prediction)
                    if hasattr(pred_arr, "numpy"):
                        pred_arr = pred_arr.numpy()
                    self._prediction_buffer.append(
                        {
                            "event_index": int(orig_i),
                            "time": int(time_value),
                            "longitude": lng,
                            "latitude": lat,
                            "magnitude": float(sampled_magnitude),
                            "model_prediction": np.asarray(
                                pred_arr, dtype=float
                            ).reshape(-1),
                        }
                    )
                self._incremental_state.append_row(
                    {
                        "time": int(time_value),
                        "longitude": lng,
                        "latitude": lat,
                        "magnitude": sampled_magnitude,
                    }
                )
            return sampled_magnitudes

        earthquakes_catalog = _prepare_earthquakes_catalog(available_history)
        orig = self.original_domain
        domain = magnet_inference_cache.catalog_domain_for_inference(
            orig,
            test_times=times,
            test_locations=locations,
            earthquakes_catalog=earthquakes_catalog,
        )
        event_iter = tqdm(
            zip(sorted_indices, sorted_times, sorted_locations),
            total=n_events,
            desc="MAGNET predictions",
            unit="event",
            file=sys.stderr,
            disable=n_events < 2,
        )
        for orig_i, time_value, location in event_iter:
            lng = float(location[0])
            lat = float(location[1])
            model_prediction = forecasts.create_altered_prediction_single_loc(
                evaluation_time=time_value,
                loc=geometry.Point(lng=lng, lat=lat),
                catalog_domain=domain,
                loaded_model=self.loaded_model,
                scalers=self.scalers,
                spatially_dependent_scalers=self.location_scalers,
            )
            sampled_magnitude = _sample_from_model_prediction(
                model_prediction,
                shift=self.magnitude_shift,
                stretch=self.pdf_support_stretch,
                statistic="sample",
                sampler=self.magnitude_sampler,
                rng=self._resolve_magnitude_rng(),
            )
            sampled_magnitudes[int(orig_i)] = sampled_magnitude
            if record:
                pred_arr = np.asarray(model_prediction)
                if hasattr(pred_arr, "numpy"):
                    pred_arr = pred_arr.numpy()
                self._prediction_buffer.append(
                    {
                        "event_index": int(orig_i),
                        "time": int(time_value),
                        "longitude": float(location[0]),
                        "latitude": float(location[1]),
                        "magnitude": float(sampled_magnitude),
                        "model_prediction": np.asarray(pred_arr, dtype=float).reshape(-1),
                    }
                )
            earthquakes_catalog = domain.earthquakes_catalog.copy()
            earthquakes_catalog.loc[
                (earthquakes_catalog["time"] == time_value)
                & (earthquakes_catalog["longitude"] == location[0])
                & (earthquakes_catalog["latitude"] == location[1]),
                "magnitude",
            ] = sampled_magnitude
            domain.earthquakes_catalog = earthquakes_catalog
        return sampled_magnitudes

    def set_likelihood_history(self, catalog: pd.DataFrame) -> None:
        """Set the incremental history used when scoring magnitude likelihoods."""
        if not self._warmed:
            self.warm()
        if self.all_encoders is None:
            raise RuntimeError("MAGNET session has no encoders; call warm() first")
        if not magnet_encoder_incremental.incremental_encoders_enabled():
            raise RuntimeError(
                "Magnitude likelihoods on a forecast catalog need incremental encoders"
            )
        if self._incremental_state is None:
            self._incremental_state = magnet_encoder_incremental.IncrementalEncoderState(
                self.all_encoders
            )
        self._incremental_state.sync_catalog_extension(catalog)
        self._thinning_features_warm = True

    def extend_likelihood_history(self, events: pd.DataFrame) -> None:
        """Append observed events, in time order, to the likelihood history."""
        if self._incremental_state is None:
            raise RuntimeError("Call set_likelihood_history before extending it")
        if len(events) == 0:
            return
        times = magnet_inference_cache.catalog_times_to_unix_seconds(events["time"])
        order = np.argsort(times, kind="mergesort")
        for position in order:
            row = events.iloc[int(position)]
            payload = {
                "time": int(times[int(position)]),
                "longitude": float(row["longitude"]),
                "latitude": float(row["latitude"]),
                "magnitude": float(row["magnitude"]),
            }
            if "depth" in events.columns and pd.notna(row["depth"]):
                payload["depth"] = float(row["depth"])
            self._incremental_state.append_row(payload)

    def mixture_parameters(self, events: pd.DataFrame) -> np.ndarray:
        """Kumaraswamy mixture parameters for each row, in row order.

        The density of those parameters is ``metrics.kumaraswamy_mixture_instance``.
        Rows are evaluated in time order and each magnitude is appended, on a copy
        of the history, before the next row.
        """
        if not self._warmed:
            self.warm()
        if self._incremental_state is None:
            raise RuntimeError("Call set_likelihood_history before scoring magnitudes")
        n_events = len(events)
        if n_events == 0:
            return np.zeros((0, 0), dtype=np.float32)

        saved = self._incremental_state
        self._incremental_state = saved.copy()
        try:
            times, locations = magnet_inference_cache.aftershock_times_and_locations(events)
            magnitudes = np.asarray(events["magnitude"], dtype=float).reshape(-1)
            order = np.argsort(times, kind="mergesort")
            pred_rows: list[np.ndarray] = []
            for position in order:
                time_value = int(times[int(position)])
                lng = float(locations[int(position), 0])
                lat = float(locations[int(position), 1])
                loc = geometry.Point(lng=lng, lat=lat)
                raw_features = self._incremental_state.features_for_example(time_value, loc)
                model_inputs = magnet_encoder_incremental.flatten_and_scale_altered_features(
                    raw_features,
                    self.all_encoders,
                    self.scalers,
                    self.location_scalers,
                    {time_value: [[loc]]},
                )
                model_prediction = self._model_forward(model_inputs)
                pred = np.asarray(
                    model_prediction.numpy()
                    if hasattr(model_prediction, "numpy")
                    else model_prediction,
                    dtype=np.float32,
                ).reshape(1, -1)
                pred_rows.append(pred)
                self._incremental_state.append_row(
                    {
                        "time": int(time_value),
                        "longitude": lng,
                        "latitude": lat,
                        "magnitude": float(magnitudes[int(position)]),
                    }
                )
            predictions = np.concatenate(pred_rows, axis=0)
            ordered = np.empty_like(predictions)
            ordered[order] = predictions
            return ordered
        finally:
            self._incremental_state = saved


class MagnetMagnitudeGenerator:
    """Callable magnitude generator backed by a cached :class:`MagnetInferenceSession`."""

    def __init__(self, session: MagnetInferenceSession):
        self.session = session

    def reset_thinning_session(self) -> None:
        self.session.reset_thinning_session()

    def clear_thinning_snapshot(self) -> None:
        self.session.clear_thinning_snapshot()

    def capture_thinning_snapshot(self) -> None:
        self.session.capture_thinning_snapshot()

    @property
    def thinning_features_warm(self) -> bool:
        """True after FeatureState has been synced at least once this session."""
        return bool(getattr(self.session, "_thinning_features_warm", False))

    @property
    def magnitude_sampler(self) -> str:
        return self.session.magnitude_sampler

    def set_magnitude_sampler(self, sampler: str) -> None:
        self.session.set_magnitude_sampler(sampler)

    def set_magnitude_rng(self, rng: np.random.Generator | None) -> None:
        self.session.set_magnitude_rng(rng)

    def __call__(
        self,
        n: int,
        beta: float,
        mc: float,
        m_max: float | None = None,
        catalog: pd.DataFrame | None = None,
        aftershock_df: pd.DataFrame | None = None,
        model_dir: str | None = None,
    ):
        del beta, mc, m_max, model_dir
        if aftershock_df is None or len(aftershock_df) == 0:
            raise ValueError("MAGNET_magnitude requires aftershock_df with event rows")
        magnitudes = self.session.predict_magnitudes(
            catalog=catalog,
            aftershock_df=aftershock_df,
        )
        if len(magnitudes) != n:
            raise ValueError(
                f"MAGNET_magnitude expected {n} magnitudes, got {len(magnitudes)}"
            )
        return magnitudes


def get_magnet_generator(
    model_dir: str | Path,
    *,
    cache_dir_override: str | Path | None = None,
    magnitude_sampler: str | None = None,
) -> MagnetMagnitudeGenerator:
    """Return a process-cached :class:`MagnetMagnitudeGenerator` for ``model_dir``."""
    key = str(Path(model_dir).expanduser().resolve())
    if key not in _SESSIONS:
        _SESSIONS[key] = MagnetInferenceSession(
            key,
            cache_dir_override=cache_dir_override,
            magnitude_sampler=(
                kumaraswamy_sampling.DEFAULT_MAGNITUDE_SAMPLER
                if magnitude_sampler is None
                else magnitude_sampler
            ),
        )
    elif magnitude_sampler is not None:
        _SESSIONS[key].set_magnitude_sampler(magnitude_sampler)
    return MagnetMagnitudeGenerator(_SESSIONS[key])


def warm_magnet_session(
    model_dir: str | Path,
    *,
    feature_cache_dir: str | Path | None = None,
    force_recalculate: bool = False,
    magnitude_sampler: str | None = None,
) -> MagnetMagnitudeGenerator:
    """Pre-load model and ensure on-disk scaler cache before thinning simulation."""
    print(f"Pre-warming MAGNET session for {model_dir}", flush=True)
    generator = get_magnet_generator(
        model_dir,
        cache_dir_override=feature_cache_dir,
        magnitude_sampler=magnitude_sampler,
    )
    generator.session.warm(force_recalculate=force_recalculate)
    return generator


def clear_magnet_sessions() -> None:
    """Clear in-process session cache (mainly for tests)."""
    _SESSIONS.clear()


def flush_magnet_predictions_for_model(
    model_dir: str | Path | None,
    run_dir: str | Path,
) -> Path | None:
    """Flush the session buffer for ``model_dir`` into the realization sidecar."""
    if not _RECORD_PREDICTIONS or model_dir is None:
        return None
    key = str(Path(model_dir).expanduser().resolve())
    session = _SESSIONS.get(key)
    if session is None:
        return None
    return session.flush_prediction_buffer(prediction_sidecar_path(run_dir))
