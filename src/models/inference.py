"""Model loading, checkpoint drop-in handling, and side-by-side inference runner."""

from dataclasses import dataclass, field
import hashlib
from pathlib import Path
import time
from typing import Dict, List, Optional, Tuple
import warnings

import numpy as np

from src.audio.preprocessing import AudioWindow, PreprocessedAudio
from src.config import CLASS_NAMES, MODEL_SPECS, ModelSpec
from src.models.architectures import TORCH_AVAILABLE, build_model, count_parameters

if TORCH_AVAILABLE:
    import torch
    import torch.nn.functional as F


# Reference parameter counts for the default architectures (used only for display in skeleton mode
# when PyTorch is installed or omitted if unavailable).
@dataclass
class LoadedModelHandle:
    """Represents either a real trained PyTorch model or an explicit skeleton placeholder."""

    spec: ModelSpec
    is_loaded: bool
    is_skeleton: bool
    status_message: str
    backend_type: str  # "torchscript", "state_dict", or "skeleton"
    num_parameters: Optional[int]
    model_size_mb: Optional[float]
    checkpoint_path: Optional[Path]
    feature_stats: Optional[Dict[str, float]]
    model_obj: Optional[object] = None


@dataclass
class WindowPrediction:
    """Single 5-second window prediction for a model."""

    window_index: int
    interval_label: str
    predicted_label: int
    predicted_class: str
    prob_real: float
    prob_fake: float
    confidence: float
    inference_time_ms: float


@dataclass
class PredictionResult:
    """Single-model inference output (aggregated across 5s windows) for comparison."""

    model_key: str
    display_name: str
    role: str
    predicted_label: int
    predicted_class: str
    prob_real: float
    prob_fake: float
    confidence: float
    inference_time_ms: float
    num_parameters: Optional[int]
    model_size_mb: Optional[float]
    is_skeleton: bool
    status_message: str
    window_results: List[WindowPrediction] = field(default_factory=list)


@dataclass
class ComparisonSummary:
    """Aggregated side-by-side comparison across all three architectures."""

    results: List[PredictionResult]
    consensus_class: str
    agreement_count: int
    total_models: int
    mean_prob_fake: float
    mean_prob_real: float
    majority_mean_prob: float
    fastest_model_name: str
    any_skeleton: bool


def _extract_state_dict_and_stats(
    checkpoint_obj: object,
) -> Tuple[Optional[dict], Optional[Dict[str, float]]]:
    """Handle common PyTorch checkpoint dictionary formats from Kaggle notebooks."""
    if isinstance(checkpoint_obj, dict):
        stats = None
        if "feature_stats" in checkpoint_obj and isinstance(checkpoint_obj["feature_stats"], dict):
            raw_stats = checkpoint_obj["feature_stats"]
            if "mean" in raw_stats and "std" in raw_stats:
                stats = {"mean": float(raw_stats["mean"]), "std": float(raw_stats["std"])}

        for key in ("model_state_dict", "state_dict", "weights"):
            if key in checkpoint_obj and isinstance(checkpoint_obj[key], dict):
                return checkpoint_obj[key], stats

        # Raw state_dict directly saved via torch.save(model.state_dict(), path)
        if all(isinstance(k, str) for k in checkpoint_obj.keys()):
            return checkpoint_obj, stats
    return None, None


def _torch_load_checkpoint(ckpt_path: Path) -> object:
    """Prefer safe weights_only=True loading before falling back for full pickled modules."""
    try:
        return torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    except TypeError:
        # Older PyTorch versions without weights_only kwarg
        return torch.load(str(ckpt_path), map_location="cpu")
    except Exception:
        # Needed only if a trusted checkpoint saved a full nn.Module via torch.save(model, path)
        return torch.load(str(ckpt_path), map_location="cpu", weights_only=False)


def _build_state_dict_handle(
    spec: ModelSpec,
    ckpt_path: Path,
    file_size_mb: float,
    state_dict: dict,
    feature_stats: Optional[Dict[str, float]],
) -> LoadedModelHandle:
    """Instantiate model architecture and load cleaned state_dict strictly."""
    cleaned_sd = {
        (k[7:] if k.startswith("module.") else k): v for k, v in state_dict.items()
    }
    model = build_model(spec.key)
    model.load_state_dict(cleaned_sd, strict=True)
    model.eval()
    return LoadedModelHandle(
        spec=spec,
        is_loaded=True,
        is_skeleton=False,
        status_message=f"Loaded state_dict checkpoint ({ckpt_path.name})",
        backend_type="state_dict",
        num_parameters=count_parameters(model),
        model_size_mb=file_size_mb,
        checkpoint_path=ckpt_path,
        feature_stats=feature_stats,
        model_obj=model,
    )


def load_model_handle(
    spec: ModelSpec,
    custom_checkpoint_path: Optional[Path] = None,
) -> LoadedModelHandle:
    """Attempt to load a trained checkpoint; fall back cleanly to Skeleton Mode if absent."""
    ckpt_path = custom_checkpoint_path or spec.checkpoint_path

    if not TORCH_AVAILABLE:
        return LoadedModelHandle(
            spec=spec,
            is_loaded=False,
            is_skeleton=True,
            status_message="Skeleton mode (PyTorch not installed in current environment)",
            backend_type="skeleton",
            num_parameters=None,
            model_size_mb=None,
            checkpoint_path=ckpt_path if ckpt_path.exists() else None,
            feature_stats=None,
            model_obj=None,
        )

    if not ckpt_path.exists():
        # Instantiate stub just to inspect parameter count of the planned architecture
        stub = build_model(spec.key)
        params = count_parameters(stub)
        return LoadedModelHandle(
            spec=spec,
            is_loaded=False,
            is_skeleton=True,
            status_message=f"Skeleton mode (place trained weights at checkpoints/{spec.checkpoint_filename})",
            backend_type="skeleton",
            num_parameters=params,
            model_size_mb=None,
            checkpoint_path=None,
            feature_stats=None,
            model_obj=None,
        )

    file_size_mb = ckpt_path.stat().st_size / (1024.0 * 1024.0)

    # 1. Try safe state_dict / checkpoint dict first (avoids deprecated torch.jit.load warning)
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message=".*looks like a TorchScript archive.*", category=UserWarning)
            try:
                ckpt_obj = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
            except TypeError:
                ckpt_obj = torch.load(str(ckpt_path), map_location="cpu")

        state_dict, feature_stats = _extract_state_dict_and_stats(ckpt_obj)
        if state_dict is not None:
            return _build_state_dict_handle(
                spec, ckpt_path, file_size_mb, state_dict, feature_stats
            )
    except Exception:
        pass

    # 2. Try torch.export (.pt2) if available
    if ckpt_path.suffix.lower() == ".pt2" and hasattr(torch, "export") and hasattr(torch.export, "load"):
        try:
            exported = torch.export.load(str(ckpt_path))
            exported_mod = exported.module()
            exported_mod.eval()
            params = sum(p.numel() for p in exported_mod.parameters())
            return LoadedModelHandle(
                spec=spec,
                is_loaded=True,
                is_skeleton=False,
                status_message=f"Loaded torch.export model ({ckpt_path.name})",
                backend_type="torch_export",
                num_parameters=params,
                model_size_mb=file_size_mb,
                checkpoint_path=ckpt_path,
                feature_stats=None,
                model_obj=exported_mod,
            )
        except Exception:
            pass

    # 3. Try legacy TorchScript if needed
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)
            scripted = torch.jit.load(str(ckpt_path), map_location="cpu")
        scripted.eval()
        params = sum(p.numel() for p in scripted.parameters())
        return LoadedModelHandle(
            spec=spec,
            is_loaded=True,
            is_skeleton=False,
            status_message=f"Loaded TorchScript model ({ckpt_path.name})",
            backend_type="torchscript",
            num_parameters=params,
            model_size_mb=file_size_mb,
            checkpoint_path=ckpt_path,
            feature_stats=None,
            model_obj=scripted,
        )
    except Exception:
        pass

    # 4. Fallback for full pickled nn.Module or custom checkpoint dicts
    try:
        ckpt_obj = _torch_load_checkpoint(ckpt_path)
        if hasattr(ckpt_obj, "eval") and callable(ckpt_obj.eval):
            ckpt_obj.eval()
            params = sum(p.numel() for p in ckpt_obj.parameters())
            return LoadedModelHandle(
                spec=spec,
                is_loaded=True,
                is_skeleton=False,
                status_message=f"Loaded pickled PyTorch model ({ckpt_path.name})",
                backend_type="pickled_module",
                num_parameters=params,
                model_size_mb=file_size_mb,
                checkpoint_path=ckpt_path,
                feature_stats=None,
                model_obj=ckpt_obj,
            )

        state_dict, feature_stats = _extract_state_dict_and_stats(ckpt_obj)
        if state_dict is None:
            raise ValueError("Unrecognized checkpoint dictionary format.")

        return _build_state_dict_handle(
            spec, ckpt_path, file_size_mb, state_dict, feature_stats
        )
    except Exception as exc:
        return LoadedModelHandle(
            spec=spec,
            is_loaded=False,
            is_skeleton=True,
            status_message=f"Checkpoint load error ({ckpt_path.name}): {exc} — running skeleton mode",
            backend_type="skeleton",
            num_parameters=None,
            model_size_mb=file_size_mb,
            checkpoint_path=ckpt_path,
            feature_stats=None,
            model_obj=None,
        )


def _skeleton_predict(
    handle: LoadedModelHandle,
    preprocessed: PreprocessedAudio,
    simulate_disagreement: bool = False,
) -> PredictionResult:
    """Generate deterministic placeholder predictions for UI testing before weights arrive.

    NEVER represented as real model accuracy; always flagged with is_skeleton=True.
    """
    t0 = time.perf_counter()

    # Deterministic seed derived from audio content + model key so repeated runs on the
    # same audio clip are reproducible.
    digest = hashlib.sha256(
        preprocessed.log_mel_raw_db[:16, :16].tobytes() + handle.spec.key.encode("utf-8")
    ).digest()
    unit_val = int.from_bytes(digest[:4], "big") / float(2 ** 32 - 1)

    if simulate_disagreement:
        offsets = {"simple_cnn": 0.38, "resnet18": 0.67, "cnn_bigru": 0.79}
        prob_fake = float(np.clip(offsets.get(handle.spec.key, 0.5) + (unit_val - 0.5) * 0.14, 0.05, 0.95))
    else:
        # Base score shifted slightly per architecture to show realistic side-by-side variation
        arch_bias = {"simple_cnn": -0.06, "resnet18": 0.03, "cnn_bigru": 0.08}.get(
            handle.spec.key, 0.0
        )
        base_digest = hashlib.sha256(preprocessed.log_mel_raw_db[:16, :16].tobytes()).digest()
        base_val = int.from_bytes(base_digest[:4], "big") / float(2 ** 32 - 1)
        prob_fake = float(np.clip(0.2 + 0.65 * base_val + arch_bias, 0.05, 0.95))

    prob_real = 1.0 - prob_fake
    pred_label = 1 if prob_fake >= 0.5 else 0
    pred_class = CLASS_NAMES[pred_label]
    confidence = max(prob_real, prob_fake)

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return PredictionResult(
        model_key=handle.spec.key,
        display_name=handle.spec.display_name,
        role=handle.spec.role,
        predicted_label=pred_label,
        predicted_class=pred_class,
        prob_real=prob_real,
        prob_fake=prob_fake,
        confidence=confidence,
        inference_time_ms=elapsed_ms,
        num_parameters=handle.num_parameters,
        model_size_mb=handle.model_size_mb,
        is_skeleton=True,
        status_message=handle.status_message,
    )


def _predict_single_tensor(
    handle: LoadedModelHandle,
    tensor_np: np.ndarray,
) -> Tuple[float, float, float]:
    """Run forward pass on one (1, 1, n_mels, time_frames) tensor -> (prob_real, prob_fake, ms)."""
    t0 = time.perf_counter()
    with torch.no_grad():
        tensor_in = torch.from_numpy(tensor_np)
        logits = handle.model_obj(tensor_in)  # type: ignore[misc]
        if logits.ndim == 1:
            logits = logits.unsqueeze(0)
        if logits.shape[-1] == 1:
            prob_fake = float(torch.sigmoid(logits[0, 0]).item())
            prob_real = 1.0 - prob_fake
        else:
            probs = F.softmax(logits, dim=-1)[0]
            prob_real = float(probs[0].item())
            prob_fake = float(probs[1].item())
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return prob_real, prob_fake, elapsed_ms


def run_single_model_inference(
    handle: LoadedModelHandle,
    preprocessed: PreprocessedAudio,
    simulate_disagreement: bool = False,
) -> PredictionResult:
    """Run inference across all 5-second windows of preprocessed audio and average probabilities."""
    if handle.is_skeleton or handle.model_obj is None or not TORCH_AVAILABLE:
        return _skeleton_predict(
            handle, preprocessed, simulate_disagreement=simulate_disagreement
        )

    windows: List[AudioWindow] = preprocessed.windows or [
        AudioWindow(
            index=0,
            start_sec=0.0,
            end_sec=preprocessed.metadata.target_duration_sec,
            label=f"0.0s - {preprocessed.metadata.target_duration_sec:.1f}s",
            model_input_tensor=preprocessed.model_input_tensor[:1],
        )
    ]

    window_results: List[WindowPrediction] = []
    for w in windows:
        prob_real, prob_fake, elapsed_ms = _predict_single_tensor(handle, w.model_input_tensor)
        w_label = 1 if prob_fake >= prob_real else 0
        window_results.append(
            WindowPrediction(
                window_index=w.index,
                interval_label=w.label,
                predicted_label=w_label,
                predicted_class=CLASS_NAMES[w_label],
                prob_real=prob_real,
                prob_fake=prob_fake,
                confidence=max(prob_real, prob_fake),
                inference_time_ms=elapsed_ms,
            )
        )

    mean_prob_fake = float(np.mean([wr.prob_fake for wr in window_results]))
    mean_prob_real = 1.0 - mean_prob_fake
    pred_label = 1 if mean_prob_fake >= mean_prob_real else 0
    total_ms = float(sum(wr.inference_time_ms for wr in window_results))

    return PredictionResult(
        model_key=handle.spec.key,
        display_name=handle.spec.display_name,
        role=handle.spec.role,
        predicted_label=pred_label,
        predicted_class=CLASS_NAMES[pred_label],
        prob_real=mean_prob_real,
        prob_fake=mean_prob_fake,
        confidence=max(mean_prob_real, mean_prob_fake),
        inference_time_ms=total_ms,
        num_parameters=handle.num_parameters,
        model_size_mb=handle.model_size_mb,
        is_skeleton=False,
        status_message=handle.status_message,
        window_results=window_results,
    )


def load_all_models(
    custom_paths: Optional[Dict[str, Path]] = None,
) -> Dict[str, LoadedModelHandle]:
    """Load all three configured models."""
    handles: Dict[str, LoadedModelHandle] = {}
    for spec in MODEL_SPECS:
        override = custom_paths.get(spec.key) if custom_paths else None
        handles[spec.key] = load_model_handle(spec, custom_checkpoint_path=override)
    return handles


def run_all_models_inference(
    handles: Dict[str, LoadedModelHandle],
    preprocessed: PreprocessedAudio,
    simulate_disagreement: bool = False,
) -> ComparisonSummary:
    """Run all three models on the same preprocessed audio and summarize side-by-side."""
    results: List[PredictionResult] = []
    for spec in MODEL_SPECS:
        handle = handles[spec.key]
        results.append(
            run_single_model_inference(
                handle, preprocessed, simulate_disagreement=simulate_disagreement
            )
        )

    fake_votes = sum(1 for r in results if r.predicted_class == "FAKE")
    real_votes = len(results) - fake_votes
    consensus_class = "FAKE" if fake_votes >= real_votes else "REAL"
    agreement_count = max(fake_votes, real_votes)
    mean_prob_fake = float(np.mean([r.prob_fake for r in results]))
    mean_prob_real = float(np.mean([r.prob_real for r in results]))
    consensus_probs = [
        (r.prob_fake if consensus_class == "FAKE" else r.prob_real)
        for r in results
        if r.predicted_class == consensus_class
    ]
    majority_mean_prob = float(np.mean(consensus_probs)) if consensus_probs else 0.0
    fastest = min(results, key=lambda r: r.inference_time_ms)

    return ComparisonSummary(
        results=results,
        consensus_class=consensus_class,
        agreement_count=agreement_count,
        total_models=len(results),
        mean_prob_fake=mean_prob_fake,
        mean_prob_real=mean_prob_real,
        majority_mean_prob=majority_mean_prob,
        fastest_model_name=fastest.display_name,
        any_skeleton=any(r.is_skeleton for r in results),
    )
