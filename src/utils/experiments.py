"""Loader for Kaggle training/evaluation config and metrics JSON exports."""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from src.config import EXPERIMENTS_DIR


DEFAULT_BENCHMARK_PATH = EXPERIMENTS_DIR / "benchmark_results.json"

MODEL_EXPERIMENT_PREFIXES: List[Tuple[str, str, str]] = [
    ("simple_cnn", "Baseline — Simple CNN", "cnn"),
    ("resnet18", "Model 1 — ResNet18", "resnet"),
    ("cnn_bigru", "Model 2 — CNN-BiGRU", "bigru"),
]


def _load_json_dict(path: Path) -> Optional[Dict[str, Any]]:
    if not path.exists():
        return None
    try:
        with path.open("r", encoding="utf-8") as f:
            data = json.load(f)
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None


def load_benchmark_results(path: Path = DEFAULT_BENCHMARK_PATH) -> Optional[Dict[str, Any]]:
    """Load saved evaluation metrics from Kaggle if provided, else return None."""
    return _load_json_dict(path)


def load_per_model_experiments(
    experiments_dir: Path = EXPERIMENTS_DIR,
) -> Optional[Dict[str, Any]]:
    """Load per-model <prefix>_config.json and <prefix>_metrics.json exports from experiments/."""
    models: List[Dict[str, Any]] = []
    shared_config: Optional[Dict[str, Any]] = None

    for model_key, display_name, prefix in MODEL_EXPERIMENT_PREFIXES:
        cfg = _load_json_dict(experiments_dir / f"{prefix}_config.json")
        metrics = _load_json_dict(experiments_dir / f"{prefix}_metrics.json")
        if cfg is None and metrics is None:
            continue
        if shared_config is None and cfg is not None:
            shared_config = cfg
        models.append(
            {
                "model_key": model_key,
                "display_name": display_name,
                "prefix": prefix,
                "config": cfg or {},
                "metrics": metrics or {},
            }
        )

    if not models:
        return None
    return {"shared_config": shared_config or {}, "models": models}
