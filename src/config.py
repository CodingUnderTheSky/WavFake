"""Central configuration for audio preprocessing, models, and Streamlit UI."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Tuple


PROJECT_ROOT = Path(__file__).resolve().parent.parent
CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
EXPERIMENTS_DIR = PROJECT_ROOT / "experiments"
SAMPLE_AUDIO_DIR = PROJECT_ROOT / "sample_audio"

CLASS_NAMES: Dict[int, str] = {
    0: "REAL",
    1: "FAKE",
}

SUPPORTED_AUDIO_FORMATS: Tuple[str, ...] = ("wav", "flac", "mp3", "ogg", "m4a")


@dataclass(frozen=True)
class AudioConfig:
    """Preprocessing & Log-Mel Spectrogram parameters matching Kaggle training config."""

    sample_rate: int = 22050
    duration_sec: float = 5.0
    n_fft: int = 1024
    hop_length: int = 256
    n_mels: int = 128
    fmin: float = 0.0
    fmax: float = 11025.0
    top_db: float = 80.0
    input_channels: int = 1

    @property
    def target_num_samples(self) -> int:
        return int(self.sample_rate * self.duration_sec)

    @property
    def expected_time_frames(self) -> int:
        # Standard STFT frame count with center=True padding in librosa/torchaudio: 1 + N // hop_length
        return 1 + (self.target_num_samples // self.hop_length)


@dataclass(frozen=True)
class ModelSpec:
    """Metadata and drop-in checkpoint path for each compared architecture."""

    key: str
    display_name: str
    role: str
    short_description: str
    temporal_modeling: str
    reference_basis: str
    checkpoint_filename: str
    architecture_summary: List[str] = field(default_factory=list)

    @property
    def checkpoint_path(self) -> Path:
        return CHECKPOINTS_DIR / self.checkpoint_filename


MODEL_SPECS: List[ModelSpec] = [
    ModelSpec(
        key="simple_cnn",
        display_name="Baseline — Simple CNN",
        role="Baseline",
        short_description=(
            "Lightweight 2D Convolutional Neural Network learning local spectral-temporal "
            "patterns directly from Log-Mel Spectrograms."
        ),
        temporal_modeling="Implicit (2D Conv + Pooling)",
        reference_basis="Gao et al. (2021); Frank & Schönherr (2021)",
        checkpoint_filename="simple_cnn_best.pt",
        architecture_summary=[
            "Input: (B, 1, 128, 431) Log-Mel Spectrogram",
            "3x [Conv2d(bias=False) -> BatchNorm2d -> ReLU -> MaxPool2d(2)]",
            "AdaptiveAvgPool2d(1, 1)",
            "Linear(128 -> 64) -> ReLU -> Dropout -> Linear(64 -> 2)",
        ],
    ),
    ModelSpec(
        key="resnet18",
        display_name="Model 1 — ResNet18",
        role="Deep Residual CNN",
        short_description=(
            "18-layer Residual Network adapted for 1-channel spectrogram input, using skip "
            "connections to preserve low-level spectral artifacts across deeper layers."
        ),
        temporal_modeling="Implicit (Deep Residual Hierarchy)",
        reference_basis="He et al. (2016) — Deep Residual Learning",
        checkpoint_filename="resnet18_best.pt",
        architecture_summary=[
            "Input: (B, 1, 128, 431) Log-Mel Spectrogram",
            "Modified ResNet18 stem Conv2d(1 -> 64, k=7, s=2) + 4 Residual stages",
            "AdaptiveAvgPool2d(1, 1)",
            "Linear(512 -> 2) (REAL=0, FAKE=1)",
        ],
    ),
    ModelSpec(
        key="cnn_bigru",
        display_name="Model 2 — CNN-BiGRU",
        role="Hybrid CRNN",
        short_description=(
            "Convolutional front-end extracting local frequency features, followed by a "
            "Bidirectional GRU to model forward and backward temporal speech dependencies."
        ),
        temporal_modeling="Explicit (Bidirectional GRU across time frames)",
        reference_basis="Adapted from Gao et al. (2021) CRNN spoofing detection",
        checkpoint_filename="cnn_bigru_best.pt",
        architecture_summary=[
            "Input: (B, 1, 128, 431) Log-Mel Spectrogram",
            "3x CNN blocks (1->32->64->128) + Linear projection (2048 -> 256)",
            "1-layer Bidirectional GRU (hidden=128) across time frames",
            "Mean + Max Temporal Pooling (512) -> Linear(512 -> 64 -> 2)",
        ],
    ),
]

DEFAULT_AUDIO_CONFIG = AudioConfig()
