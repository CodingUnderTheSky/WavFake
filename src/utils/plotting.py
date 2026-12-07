"""Matplotlib visualizations for audio waveforms, Log-Mel Spectrograms, and model comparisons."""

from typing import List, Optional

import matplotlib.pyplot as plt
import numpy as np

from src.models.inference import PredictionResult


def plot_waveform(
    waveform: np.ndarray,
    sample_rate: int,
    title: str = "Preprocessed Audio Waveform (22.05 kHz, Mono, 5.0s)",
) -> plt.Figure:
    """Render time-domain audio waveform."""
    fig, ax = plt.subplots(figsize=(8, 2.4), dpi=120)
    times = np.arange(len(waveform)) / float(sample_rate)
    ax.plot(times, waveform, linewidth=0.7, color="#2563EB")
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("Amplitude", fontsize=9)
    ax.set_ylim(-1.05, 1.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    fig.tight_layout()
    return fig


def plot_log_mel_spectrogram(
    log_mel_db: np.ndarray,
    sample_rate: int,
    hop_length: int,
    title: str = "Log-Mel Spectrogram (dB)",
) -> plt.Figure:
    """Render 2D Log-Mel Spectrogram (Mel bands vs time)."""
    fig, ax = plt.subplots(figsize=(8, 3.2), dpi=120)
    duration_sec = (log_mel_db.shape[1] * hop_length) / float(sample_rate)
    img = ax.imshow(
        log_mel_db,
        origin="lower",
        aspect="auto",
        extent=[0.0, duration_sec, 0, log_mel_db.shape[0]],
        cmap="magma",
    )
    ax.set_title(title, fontsize=10, fontweight="bold")
    ax.set_xlabel("Time (s)", fontsize=9)
    ax.set_ylabel("Mel Band", fontsize=9)
    cbar = fig.colorbar(img, ax=ax, format="%+2.0f dB")
    cbar.ax.tick_params(labelsize=8)
    fig.tight_layout()
    return fig


def plot_probability_comparison(results: List[PredictionResult]) -> plt.Figure:
    """Side-by-side horizontal stacked bar chart comparing REAL vs FAKE probabilities."""
    fig, ax = plt.subplots(figsize=(8, 2.6), dpi=120)
    names = [r.display_name for r in results]
    p_real = [r.prob_real * 100.0 for r in results]
    p_fake = [r.prob_fake * 100.0 for r in results]
    y = np.arange(len(names))

    ax.barh(y, p_real, color="#16A34A", label="REAL (Human Speech)", height=0.52)
    ax.barh(y, p_fake, left=p_real, color="#DC2626", label="FAKE (AI-Generated)", height=0.52)
    ax.axvline(50.0, color="#374151", linestyle="--", linewidth=1.0, alpha=0.8)

    for idx, (pr, pf) in enumerate(zip(p_real, p_fake)):
        ax.text(max(pr / 2.0, 4.0), idx, f"{pr:.1f}%", va="center", ha="center", color="white", fontsize=8, fontweight="bold")
        ax.text(min(pr + pf / 2.0, 96.0), idx, f"{pf:.1f}%", va="center", ha="center", color="white", fontsize=8, fontweight="bold")

    ax.set_yticks(y)
    ax.set_yticklabels(names, fontsize=9)
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Class Probability (%)", fontsize=9)
    ax.set_title("Side-by-Side Class Probability Comparison", fontsize=10, fontweight="bold")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_confusion_matrix(
    cm: List[List[int]],
    title: str = "Confusion Matrix",
    labels: Optional[List[str]] = None,
) -> plt.Figure:
    """Plot a square confusion matrix exported from Kaggle evaluation."""
    arr = np.array(cm, dtype=float)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Confusion matrix must be a non-empty square 2D array, got shape {arr.shape}.")

    n_classes = arr.shape[0]
    if labels is None:
        labels = ["REAL (0)", "FAKE (1)"] if n_classes == 2 else [str(i) for i in range(n_classes)]
    elif len(labels) != n_classes:
        raise ValueError(f"Expected {n_classes} labels for confusion matrix, got {len(labels)}.")

    ticks = list(range(n_classes))
    fig, ax = plt.subplots(figsize=(3.5, 3.0), dpi=120)
    ax.imshow(arr, cmap="Blues")
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("Predicted Label", fontsize=8)
    ax.set_ylabel("True Label", fontsize=8)
    ax.set_title(title, fontsize=9, fontweight="bold")

    thresh = arr.max() / 2.0 if arr.size else 0.0
    for i in range(arr.shape[0]):
        for j in range(arr.shape[1]):
            val = int(arr[i, j])
            ax.text(
                j,
                i,
                f"{val}",
                ha="center",
                va="center",
                color="white" if arr[i, j] > thresh else "black",
                fontsize=10,
                fontweight="bold",
            )
    fig.tight_layout()
    return fig
