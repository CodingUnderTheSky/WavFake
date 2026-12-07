"""Streamlit Web Application: AI-Generated Speech Detection (3-Model Comparative Analyzer).

Run locally:
    streamlit run app.py
"""

from pathlib import Path
from typing import Dict, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from src.audio.preprocessing import (
    AudioValidationError,
    PreprocessedAudio,
    preprocess_audio,
)
from src.config import (
    DEFAULT_AUDIO_CONFIG,
    MODEL_SPECS,
    SAMPLE_AUDIO_DIR,
    SUPPORTED_AUDIO_FORMATS,
)
from src.models.inference import (
    ComparisonSummary,
    LoadedModelHandle,
    PredictionResult,
    load_all_models,
    run_all_models_inference,
)
from src.utils.experiments import (
    DEFAULT_BENCHMARK_PATH,
    load_benchmark_results,
    load_per_model_experiments,
)
from src.utils.plotting import (
    plot_confusion_matrix,
    plot_log_mel_spectrogram,
    plot_probability_comparison,
    plot_waveform,
)


st.set_page_config(
    page_title="AI-Generated Speech Detection — 3-Model Analyzer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _list_sample_audio_files(sample_dir: Path = SAMPLE_AUDIO_DIR) -> list:
    """Return sorted audio files placed in sample_audio/."""
    if not sample_dir.exists():
        return []
    return sorted(
        [
            p
            for p in sample_dir.glob("*")
            if p.is_file() and p.suffix.lstrip(".").lower() in SUPPORTED_AUDIO_FORMATS
        ]
    )


def _find_sample_file(kind: str, sample_dir: Path = SAMPLE_AUDIO_DIR) -> Optional[Path]:
    """Resolve sample_real.* / sample_fake.* (or any matching *real*/*fake* clip) in sample_audio/."""
    files = _list_sample_audio_files(sample_dir)
    target_stem = f"sample_{kind.lower()}"
    for p in files:
        if p.stem.lower() == target_stem:
            return p
    for p in files:
        if kind.lower() in p.stem.lower():
            return p
    return None


def _format_params(num_params: Optional[int]) -> str:
    if num_params is None:
        return "N/A"
    if num_params >= 1_000_000:
        return f"{num_params / 1_000_000:.2f}M ({num_params:,})"
    if num_params >= 1_000:
        return f"{num_params / 1_000:.1f}K ({num_params:,})"
    return f"{num_params:,}"


@st.cache_resource
def _load_cached_models(cache_key: tuple) -> Dict[str, LoadedModelHandle]:
    """Cache loaded model handles across Streamlit reruns, keyed by checkpoint mtime."""
    _ = cache_key
    return load_all_models()


def _build_cache_key() -> tuple:
    entries = []
    for spec in MODEL_SPECS:
        mtime = spec.checkpoint_path.stat().st_mtime if spec.checkpoint_path.exists() else None
        entries.append((spec.key, mtime))
    return tuple(entries)


def _render_sidebar() -> str:
    """Render sidebar controls for audio preprocessing settings."""
    st.sidebar.title("System Configuration")

    st.sidebar.subheader("Preprocessing Settings")
    crop_strategy = st.sidebar.radio(
        "Duration > 5.0s crop strategy",
        options=["center", "start"],
        index=0,
        help="How audio longer than 5.0 seconds is trimmed before Log-Mel extraction.",
    )
    st.sidebar.markdown(
        f"""
        - **Sample Rate:** `{DEFAULT_AUDIO_CONFIG.sample_rate:,} Hz`
        - **Target Duration:** `{DEFAULT_AUDIO_CONFIG.duration_sec:.1f} s`
        - **Mel Bands:** `{DEFAULT_AUDIO_CONFIG.n_mels}`
        - **FFT / Hop:** `{DEFAULT_AUDIO_CONFIG.n_fft}` / `{DEFAULT_AUDIO_CONFIG.hop_length}`
        - **Channels:** `1 (Mono)`
        """
    )

    return crop_strategy


def _render_model_card(col, result: PredictionResult, spec_description: str, arch_summary: list) -> None:
    """Render one column of the 3-way side-by-side comparison."""
    with col:
        with st.container(border=True):
            st.markdown(f"### {result.display_name}")
            st.caption(f"Role: **{result.role}**")

            if result.predicted_class == "FAKE":
                st.error(f"### Prediction: FAKE (AI-Generated)", icon="🤖")
            else:
                st.success(f"### Prediction: REAL (Human Speech)", icon="🧑")

            st.metric(
                label="Confidence Score",
                value=f"{result.confidence * 100:.1f}%",
                delta=f"P(FAKE)={result.prob_fake * 100:.1f}% | P(REAL)={result.prob_real * 100:.1f}%",
                delta_color="off",
            )
            st.progress(float(np.clip(result.prob_fake, 0.0, 1.0)), text=f"AI-Generated Probability: {result.prob_fake * 100:.1f}%")

            m1, m2 = st.columns(2)
            m1.metric("Inference Time", f"{result.inference_time_ms:.2f} ms")
            m2.metric(
                "Model Size",
                f"{result.model_size_mb:.2f} MB" if result.model_size_mb is not None else "N/A",
            )
            st.caption(f"**Parameters:** {_format_params(result.num_parameters)}")
            st.caption(f"**Status:** {result.status_message}")

            with st.expander("Architecture & Rationale"):
                st.write(spec_description)
                for line in arch_summary:
                    st.markdown(f"- `{line}`")


def _render_analysis_tab(
    handles: Dict[str, LoadedModelHandle],
    crop_strategy: str,
) -> None:
    """Render the main Upload -> Validate -> Preprocess -> Side-by-Side Comparison workflow."""
    unloaded = [h for h in handles.values() if not h.is_loaded]
    if unloaded:
        missing_lines = []
        for h in unloaded:
            if not h.spec.checkpoint_path.exists():
                missing_lines.append(
                    f"- **{h.spec.display_name}**: missing `checkpoints/{h.spec.checkpoint_filename}`"
                )
            else:
                missing_lines.append(
                    f"- **{h.spec.display_name}**: failed to load `checkpoints/{h.spec.checkpoint_filename}` ({h.status_message})"
                )
        st.error(
            "Trained model checkpoints are required to run inference:\n\n" + "\n".join(missing_lines)
        )
        return

    st.subheader("Upload Audio for Side-by-Side Model Comparison")

    sample_specs = [
        ("real", "🧑 Try Real Sample", "human speech"),
        ("fake", "🤖 Try AI-Fake Sample", "AI speech"),
    ]
    sample_paths = {kind: _find_sample_file(kind) for kind, _, _ in sample_specs}

    upload_col, real_col, fake_col = st.columns([2.2, 1, 1])
    with upload_col:
        uploaded_file = st.file_uploader(
            f"Choose an audio file ({', '.join('.' + ext for ext in SUPPORTED_AUDIO_FORMATS)})",
            type=list(SUPPORTED_AUDIO_FORMATS),
        )

    clicked_sample_path: Optional[Path] = None
    for col, (kind, label, desc) in zip((real_col, fake_col), sample_specs):
        target_path = sample_paths[kind]
        with col:
            st.write("")
            st.write("")
            clicked = st.button(
                label,
                use_container_width=True,
                disabled=target_path is None,
                help=(
                    f"Load sample {desc} ({target_path.name})"
                    if target_path is not None
                    else f"Place sample_{kind}.wav (or a *{kind}* clip) in sample_audio/ to enable."
                ),
            )
            if clicked and target_path is not None:
                clicked_sample_path = target_path

    if any(p is None for p in sample_paths.values()):
        st.caption(
            "Tip: Add `sample_real.wav` and `sample_fake.wav` inside `sample_audio/` to enable the one-click sample buttons."
        )

    # Check if user placed additional sample files in sample_audio/
    sample_files = _list_sample_audio_files()

    chosen_name = "(None)"
    if sample_files:
        sample_names = ["(None)"] + [p.name for p in sample_files]
        chosen_name = st.selectbox("Or select any file from `sample_audio/`:", sample_names)

    selectbox_changed = chosen_name != st.session_state.get("last_selectbox_choice", "(None)")
    st.session_state["last_selectbox_choice"] = chosen_name
    selected_sample_path = SAMPLE_AUDIO_DIR / chosen_name if chosen_name != "(None)" else None

    upload_sig = (uploaded_file.name, uploaded_file.size) if uploaded_file is not None else None
    upload_changed = upload_sig != st.session_state.get("last_upload_sig")
    st.session_state["last_upload_sig"] = upload_sig

    if clicked_sample_path is not None:
        st.session_state["active_sample_path"] = str(clicked_sample_path)
    elif selectbox_changed and selected_sample_path is not None:
        st.session_state["active_sample_path"] = str(selected_sample_path)
    elif upload_changed or (selectbox_changed and selected_sample_path is None):
        st.session_state.pop("active_sample_path", None)

    audio_bytes: Optional[bytes] = None
    filename: Optional[str] = None
    active_sample_str = st.session_state.get("active_sample_path")
    active_sample = Path(active_sample_str) if active_sample_str else None
    if active_sample is not None and active_sample.exists():
        audio_bytes = active_sample.read_bytes()
        filename = active_sample.name
    elif uploaded_file is not None:
        audio_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name

    if audio_bytes is None or filename is None:
        st.info(
            "Upload a speech audio file above (e.g., from LJSpeech or WaveFake) or click "
            "**Try Real Sample** / **Try AI-Fake Sample** to run the 3-model comparison pipeline."
        )
        return

    # Use training feature_stats if any loaded checkpoint provides them
    feature_stats = next(
        (h.feature_stats for h in handles.values() if h.feature_stats is not None),
        None,
    )

    try:
        preprocessed: PreprocessedAudio = preprocess_audio(
            audio_bytes=audio_bytes,
            filename=filename,
            cfg=DEFAULT_AUDIO_CONFIG,
            crop_strategy=crop_strategy,
            feature_stats=feature_stats,
        )
    except AudioValidationError as exc:
        st.error(f"Audio Validation Failed: {exc}")
        return
    except Exception as exc:
        st.error(f"Unexpected error during audio preprocessing: {exc}")
        return

    meta = preprocessed.metadata

    # Audio playback & validation summary
    st.markdown("### 1. Audio Validation & Input Summary")
    play_col, info_col = st.columns([1.2, 2.8])
    with play_col:
        st.audio(audio_bytes)
        if meta.is_near_silent:
            st.warning("Uploaded audio has very low/near-zero amplitude (possible silence).")
    with info_col:
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Format", meta.file_format)
        c2.metric("Original SR", f"{meta.original_sample_rate:,} Hz")
        c3.metric("Channels", f"{meta.original_channels} -> 1 (Mono)")
        c4.metric("Original Duration", f"{meta.original_duration_sec:.2f} s")

        c5, c6, c7, c8 = st.columns(4)
        c5.metric("Target Duration", f"{meta.target_duration_sec:.1f} s")
        c6.metric("Length Adjustment", meta.duration_adjustment)
        c7.metric("Peak Amplitude", f"{meta.peak_amplitude_raw:.3f}")
        c8.metric("Tensor Shape", f"{tuple(preprocessed.model_input_tensor.shape)}")

    # Side-by-Side 3-Model Inference
    st.divider()
    st.markdown("### 2. Side-by-Side Model Comparison")

    summary: ComparisonSummary = run_all_models_inference(
        handles=handles,
        preprocessed=preprocessed,
    )

    sum1, sum2, sum3, sum4 = st.columns(4)
    sum1.metric("Consensus Verdict", summary.consensus_class)
    sum2.metric("Model Agreement", f"{summary.agreement_count} / {summary.total_models}")
    sum3.metric("Mean P(FAKE)", f"{summary.mean_prob_fake * 100:.1f}%")
    sum4.metric("Fastest Inference", summary.fastest_model_name.split("—")[-1].strip())

    if summary.agreement_count < summary.total_models:
        st.info(
            "**Model Disagreement Observed:** The three architectures did not reach unanimous consensus. "
            "In comparative evaluation, disagreements often occur when local spectral artifacts (captured by Simple CNN) "
            "differ from deeper residual features (ResNet18) or sequential temporal patterns (CNN-BiGRU)."
        )

    cols = st.columns(len(MODEL_SPECS))
    spec_map = {s.key: s for s in MODEL_SPECS}
    for col, res in zip(cols, summary.results):
        spec = spec_map[res.model_key]
        _render_model_card(col, res, spec.short_description, spec.architecture_summary)

    # Probability chart & comparison table
    chart_col, table_col = st.columns([1.2, 1.3])
    with chart_col:
        fig_prob = plot_probability_comparison(summary.results)
        st.pyplot(fig_prob, use_container_width=True)
        plt.close(fig_prob)
    with table_col:
        df_comp = pd.DataFrame(
            [
                {
                    "Model": r.display_name,
                    "Prediction": r.predicted_class,
                    "Confidence": f"{r.confidence * 100:.2f}%",
                    "P(REAL)": f"{r.prob_real * 100:.2f}%",
                    "P(FAKE)": f"{r.prob_fake * 100:.2f}%",
                    "Latency (ms)": round(r.inference_time_ms, 2),
                }
                for r in summary.results
            ]
        )
        st.markdown("**Structured Prediction Comparison**")
        st.dataframe(df_comp, use_container_width=True, hide_index=True)

    # Signal & Spectrogram Inspection
    st.divider()
    st.markdown("### 3. Preprocessing & Log-Mel Spectrogram Analysis")
    st.caption(
        f"Loader backend: `{meta.loader_backend}` | Spectrogram backend: `{meta.spectrogram_backend}` | "
        f"Feature normalization: `{meta.feature_normalization}`"
    )

    viz1, viz2 = st.columns(2)
    with viz1:
        fig_wave = plot_waveform(preprocessed.processed_waveform, preprocessed.sample_rate)
        st.pyplot(fig_wave, use_container_width=True)
        plt.close(fig_wave)
    with viz2:
        fig_mel = plot_log_mel_spectrogram(
            preprocessed.log_mel_raw_db,
            sample_rate=preprocessed.sample_rate,
            hop_length=DEFAULT_AUDIO_CONFIG.hop_length,
        )
        st.pyplot(fig_mel, use_container_width=True)
        plt.close(fig_mel)

    with st.expander("How to interpret the Log-Mel Spectrogram"):
        st.markdown(
            f"""
            - **Horizontal axis (Time):** Shows how speech energy evolves across the {DEFAULT_AUDIO_CONFIG.duration_sec:.1f}-second window (`{DEFAULT_AUDIO_CONFIG.expected_time_frames}` frames at `{DEFAULT_AUDIO_CONFIG.sample_rate:,} Hz`, `hop_length={DEFAULT_AUDIO_CONFIG.hop_length}`).
            - **Vertical axis (Mel Frequency Bands):** `{DEFAULT_AUDIO_CONFIG.n_mels}` Mel-scaled frequency bins compressing high frequencies and preserving human-perceptible pitch/formant bands.
            - **Why it helps detect AI speech:** Neural vocoders (e.g., WaveFake generators like MelGAN, HiFi-GAN, Parallel WaveGAN, WaveGlow) can leave subtle phase/harmonic artifacts, high-frequency smoothing, or temporal discontinuities across frames.
            """
        )


def _render_per_model_experiments(exp_data: Dict[str, object]) -> None:
    """Render metrics from experiments/<prefix>_config.json and <prefix>_metrics.json."""
    st.success("Loaded Kaggle training configs & evaluation metrics from `experiments/`.")

    shared_cfg: Dict[str, object] = exp_data.get("shared_config", {})  # type: ignore
    models_entries: list = exp_data.get("models", [])  # type: ignore

    if shared_cfg:
        st.markdown("#### Training & Dataset Configuration")
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Sample Rate", f"{shared_cfg.get('sample_rate', 22050):,} Hz")
        c2.metric("Input Shape", f"(1, {shared_cfg.get('n_mels', 128)}, {shared_cfg.get('n_frames', 431)})")
        c3.metric("Batch / LR", f"{shared_cfg.get('batch_size', 32)} / {shared_cfg.get('lr', 0.001)}")
        c4.metric("Max Epochs (Patience)", f"{shared_cfg.get('max_epochs', 20)} ({shared_cfg.get('patience', 5)})")

        seen = ", ".join(f"`{g}`" for g in shared_cfg.get("seen_generators", []))  # type: ignore
        held_out = ", ".join(f"`{g}`" for g in shared_cfg.get("held_out_generators", []))  # type: ignore
        if seen:
            st.caption(f"**Seen WaveFake generators:** {seen}")
        if held_out:
            st.caption(f"**Held-out unseen generator:** {held_out}")

    metric_rows = []
    unseen_rows = []
    robustness_rows = []
    ext_source_rows = []
    ext_ood_rows = []

    for entry in models_entries:
        name = entry["display_name"]
        m: Dict[str, object] = entry.get("metrics", {})
        if not m:
            continue
        metric_rows.append(
            {
                "Model": name,
                "Accuracy": m.get("test_accuracy"),
                "Balanced Acc": m.get("test_balanced_accuracy"),
                "Precision": m.get("test_precision"),
                "Recall": m.get("test_recall"),
                "F1": m.get("test_f1"),
                "ROC-AUC": m.get("test_roc_auc"),
                "EER": m.get("test_eer"),
                "Latency (ms/sample)": m.get("test_ms_per_sample"),
                "Train Time (s)": m.get("train_time_s"),
                "Epochs": m.get("epochs"),
                "Params": m.get("params"),
            }
        )
        unseen_rows.append(
            {
                "Model": name,
                "Unseen Accuracy": m.get("unseen_test_accuracy"),
                "Unseen Balanced Acc": m.get("unseen_test_balanced_accuracy"),
                "Unseen Precision": m.get("unseen_test_precision"),
                "Unseen Recall": m.get("unseen_test_recall"),
                "Unseen F1": m.get("unseen_test_f1"),
                "Unseen ROC-AUC": m.get("unseen_test_roc_auc"),
                "Unseen EER": m.get("unseen_test_eer"),
                "Latency (ms/sample)": m.get("unseen_test_ms_per_sample"),
            }
        )
        for r in m.get("robustness", []):  # type: ignore
            robustness_rows.append(
                {
                    "Model": name,
                    "Condition": r.get("condition"),
                    "Accuracy": r.get("accuracy"),
                    "Recall (FAKE)": r.get("recall_FAKE"),
                    "False Positive (REAL→FAKE)": r.get("REAL_dianggap_FAKE"),
                    "ROC-AUC": r.get("roc_auc"),
                    "EER": r.get("eer"),
                }
            )
        for s in m.get("external_per_source", []):  # type: ignore
            ext_source_rows.append(
                {
                    "Model": name,
                    "Source": s.get("source"),
                    "N": s.get("n"),
                    "Accuracy": s.get("accuracy (benar label)"),
                    "Mean P(FAKE)": s.get("mean P(FAKE)"),
                }
            )
        for o in m.get("external_ood", []):  # type: ignore
            ext_ood_rows.append(
                {
                    "Model": name,
                    "Comparison": o.get("REAL vs"),
                    "Balanced Acc": o.get("balanced_acc"),
                    "ROC-AUC": o.get("roc_auc"),
                    "EER": o.get("eer"),
                }
            )

    if metric_rows:
        st.markdown("#### In-Distribution Test Set Metrics")
        st.dataframe(pd.DataFrame(metric_rows), use_container_width=True, hide_index=True)

    if unseen_rows:
        st.markdown("#### Unseen Generator Generalization (`ljspeech_waveglow`)")
        st.dataframe(pd.DataFrame(unseen_rows), use_container_width=True, hide_index=True)

    if robustness_rows:
        st.markdown("#### Robustness Evaluation (Low-Pass Filtering & Additive Noise)")
        st.dataframe(pd.DataFrame(robustness_rows), use_container_width=True, hide_index=True)

    if ext_source_rows or ext_ood_rows:
        with st.expander("External Out-of-Distribution (OOD) Evaluation (`LibriTTS`, `JSUT`, `Conformer`)"):
            if ext_source_rows:
                st.markdown("**Per-Source Accuracy & Mean P(FAKE)**")
                st.dataframe(pd.DataFrame(ext_source_rows), use_container_width=True, hide_index=True)
            if ext_ood_rows:
                st.markdown("**Overall OOD Balanced Accuracy / ROC-AUC / EER**")
                st.dataframe(pd.DataFrame(ext_ood_rows), use_container_width=True, hide_index=True)


def _render_benchmarks_tab() -> None:
    """Render architecture comparison and Kaggle evaluation metrics."""
    st.subheader("Architecture Comparison & Experimental Evaluation")

    arch_rows = [
        {
            "Model": spec.display_name,
            "Role": spec.role,
            "Feature Extraction": "2D CNN" if spec.key != "resnet18" else "Residual CNN (18 layers)",
            "Temporal Modeling": spec.temporal_modeling,
            "Input Shape": f"(B, 1, {DEFAULT_AUDIO_CONFIG.n_mels}, {DEFAULT_AUDIO_CONFIG.expected_time_frames})",
            "Output": "2 classes (REAL=0, FAKE=1)",
            "Research Basis": spec.reference_basis,
        }
        for spec in MODEL_SPECS
    ]
    st.dataframe(pd.DataFrame(arch_rows), use_container_width=True, hide_index=True)

    st.divider()
    per_model_data = load_per_model_experiments()
    if per_model_data is not None:
        _render_per_model_experiments(per_model_data)
        return

    benchmark_data = load_benchmark_results(DEFAULT_BENCHMARK_PATH)
    if benchmark_data is None:
        st.info(
            "No Kaggle evaluation report found at `experiments/benchmark_results.json`. "
            "Once your teammate finishes training and testing on Kaggle (LJSpeech + WaveFake), "
            "drop the exported metrics JSON there to display real Accuracy, Precision, Recall, "
            "F1-score, Confusion Matrices, and Cross-Generator Generalization results here."
        )
        with st.expander("Expected `experiments/benchmark_results.json` Schema"):
            st.code(
                """{
  "dataset_summary": {
    "real_samples": 13100,
    "fake_samples": 0,
    "split_strategy": "Grouped by source utterance ID (70/15/15)"
  },
  "models": [
    {
      "model_key": "simple_cnn",
      "display_name": "Baseline — Simple CNN",
      "accuracy": 0.0,
      "precision": 0.0,
      "recall": 0.0,
      "f1_score": 0.0,
      "training_time_min": 0.0,
      "parameters": 0,
      "confusion_matrix": [[0, 0], [0, 0]]
    }
  ]
}""",
                language="json",
            )
        return

    st.success("Loaded real experiment results from `experiments/benchmark_results.json`.")
    if "dataset_summary" in benchmark_data:
        st.json(benchmark_data["dataset_summary"])

    models_metrics = benchmark_data.get("models", [])
    if models_metrics:
        st.markdown("#### Test Set Classification Metrics")
        df_metrics = pd.DataFrame(
            [
                {
                    "Model": m.get("display_name", m.get("model_key")),
                    "Accuracy": m.get("accuracy"),
                    "Precision": m.get("precision"),
                    "Recall": m.get("recall"),
                    "F1-score": m.get("f1_score"),
                    "Training Time (min)": m.get("training_time_min"),
                    "Parameters": m.get("parameters"),
                }
                for m in models_metrics
            ]
        )
        st.dataframe(df_metrics, use_container_width=True, hide_index=True)

        cm_models = [m for m in models_metrics if "confusion_matrix" in m]
        if cm_models:
            st.markdown("#### Confusion Matrices")
            cm_cols = st.columns(len(cm_models))
            for col, m in zip(cm_cols, cm_models):
                with col:
                    try:
                        fig_cm = plot_confusion_matrix(
                            m["confusion_matrix"],
                            title=m.get("display_name", m.get("model_key", "Model")),
                        )
                        st.pyplot(fig_cm, use_container_width=True)
                        plt.close(fig_cm)
                    except ValueError as exc:
                        st.warning(f"Invalid confusion matrix: {exc}")


def _render_system_and_limitations_tab() -> None:
    """Render system architecture workflow and mandatory real-world suitability disclaimers."""
    st.subheader("System Workflow & Real-World Suitability")

    st.markdown(
        """
        ```text
        Uploaded Audio (.wav/.flac/.mp3/.ogg/.m4a)
               │
               ▼
        Audio Validation (Format, Non-empty, Readable Stream)
               │
               ▼
        Preprocessing (Mono -> Resample 22.05 kHz -> Peak Normalize -> Pad/Crop 5.0s)
               │
               ▼
        Log-Mel Spectrogram Extraction (n_mels=128, n_fft=1024, hop=256 -> Normalize)
               │
               ├────────────────────┬────────────────────┐
               ▼                    ▼                    ▼
        Baseline: Simple CNN   Model 1: ResNet18    Model 2: CNN-BiGRU
               │                    │                    │
               └────────────────────┴────────────────────┘
                                    │
                                    ▼
             Side-by-Side Prediction (REAL=0 / FAKE=1, Confidence, Latency)
        ```
        """
    )

    st.warning(
        "**Forensic Disclaimer:** Model predictions and confidence scores produced by this application "
        "are probabilistic deep learning estimates and **do not constitute absolute forensic proof** "
        "(*bukan bukti forensik mutlak*). Always corroborate results with contextual verification.",
        icon="⚠️",
    )

    col1, col2 = st.columns(2)
    with col1:
        st.markdown("#### Dataset Scope & Known Limitations")
        st.markdown(
            """
            - **Single-Speaker Source Bias:** LJSpeech consists of recordings from a single female English speaker reading non-fiction books.
            - **Language & Domain Scope:** Models trained on LJSpeech + WaveFake (English subset) may generalize less reliably to non-English speech, multi-speaker conversations, or noisy environments.
            - **Vocoder Generalization:** WaveFake covers specific neural vocoders (e.g., MelGAN, Parallel WaveGAN, Multi-Band/Full-Band MelGAN, HiFi-GAN, WaveGlow). Unseen commercial TTS or voice-cloning systems may exhibit different artifacts.
            """
        )
    with col2:
        st.markdown("#### Error Consequence Considerations")
        st.markdown(
            """
            - **False Negative (FAKE predicted as REAL):** AI-generated speech passes undetected — critical risk in voice impersonation, fraud screening, or media verification.
            - **False Positive (REAL predicted as FAKE):** Genuine human speech is wrongly flagged — can cause user friction or false accusations if treated as definitive proof.
            - **Practical Deployment Trade-off:** Comparing Baseline CNN, ResNet18, and CNN-BiGRU side-by-side highlights the balance between accuracy, generalization, model size, and inference latency.
            """
        )


def main() -> None:
    crop_strategy = _render_sidebar()
    handles = _load_cached_models(_build_cache_key())

    st.title("🎙️ AI-Generated Speech Detection — Comparative Model Analyzer")
    st.caption(
        "COMP6826001 Deep Learning Final Project | Binary Audio Classification (`REAL = 0`, `FAKE = 1`) "
        "using Log-Mel Spectrograms across Simple CNN, ResNet18, and CNN-BiGRU."
    )

    tab_analyze, tab_benchmarks, tab_system = st.tabs(
        [
            "🔍 Side-by-Side Audio Analysis",
            "📊 Model Benchmarks & Research Context",
            "⚙️ System Workflow & Limitations",
        ]
    )

    with tab_analyze:
        _render_analysis_tab(
            handles=handles,
            crop_strategy=crop_strategy,
        )
    with tab_benchmarks:
        _render_benchmarks_tab()
    with tab_system:
        _render_system_and_limitations_tab()


if __name__ == "__main__":
    main()
