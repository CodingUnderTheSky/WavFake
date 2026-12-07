"""Streamlit Web Application: AI-Generated Speech Detection (3-Model Comparative Analyzer).

Run locally:
    streamlit run app.py
"""

from pathlib import Path
from typing import Dict, Optional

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


st.set_page_config(
    page_title="AI-Generated Speech Detection — 3-Model Analyzer",
    page_icon="🎙️",
    layout="wide",
    initial_sidebar_state="collapsed",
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


def _reset_other_inputs(
    *,
    clear_upload: bool = False,
    clear_record: bool = False,
    clear_select: bool = False,
) -> bool:
    """Clear inactive input widgets via dynamic keys so stale selections don't linger."""
    changed = False
    if clear_upload:
        st.session_state["uploader_key"] += 1
        st.session_state.pop("last_upload_sig", None)
        changed = True
    if clear_record:
        st.session_state["recorder_key"] += 1
        st.session_state.pop("last_record_sig", None)
        changed = True
    if clear_select:
        st.session_state["selectbox_key"] += 1
        st.session_state["last_selectbox_sig"] = (st.session_state["selectbox_key"], "(None)")
        changed = True
    return changed


def _render_model_card(col, result: PredictionResult) -> None:
    """Render one column of the 3-way side-by-side comparison."""
    with col:
        with st.container(border=True):
            st.markdown(f"### {result.display_name}")

            if result.predicted_class == "FAKE":
                st.error("### Prediction: FAKE (AI-Generated)", icon="🤖")
            else:
                st.success("### Prediction: REAL (Human Speech)", icon="🧑")

            st.metric(
                label="Confidence Score",
                value=f"{result.confidence * 100:.1f}%",
            )

            if result.window_results:
                with st.expander(f"5-Second Interval Breakdown ({len(result.window_results)})", expanded=False):
                    df_win = pd.DataFrame(
                        [
                            {
                                "Interval": w.interval_label,
                                "Prediction": w.predicted_class,
                                "Confidence": f"{w.confidence * 100:.1f}%",
                                "Time (ms)": f"{w.inference_time_ms:.2f}",
                            }
                            for w in result.window_results
                        ]
                    )
                    st.dataframe(df_win, width="stretch", hide_index=True)


def _render_analysis_tab(handles: Dict[str, LoadedModelHandle]) -> None:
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

    st.divider()
    st.subheader("Upload, Record, or Pick a Sample Audio Clip")

    st.session_state.setdefault("uploader_key", 0)
    st.session_state.setdefault("selectbox_key", 0)
    st.session_state.setdefault("recorder_key", 0)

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
            key=f"audio_uploader_{st.session_state['uploader_key']}",
        )

    clicked_sample_path: Optional[Path] = None
    for col, (kind, label, desc) in zip((real_col, fake_col), sample_specs):
        target_path = sample_paths[kind]
        with col:
            st.write("")
            st.write("")
            clicked = st.button(
                label,
                width="stretch",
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

    rec_col, sel_col = st.columns([1.4, 1.6])
    with rec_col:
        recorded_audio = st.audio_input(
            "Or record audio with your microphone:",
            key=f"audio_recorder_{st.session_state['recorder_key']}",
        )
    with sel_col:
        sample_files = _list_sample_audio_files()
        chosen_name = "(None)"
        if sample_files:
            sample_names = ["(None)"] + [p.name for p in sample_files]
            chosen_name = st.selectbox(
                "Or select any file from `sample_audio/`:",
                sample_names,
                key=f"sample_select_{st.session_state['selectbox_key']}",
            )

    selectbox_sig = (st.session_state["selectbox_key"], chosen_name)
    selectbox_changed = selectbox_sig != st.session_state.get("last_selectbox_sig", (0, "(None)"))
    st.session_state["last_selectbox_sig"] = selectbox_sig
    selected_sample_path = SAMPLE_AUDIO_DIR / chosen_name if chosen_name != "(None)" else None

    upload_sig = (uploaded_file.name, uploaded_file.size) if uploaded_file is not None else None
    upload_changed = upload_sig != st.session_state.get("last_upload_sig")
    st.session_state["last_upload_sig"] = upload_sig

    record_sig = (recorded_audio.name, recorded_audio.size) if recorded_audio is not None else None
    record_changed = record_sig != st.session_state.get("last_record_sig")
    st.session_state["last_record_sig"] = record_sig

    if clicked_sample_path is not None:
        st.session_state["active_sample_path"] = str(clicked_sample_path)
        if _reset_other_inputs(
            clear_upload=uploaded_file is not None,
            clear_record=recorded_audio is not None,
            clear_select=chosen_name != "(None)",
        ):
            st.rerun()
    elif selectbox_changed:
        if selected_sample_path is not None:
            st.session_state["active_sample_path"] = str(selected_sample_path)
            if _reset_other_inputs(
                clear_upload=uploaded_file is not None,
                clear_record=recorded_audio is not None,
            ):
                st.rerun()
        else:
            st.session_state.pop("active_sample_path", None)
    elif record_changed:
        st.session_state.pop("active_sample_path", None)
        if _reset_other_inputs(
            clear_upload=uploaded_file is not None,
            clear_select=chosen_name != "(None)",
        ):
            st.rerun()
    elif upload_changed:
        st.session_state.pop("active_sample_path", None)
        if _reset_other_inputs(
            clear_record=recorded_audio is not None,
            clear_select=chosen_name != "(None)",
        ):
            st.rerun()

    audio_bytes: Optional[bytes] = None
    filename: Optional[str] = None
    active_sample_str = st.session_state.get("active_sample_path")
    active_sample = Path(active_sample_str) if active_sample_str else None
    if active_sample is not None and active_sample.exists():
        audio_bytes = active_sample.read_bytes()
        filename = active_sample.name
    elif recorded_audio is not None:
        audio_bytes = recorded_audio.getvalue()
        filename = recorded_audio.name or "recorded_audio.wav"
    elif uploaded_file is not None:
        audio_bytes = uploaded_file.getvalue()
        filename = uploaded_file.name

    if audio_bytes is None or filename is None:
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
            feature_stats=feature_stats,
        )
    except AudioValidationError as exc:
        st.error(f"Audio Validation Failed: {exc}")
        return
    except Exception as exc:
        st.error(f"Unexpected error during audio preprocessing: {exc}")
        return

    meta = preprocessed.metadata

    # Audio playback, download & validation summary
    st.divider()
    st.markdown("### Audio Validation & Input Summary")
    play_col, info_col = st.columns([1.1, 2.9])
    mime_map = {
        "WAV": "audio/wav",
        "FLAC": "audio/flac",
        "MP3": "audio/mpeg",
        "OGG": "audio/ogg",
        "M4A": "audio/mp4",
    }
    with play_col:
        st.audio(audio_bytes)
        st.download_button(
            label="⬇️ Download Audio",
            data=audio_bytes,
            file_name=filename,
            mime=mime_map.get(meta.file_format, "application/octet-stream"),
            width="stretch",
        )
        if meta.is_near_silent:
            st.warning("Uploaded audio has very low/near-zero amplitude (possible silence).")
    with info_col:
        c1, c2, c3 = st.columns([0.85, 1.05, 1.5])
        c1.metric("Format", meta.file_format)
        c2.metric("Original Duration", f"{meta.original_duration_sec:.2f} s")
        c3.metric("Length Adjustment", meta.duration_adjustment)

    # Side-by-Side 3-Model Inference
    st.divider()
    st.markdown("### Side-by-Side Model Comparison")

    summary: ComparisonSummary = run_all_models_inference(
        handles=handles,
        preprocessed=preprocessed,
    )

    sum1, sum2, sum3 = st.columns(3)
    sum1.metric("Consensus Verdict", summary.consensus_class)
    sum2.metric("Model Agreement", f"{summary.agreement_count} / {summary.total_models}")
    sum3.metric(
        f"Mean P({summary.consensus_class})",
        f"{summary.majority_mean_prob * 100:.1f}%",
    )

    cols = st.columns(len(MODEL_SPECS))
    for col, res in zip(cols, summary.results):
        _render_model_card(col, res)

    df_comp = pd.DataFrame(
        [
            {
                "Model": r.display_name,
                "Prediction": r.predicted_class,
                "Confidence": f"{r.confidence * 100:.2f}%",
                "Latency (ms)": f"{r.inference_time_ms:.2f}",
            }
            for r in summary.results
        ]
    )
    st.markdown("**Structured Prediction Comparison**")
    st.dataframe(df_comp, width="stretch", hide_index=True)


def main() -> None:
    handles = _load_cached_models(_build_cache_key())

    st.title("🎙️ AI-Generated Speech Detection — Comparative Model Analyzer")
    st.caption(
        "Binary Audio Classification (`REAL = 0`, `FAKE = 1`) "
        "using Log-Mel Spectrograms across Simple CNN, ResNet18, and CNN-BiGRU"
    )

    _render_analysis_tab(handles=handles)


if __name__ == "__main__":
    main()
