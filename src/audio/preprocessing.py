"""Audio validation, preprocessing, and Log-Mel Spectrogram extraction pipeline.

Implements the pipeline defined in Project Guide Section C.4:
    Load audio -> Mono conversion -> Resample (16 kHz) -> Amplitude normalization
    -> Pad/Crop (5.0s) -> Log-Mel Spectrogram (n_mels=128, n_fft=1024, hop=256)
    -> Feature normalization.
"""

from dataclasses import dataclass, field
import io
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
import wave

import numpy as np

from src.config import AudioConfig, DEFAULT_AUDIO_CONFIG, SUPPORTED_AUDIO_FORMATS


@dataclass
class AudioMetadata:
    """Diagnostic metadata captured during audio validation and preprocessing."""

    filename: str
    file_format: str
    file_size_bytes: int
    original_sample_rate: int
    original_channels: int
    original_num_samples: int
    original_duration_sec: float
    target_sample_rate: int
    target_duration_sec: float
    duration_adjustment: str
    crop_strategy: str
    peak_amplitude_raw: float
    rms_amplitude_raw: float
    is_near_silent: bool
    loader_backend: str
    spectrogram_backend: str
    feature_normalization: str
    spectrogram_shape: Tuple[int, int]


@dataclass
class AudioWindow:
    """Single 5-second audio window preprocessed for model inference."""

    index: int
    start_sec: float
    end_sec: float
    label: str
    model_input_tensor: np.ndarray  # Shape: (1, 1, n_mels, time_frames), float32


@dataclass
class PreprocessedAudio:
    """Output bundle passed from preprocessing to the UI and all three models."""

    raw_waveform: np.ndarray
    raw_sample_rate: int
    processed_waveform: np.ndarray
    sample_rate: int
    log_mel_raw_db: np.ndarray
    log_mel_normalized: np.ndarray
    model_input_tensor: np.ndarray  # Shape: (num_windows, 1, n_mels, time_frames), float32
    metadata: AudioMetadata
    windows: List[AudioWindow] = field(default_factory=list)


MAX_AUDIO_UPLOAD_BYTES = 50 * 1024 * 1024  # 50 MB guard against oversized uploads


class AudioValidationError(ValueError):
    """Raised when an uploaded file fails format or decoding validation."""


def validate_audio_filename(filename: str) -> str:
    """Verify the file extension is in the supported audio format list."""
    if not filename or "." not in filename:
        raise AudioValidationError("Uploaded file has no extension.")
    ext = Path(filename).suffix.lstrip(".").lower()
    if ext not in SUPPORTED_AUDIO_FORMATS:
        supported = ", ".join(f".{fmt}" for fmt in SUPPORTED_AUDIO_FORMATS)
        raise AudioValidationError(
            f"Unsupported audio format '.{ext}'. Supported formats: {supported}."
        )
    return ext


def _load_wav_stdlib(audio_bytes: bytes) -> Tuple[np.ndarray, int, int]:
    """Decode PCM WAV bytes using Python's built-in wave module."""
    with wave.open(io.BytesIO(audio_bytes), "rb") as wf:
        channels = wf.getnchannels()
        sample_width = wf.getsampwidth()
        sample_rate = wf.getframerate()
        n_frames = wf.getnframes()
        raw_frames = wf.readframes(n_frames)

    if sample_width == 1:
        data = (np.frombuffer(raw_frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif sample_width == 2:
        data = np.frombuffer(raw_frames, dtype=np.int16).astype(np.float32) / 32768.0
    elif sample_width == 4:
        data = np.frombuffer(raw_frames, dtype=np.int32).astype(np.float32) / 2147483648.0
    else:
        raise AudioValidationError(
            f"Unsupported WAV bit depth ({sample_width * 8}-bit). Please use 16-bit PCM WAV or install soundfile/librosa."
        )

    if channels > 1:
        data = data.reshape(-1, channels)
    return data, int(sample_rate), int(channels)


def _load_with_pyav(audio_bytes: bytes) -> Tuple[np.ndarray, int, int]:
    """Decode compressed audio containers (e.g., .m4a, .mp3) using PyAV."""
    import av  # type: ignore

    with av.open(io.BytesIO(audio_bytes)) as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise AudioValidationError("File contains no audio stream.")
        sample_rate = int(audio_stream.rate or 22050)
        channels = int(audio_stream.channels or 1)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
        chunks = []
        for frame in container.decode(audio_stream):
            for out_frame in resampler.resample(frame):
                chunks.append(out_frame.to_ndarray().reshape(-1))
        for out_frame in resampler.resample(None):
            chunks.append(out_frame.to_ndarray().reshape(-1))

    if not chunks:
        raise AudioValidationError("Audio stream decoded zero frames.")
    waveform = np.concatenate(chunks, axis=0).astype(np.float32)
    return waveform, sample_rate, channels


def load_audio_bytes(audio_bytes: bytes, filename: str) -> Tuple[np.ndarray, int, int, str]:
    """Load audio bytes into a float32 waveform array, returning (waveform, sr, channels, backend)."""
    ext = validate_audio_filename(filename)
    if not audio_bytes:
        raise AudioValidationError("Uploaded audio file is empty (0 bytes).")
    if len(audio_bytes) > MAX_AUDIO_UPLOAD_BYTES:
        max_mb = MAX_AUDIO_UPLOAD_BYTES // (1024 * 1024)
        raise AudioValidationError(f"Audio file exceeds the {max_mb} MB size limit.")

    # Prefer soundfile -> PyAV (m4a/mp3) -> librosa -> stdlib wave
    sf_error: Optional[Exception] = None
    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32", always_2d=True)
        channels = data.shape[1]
        waveform = data[:, 0] if channels == 1 else data
        return waveform.astype(np.float32), int(sr), int(channels), "soundfile"
    except ImportError:
        pass
    except Exception as exc:
        sf_error = exc

    try:
        waveform, sr, channels = _load_with_pyav(audio_bytes)
        return waveform, sr, channels, "pyav"
    except ImportError:
        pass
    except Exception as exc:
        if sf_error is None:
            sf_error = exc

    try:
        import librosa  # type: ignore

        y, sr = librosa.load(io.BytesIO(audio_bytes), sr=None, mono=False)
        if y.ndim == 1:
            channels = 1
            waveform = y.astype(np.float32)
        else:
            channels = y.shape[0]
            waveform = y.T.astype(np.float32)  # (num_samples, channels)
        return waveform, int(sr), int(channels), "librosa"
    except ImportError:
        if ext == "wav":
            waveform, sr, channels = _load_wav_stdlib(audio_bytes)
            return waveform, sr, channels, "stdlib.wave"
        raise AudioValidationError(
            f"Cannot decode '.{ext}' without 'av', 'librosa', or 'soundfile' installed."
        )
    except Exception as exc:
        if ext == "wav":
            try:
                waveform, sr, channels = _load_wav_stdlib(audio_bytes)
                return waveform, sr, channels, "stdlib.wave"
            except Exception:
                pass
        detail = f" ({sf_error})" if sf_error is not None else ""
        raise AudioValidationError(f"Failed to decode audio file '{filename}': {exc}{detail}")


def to_mono(waveform: np.ndarray) -> np.ndarray:
    """Convert multi-channel waveform (N, C) to 1D mono float32."""
    if waveform.ndim == 1:
        return waveform.astype(np.float32)
    return np.mean(waveform, axis=-1).astype(np.float32)


def resample_waveform(waveform: np.ndarray, orig_sr: int, target_sr: int) -> np.ndarray:
    """Resample 1D mono waveform to target_sr."""
    if orig_sr == target_sr or len(waveform) == 0:
        return waveform.astype(np.float32)

    try:
        import librosa  # type: ignore

        return librosa.resample(waveform, orig_sr=orig_sr, target_sr=target_sr).astype(np.float32)
    except ImportError:
        pass

    try:
        from math import gcd
        from scipy.signal import resample_poly  # type: ignore

        divisor = gcd(orig_sr, target_sr)
        up = target_sr // divisor
        down = orig_sr // divisor
        return resample_poly(waveform, up, down).astype(np.float32)
    except ImportError:
        # Linear interpolation fallback when neither librosa nor scipy is installed
        new_len = max(1, int(round(len(waveform) * float(target_sr) / float(orig_sr))))
        x_old = np.linspace(0.0, 1.0, num=len(waveform), endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=new_len, endpoint=False)
        return np.interp(x_new, x_old, waveform).astype(np.float32)


def normalize_amplitude(waveform: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Peak-normalize waveform amplitude into [-1.0, 1.0]."""
    peak = float(np.max(np.abs(waveform))) if len(waveform) > 0 else 0.0
    if peak < eps:
        return waveform.astype(np.float32)
    return (waveform / peak).astype(np.float32)


def adjust_duration(
    waveform: np.ndarray,
    target_samples: int,
    crop_strategy: str = "center",
) -> Tuple[np.ndarray, str]:
    """Pad (zero-pad) or crop waveform to exact target_samples length."""
    current_len = len(waveform)
    if current_len == target_samples:
        return waveform.astype(np.float32), "exact"

    if current_len < target_samples:
        pad_total = target_samples - current_len
        padded = np.pad(waveform, (0, pad_total), mode="constant", constant_values=0.0)
        return padded.astype(np.float32), f"padded (+{pad_total} samples)"

    if crop_strategy == "start":
        start = 0
    else:
        start = max(0, (current_len - target_samples) // 2)
    cropped = waveform[start : start + target_samples]
    return cropped.astype(np.float32), f"cropped ({crop_strategy})"


def _hz_to_mel(hz: np.ndarray) -> np.ndarray:
    return 2595.0 * np.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: np.ndarray) -> np.ndarray:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _mel_filterbank_numpy(
    sr: int, n_fft: int, n_mels: int, fmin: float, fmax: float
) -> np.ndarray:
    """Build a Slaney-like triangular Mel filterbank matrix of shape (n_mels, 1 + n_fft // 2)."""
    n_freqs = 1 + n_fft // 2
    fft_freqs = np.linspace(0.0, sr / 2.0, n_freqs)
    mel_min = _hz_to_mel(np.array([fmin]))[0]
    mel_max = _hz_to_mel(np.array([fmax]))[0]
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)

    fb = np.zeros((n_mels, n_freqs), dtype=np.float32)
    for m in range(n_mels):
        left, center, right = hz_points[m], hz_points[m + 1], hz_points[m + 2]
        lower_slope = (fft_freqs - left) / max(center - left, 1e-8)
        upper_slope = (right - fft_freqs) / max(right - center, 1e-8)
        fb[m] = np.maximum(0.0, np.minimum(lower_slope, upper_slope))
        # Area normalization
        enorm = 2.0 / max(right - left, 1e-8)
        fb[m] *= enorm
    return fb


def _log_mel_numpy(waveform: np.ndarray, cfg: AudioConfig) -> np.ndarray:
    """Pure-NumPy fallback Log-Mel Spectrogram matching center=True STFT framing."""
    pad_len = cfg.n_fft // 2
    padded = np.pad(waveform, (pad_len, pad_len), mode="reflect")
    window = np.hanning(cfg.n_fft).astype(np.float32)

    n_frames = 1 + (len(padded) - cfg.n_fft) // cfg.hop_length
    frames = np.lib.stride_tricks.as_strided(
        padded,
        shape=(n_frames, cfg.n_fft),
        strides=(padded.strides[0] * cfg.hop_length, padded.strides[0]),
    )
    stft = np.fft.rfft(frames * window, axis=1)
    power_spec = (np.abs(stft) ** 2).T.astype(np.float32)  # (n_freqs, n_frames)

    mel_fb = _mel_filterbank_numpy(
        sr=cfg.sample_rate,
        n_fft=cfg.n_fft,
        n_mels=cfg.n_mels,
        fmin=cfg.fmin,
        fmax=cfg.fmax,
    )
    mel_spec = np.dot(mel_fb, power_spec)
    ref = max(float(np.max(mel_spec)), 1e-10)
    log_mel_db = 10.0 * np.log10(np.maximum(mel_spec, 1e-10) / ref)
    log_mel_db = np.maximum(log_mel_db, -cfg.top_db)
    return log_mel_db.astype(np.float32)


def extract_log_mel_spectrogram(
    waveform: np.ndarray, cfg: AudioConfig = DEFAULT_AUDIO_CONFIG
) -> Tuple[np.ndarray, str]:
    """Compute Log-Mel Spectrogram in dB of shape (n_mels, time_frames)."""
    try:
        import librosa  # type: ignore

        mel_spec = librosa.feature.melspectrogram(
            y=waveform,
            sr=cfg.sample_rate,
            n_fft=cfg.n_fft,
            hop_length=cfg.hop_length,
            n_mels=cfg.n_mels,
            fmin=cfg.fmin,
            fmax=cfg.fmax,
            power=2.0,
        )
        log_mel = librosa.power_to_db(mel_spec, ref=np.max, top_db=cfg.top_db)
        return log_mel.astype(np.float32), "librosa"
    except ImportError:
        return _log_mel_numpy(waveform, cfg), "numpy_fallback"


def normalize_features(
    log_mel_db: np.ndarray,
    train_mean: Optional[float] = None,
    train_std: Optional[float] = None,
    eps: float = 1e-6,
) -> Tuple[np.ndarray, str]:
    """Normalize Log-Mel features using training stats if provided, else per-clip z-score."""
    if train_mean is not None and train_std is not None:
        norm = (log_mel_db - float(train_mean)) / (float(train_std) + eps)
        mode = f"training_stats (mean={train_mean:.2f}, std={train_std:.2f})"
    else:
        mean = float(np.mean(log_mel_db))
        std = float(np.std(log_mel_db))
        norm = (log_mel_db - mean) / (std + eps)
        mode = "per_clip_zscore"
    return norm.astype(np.float32), mode


def split_into_windows(
    waveform: np.ndarray,
    sample_rate: int,
    target_samples: int,
    min_tail_sec: float = 0.5,
) -> Tuple[List[Tuple[np.ndarray, float, float]], str]:
    """Split waveform into consecutive target_samples windows, skipping tiny <0.5s tails."""
    total_samples = len(waveform)
    if total_samples <= target_samples:
        padded, adj = adjust_duration(waveform, target_samples=target_samples)
        end_sec = total_samples / float(sample_rate)
        label = "1 window (exact)" if adj == "exact" else "1 window (padded)"
        return [(padded, 0.0, end_sec)], label

    min_tail_samples = int(min_tail_sec * sample_rate)
    chunks: List[Tuple[np.ndarray, float, float]] = []
    for start in range(0, total_samples, target_samples):
        end = min(start + target_samples, total_samples)
        segment = waveform[start:end]
        if start > 0 and len(segment) < min_tail_samples:
            break
        if len(segment) < target_samples:
            segment, _ = adjust_duration(segment, target_samples=target_samples)
        chunks.append((segment.astype(np.float32), start / float(sample_rate), end / float(sample_rate)))

    label = "1 window (5.0s)" if len(chunks) == 1 else f"{len(chunks)} x 5.0s windows"
    return chunks, label


def preprocess_audio(
    audio_bytes: bytes,
    filename: str,
    cfg: AudioConfig = DEFAULT_AUDIO_CONFIG,
    crop_strategy: str = "center",
    feature_stats: Optional[Dict[str, Any]] = None,
) -> PreprocessedAudio:
    """Run the full preprocessing pipeline on uploaded audio bytes, splitting >5s into 5s windows."""
    ext = validate_audio_filename(filename)
    raw_waveform, orig_sr, orig_channels, loader_backend = load_audio_bytes(audio_bytes, filename)

    mono_raw = to_mono(raw_waveform)
    orig_num_samples = int(len(mono_raw))
    if orig_num_samples == 0 or orig_sr <= 0:
        raise AudioValidationError("Audio contains zero samples or invalid sample rate.")
    if not np.all(np.isfinite(mono_raw)):
        raise AudioValidationError("Audio contains invalid (NaN or Inf) sample values.")

    orig_duration = float(orig_num_samples) / float(orig_sr)
    peak_raw = float(np.max(np.abs(mono_raw)))
    rms_raw = float(np.sqrt(np.mean(mono_raw ** 2)))
    is_near_silent = peak_raw < 1e-4

    resampled = resample_waveform(mono_raw, orig_sr=orig_sr, target_sr=cfg.sample_rate)
    normalized_wave = normalize_amplitude(resampled)
    raw_windows, duration_adj = split_into_windows(
        normalized_wave,
        sample_rate=cfg.sample_rate,
        target_samples=cfg.target_num_samples,
    )

    train_mean = feature_stats.get("mean") if feature_stats else None
    train_std = feature_stats.get("std") if feature_stats else None

    windows: List[AudioWindow] = []
    first_mel_db: Optional[np.ndarray] = None
    first_mel_norm: Optional[np.ndarray] = None
    spec_backend = "librosa"
    norm_mode = "per_clip_zscore"

    for idx, (chunk_wave, start_sec, end_sec) in enumerate(raw_windows):
        mel_db, spec_backend = extract_log_mel_spectrogram(chunk_wave, cfg=cfg)
        mel_norm, norm_mode = normalize_features(
            mel_db, train_mean=train_mean, train_std=train_std
        )
        if first_mel_db is None:
            first_mel_db = mel_db
            first_mel_norm = mel_norm
        tensor = mel_norm[np.newaxis, np.newaxis, :, :].astype(np.float32)
        windows.append(
            AudioWindow(
                index=idx,
                start_sec=start_sec,
                end_sec=end_sec,
                label=f"{start_sec:.1f}s - {end_sec:.1f}s",
                model_input_tensor=tensor,
            )
        )

    assert first_mel_db is not None and first_mel_norm is not None
    batched_input = np.concatenate([w.model_input_tensor for w in windows], axis=0)
    first_wave = raw_windows[0][0]

    metadata = AudioMetadata(
        filename=filename,
        file_format=ext.upper(),
        file_size_bytes=len(audio_bytes),
        original_sample_rate=orig_sr,
        original_channels=orig_channels,
        original_num_samples=orig_num_samples,
        original_duration_sec=orig_duration,
        target_sample_rate=cfg.sample_rate,
        target_duration_sec=cfg.duration_sec,
        duration_adjustment=duration_adj,
        crop_strategy=crop_strategy,
        peak_amplitude_raw=peak_raw,
        rms_amplitude_raw=rms_raw,
        is_near_silent=is_near_silent,
        loader_backend=loader_backend,
        spectrogram_backend=spec_backend,
        feature_normalization=norm_mode,
        spectrogram_shape=(int(first_mel_db.shape[0]), int(first_mel_db.shape[1])),
    )

    return PreprocessedAudio(
        raw_waveform=mono_raw,
        raw_sample_rate=orig_sr,
        processed_waveform=first_wave,
        sample_rate=cfg.sample_rate,
        log_mel_raw_db=first_mel_db,
        log_mel_normalized=first_mel_norm,
        model_input_tensor=batched_input,
        metadata=metadata,
        windows=windows,
    )
