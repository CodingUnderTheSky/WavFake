"""Unit and headless smoke tests for preprocessing, PyTorch drop-in loading, plotting, and app helpers."""

import io
import os
from pathlib import Path
import tempfile
import unittest
import wave

os.environ.setdefault("MPLBACKEND", "Agg")

import matplotlib.pyplot as plt
import numpy as np

from src.audio.preprocessing import (
    MAX_AUDIO_UPLOAD_BYTES,
    AudioValidationError,
    preprocess_audio,
)
from src.config import DEFAULT_AUDIO_CONFIG, MODEL_SPECS
from src.models.architectures import TORCH_AVAILABLE, build_model
from src.models.inference import load_all_models, run_all_models_inference
from src.utils.experiments import load_benchmark_results, load_per_model_experiments
from src.utils.plotting import (
    plot_confusion_matrix,
    plot_log_mel_spectrogram,
    plot_probability_comparison,
    plot_waveform,
)


def _make_wav_bytes(duration_sec: float = 2.0, sr: int = 22050, channels: int = 1) -> bytes:
    num_frames = int(duration_sec * sr)
    t = np.linspace(0.0, duration_sec, num_frames, endpoint=False)
    mono = (0.4 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype(np.int16)
    if channels == 2:
        stereo = np.stack([mono, mono], axis=1).reshape(-1)
        payload = stereo.tobytes()
    else:
        payload = mono.tobytes()

    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(payload)
    return buf.getvalue()


class TestVoiceAnalyzerPipeline(unittest.TestCase):
    def test_audio_preprocessing_and_shape(self) -> None:
        wav_bytes = _make_wav_bytes(duration_sec=2.0, sr=16000, channels=2)
        result = preprocess_audio(wav_bytes, "LJ001-0001.wav", cfg=DEFAULT_AUDIO_CONFIG)

        self.assertEqual(result.sample_rate, DEFAULT_AUDIO_CONFIG.sample_rate)
        self.assertEqual(len(result.processed_waveform), DEFAULT_AUDIO_CONFIG.target_num_samples)
        self.assertEqual(result.metadata.original_channels, 2)
        self.assertEqual(result.metadata.original_sample_rate, 16000)
        self.assertEqual(
            result.model_input_tensor.shape,
            (1, 1, DEFAULT_AUDIO_CONFIG.n_mels, DEFAULT_AUDIO_CONFIG.expected_time_frames),
        )

    def test_invalid_extension_raises(self) -> None:
        with self.assertRaises(AudioValidationError):
            preprocess_audio(b"not-audio", "malware.exe")

    def test_oversized_audio_and_invalid_cm_raise(self) -> None:
        oversized = b"\x00" * (MAX_AUDIO_UPLOAD_BYTES + 1)
        with self.assertRaises(AudioValidationError):
            preprocess_audio(oversized, "too_big.wav")
        with self.assertRaises(ValueError):
            plot_confusion_matrix([[1, 2, 3]])

    def test_skeleton_three_model_comparison_and_plotting(self) -> None:
        wav_bytes = _make_wav_bytes(duration_sec=6.0, sr=16000, channels=1)
        preprocessed = preprocess_audio(wav_bytes, "test_6s.wav", cfg=DEFAULT_AUDIO_CONFIG)

        with tempfile.TemporaryDirectory() as tmpdir:
            missing_paths = {
                spec.key: Path(tmpdir) / f"missing_{spec.checkpoint_filename}"
                for spec in MODEL_SPECS
            }
            handles = load_all_models(custom_paths=missing_paths)
        self.assertEqual(len(handles), len(MODEL_SPECS))

        summary = run_all_models_inference(handles, preprocessed, simulate_disagreement=True)
        self.assertEqual(len(summary.results), 3)
        for res in summary.results:
            self.assertIn(res.predicted_class, ("REAL", "FAKE"))
            self.assertAlmostEqual(res.prob_real + res.prob_fake, 1.0, places=5)
            self.assertTrue(res.is_skeleton)

        figs = [
            plot_waveform(preprocessed.processed_waveform, preprocessed.sample_rate),
            plot_log_mel_spectrogram(
                preprocessed.log_mel_raw_db,
                preprocessed.sample_rate,
                DEFAULT_AUDIO_CONFIG.hop_length,
            ),
            plot_probability_comparison(summary.results),
            plot_confusion_matrix([[45, 5], [3, 47]]),
        ]
        for fig in figs:
            self.assertIsNotNone(fig)
            plt.close(fig)

    @unittest.skipUnless(TORCH_AVAILABLE, "PyTorch required for checkpoint round-trip test.")
    def test_dropin_pytorch_checkpoint_and_torchscript_loading(self) -> None:
        import torch

        wav_bytes = _make_wav_bytes(duration_sec=3.0, sr=16000, channels=1)
        preprocessed = preprocess_audio(wav_bytes, "sample.wav", cfg=DEFAULT_AUDIO_CONFIG)

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            custom_paths = {}

            # Test state_dict + feature_stats for simple_cnn and cnn_bigru, and TorchScript for resnet18
            for spec in MODEL_SPECS:
                model = build_model(spec.key).eval()
                ckpt_file = tmp_path / spec.checkpoint_filename
                if spec.key == "resnet18":
                    traced = torch.jit.trace(
                        model,
                        torch.randn(
                            1,
                            1,
                            DEFAULT_AUDIO_CONFIG.n_mels,
                            DEFAULT_AUDIO_CONFIG.expected_time_frames,
                        ),
                    )
                    traced.save(str(ckpt_file))
                else:
                    torch.save(
                        {
                            "model_state_dict": model.state_dict(),
                            "feature_stats": {"mean": -30.0, "std": 15.0},
                        },
                        str(ckpt_file),
                    )
                custom_paths[spec.key] = ckpt_file

            handles = load_all_models(custom_paths=custom_paths)
            for spec in MODEL_SPECS:
                self.assertTrue(handles[spec.key].is_loaded, msg=handles[spec.key].status_message)
                self.assertFalse(handles[spec.key].is_skeleton)

            summary = run_all_models_inference(handles, preprocessed)
            self.assertFalse(summary.any_skeleton)
            self.assertEqual(len(summary.results), 3)
            for res in summary.results:
                self.assertAlmostEqual(res.prob_real + res.prob_fake, 1.0, places=5)
                self.assertGreater(res.num_parameters or 0, 0)
                self.assertGreater(res.model_size_mb or 0.0, 0.0)

    def test_app_helpers_and_benchmark_missing(self) -> None:
        import app

        raw_wav = _make_wav_bytes(duration_sec=1.5, sr=16000, channels=1)
        preprocessed = preprocess_audio(raw_wav, "synthetic_test_tone.wav", cfg=DEFAULT_AUDIO_CONFIG)
        self.assertEqual(preprocessed.metadata.file_format, "WAV")
        self.assertEqual(app._format_params(11171266), "11.17M (11,171,266)")
        self.assertIsNone(load_benchmark_results(Path("nonexistent_benchmark.json")))
        self.assertIsNone(load_per_model_experiments(Path("nonexistent_experiments_dir")))

        with tempfile.TemporaryDirectory() as tmpdir:
            sdir = Path(tmpdir)
            (sdir / "notes.txt").write_text("ignore")
            (sdir / "lj_real_01.wav").write_bytes(raw_wav)
            (sdir / "sample_real.wav").write_bytes(raw_wav)
            (sdir / "wavefake_clip.mp3").write_bytes(b"dummy")

            self.assertEqual(len(app._list_sample_audio_files(sdir)), 3)
            self.assertEqual(app._find_sample_file("real", sdir).name, "sample_real.wav")
            self.assertEqual(app._find_sample_file("fake", sdir).name, "wavefake_clip.mp3")
            self.assertIsNone(app._find_sample_file("other", sdir))


if __name__ == "__main__":
    unittest.main()
