# AI-Generated Speech Detection — Comparative Model Analyzer

Streamlit web application for side-by-side comparison of three PyTorch deep learning architectures (**Simple CNN**, **ResNet18**, and **CNN-BiGRU**) on uploaded, recorded, or sample speech audio using Log-Mel Spectrograms (`REAL = 0`, `FAKE = 1`).

### Key Features
- **Multiple Input Sources:** Upload audio (`.wav`, `.flac`, `.mp3`, `.ogg`, `.m4a`), record directly via microphone, or test with one-click sample buttons from `sample_audio/`.
- **Audio Playback & Download:** Play back and download processed/recorded audio clips.
- **5-Second Windowing for Long Audio:** Clips longer than `5.0 s` are split into consecutive 5-second windows, evaluated individually, and averaged into overall `REAL`/`FAKE` probabilities—with a **5-Second Interval Breakdown** dropdown on each model card showing per-window prediction, confidence, and inference time.

---

## Project Structure

```text
Voice Analyzer/
├── app.py                        # Streamlit entry point (3-model side-by-side UI)
├── .streamlit/
│   └── config.toml               # Streamlit server config (50 MB max upload size)
├── requirements.txt              # Python dependencies (Python 3.9+ recommended)
├── checkpoints/                  # .pt/.pth checkpoints here
│   ├── simple_cnn_best.pt
│   ├── resnet18_best.pt
│   └── cnn_bigru_best.pt
├── experiments/                  # Training configs & evaluation metrics JSONs
├── sample_audio/                 # sample_real.* / sample_fake.* & test clips here
├── src/
│   ├── config.py                 # AudioConfig, ModelSpec registry, class labels
│   ├── audio/
│   │   └── preprocessing.py      # Validation, mono/22.05kHz/5s windowing, Log-Mel extraction
│   ├── models/
│   │   ├── architectures.py      # SimpleCNN, ResNet18Audio, CNNBiGRU PyTorch definitions
│   │   └── inference.py          # Checkpoint loader & 3-model windowed inference runner
│   └── utils/
│       └── experiments.py        # Loader for experiments/ JSON files
└── tests/
    └── test_pipeline.py          # Unit tests for preprocessing, windowing & loading
```

---

## Quickstart (Local Setup)

> **Note:** Use **Python 3.9 – 3.12** (Python 3.7 does not support modern `streamlit` or `torch` wheels).

1. Create and activate a virtual environment:
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. Install dependencies:
   ```powershell
   pip install -r requirements.txt
   ```
3. Run the Streamlit app:
   ```powershell
   streamlit run app.py
   ```

---

### Training Configs & Metrics
Per-model training configurations and evaluation metrics (`cnn_config.json`, `cnn_metrics.json`, `resnet_config.json`, `resnet_metrics.json`, `bigru_config.json`, `bigru_metrics.json`) are stored in `experiments/`.
