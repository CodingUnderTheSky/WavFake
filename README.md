# AI-Generated Speech Detection — Comparative Model Analyzer

Streamlit web application for side-by-side comparison of three PyTorch deep learning architectures (**Baseline Simple CNN**, **Model 1 ResNet18**, and **Model 2 CNN-BiGRU**) on uploaded speech audio using Log-Mel Spectrograms (`REAL = 0`, `FAKE = 1`).

---

## Project Structure

```text
Voice Analyzer/
├── app.py                        # Streamlit entry point (3-model side-by-side UI)
├── requirements.txt              # Python dependencies (Python 3.9+ recommended)
├── checkpoints/                  # Drop trained Kaggle .pt/.pth checkpoints here
│   ├── simple_cnn_best.pt
│   ├── resnet18_best.pt
│   └── cnn_bigru_best.pt
├── experiments/                  # Optional Kaggle evaluation JSON for Benchmarks tab
├── sample_audio/                 # Place sample_real.wav / sample_fake.wav & test clips here
├── src/
│   ├── config.py                 # AudioConfig, ModelSpec registry, class labels
│   ├── audio/
│   │   └── preprocessing.py      # Validation, mono/16kHz/5s norm, Log-Mel extraction
│   ├── models/
│   │   ├── architectures.py      # SimpleCNN, ResNet18Audio, CNNBiGRU PyTorch definitions
│   │   └── inference.py          # Checkpoint loader & 3-model inference runner
│   └── utils/
│       ├── experiments.py        # Loader for experiments/benchmark_results.json
│       └── plotting.py           # Waveform, Log-Mel Spectrogram, probability & CM plots
└── tests/
    └── test_pipeline.py          # Unit tests for preprocessing, loading & plotting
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

Place all three trained `.pt` checkpoints inside `checkpoints/` before running inference (the app reports missing checkpoints if any are absent). Optionally place `sample_real.wav` and `sample_fake.wav` inside `sample_audio/` to enable the **Try Real Sample** and **Try AI-Fake Sample** one-click buttons.

---

## Dropping In Trained Models from Kaggle

Give this contract to the teammate training the models on Kaggle so their exported weights plug straight into the app:

### 1. Exact Input & Label Contract
- **Sample Rate:** `16,000 Hz`, Mono
- **Duration:** `5.0 seconds` (`80,000` samples, zero-padded or cropped)
- **Log-Mel Parameters:** `n_fft=1024`, `hop_length=256`, `n_mels=128`, `fmin=0.0`, `fmax=8000.0`, `top_db=80.0`
- **Tensor Shape:** `(batch_size, 1, 128, 313)` (`float32`)
- **Output Logits:** `(batch_size, 2)` where **index `0` = `REAL`** (LJSpeech) and **index `1` = `FAKE`** (WaveFake)

### 2. Recommended Export Option A — TorchScript (Easiest, architecture-independent)
If your teammate tweaks layer counts or channel sizes on Kaggle, TorchScript loads directly without needing to edit `src/models/architectures.py`:

```python
model.eval()
example_input = torch.randn(1, 1, 128, 313)
traced = torch.jit.trace(model.cpu(), example_input)
traced.save("simple_cnn_best.pt")  # repeat for resnet18_best.pt and cnn_bigru_best.pt
```

### 3. Export Option B — Standard `state_dict` Checkpoint
If your teammate saves `state_dict`:

```python
torch.save(
    {
        "model_state_dict": model.state_dict(),
        "feature_stats": {"mean": float(train_mean), "std": float(train_std)},  # optional
    },
    "simple_cnn_best.pt",
)
```

Make sure the class definitions in `src/models/architectures.py` (`SimpleCNN`, `ResNet18Audio`, `CNNBiGRU`) match the exact layer names and sizes used during Kaggle training.

### 4. Drop-in File Names
Place the three exported files in `checkpoints/`:
- `checkpoints/simple_cnn_best.pt`
- `checkpoints/resnet18_best.pt`
- `checkpoints/cnn_bigru_best.pt`

### 5. Optional Kaggle Benchmark Metrics
To populate the **Model Benchmarks & Research Context** tab with real test metrics (Accuracy, Precision, Recall, F1-score, Confusion Matrices, Training Time, Parameters), export a JSON file to `experiments/benchmark_results.json` matching the schema shown inside that tab.
