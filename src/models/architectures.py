"""PyTorch model architectures matching Project Guide Section D.

Input contract for all models:
    Tensor shape: (batch_size, 1, 128, time_frames)  # Log-Mel Spectrogram
Output contract for all models:
    Logits shape: (batch_size, 2)  # Class 0 = REAL, Class 1 = FAKE

Note: If your teammate exports TorchScript models (torch.jit.save) from Kaggle,
the inference loader can load them directly even if internal layer dimensions differ.
If they export state_dict (.pt/.pth), update these classes to match their exact layers.
"""

from typing import Dict, Type

try:
    import torch
    import torch.nn as nn

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - handled gracefully in skeleton mode
    torch = None  # type: ignore
    nn = None  # type: ignore
    TORCH_AVAILABLE = False


if TORCH_AVAILABLE:

    class SimpleCNN(nn.Module):
        """Baseline — Simple CNN for 1-channel Log-Mel Spectrogram classification."""

        def __init__(self, num_classes: int = 2, dropout: float = 0.3) -> None:
            super().__init__()
            self.features = nn.Sequential(
                nn.Sequential(
                    nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                ),
                nn.Sequential(
                    nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                ),
                nn.Sequential(
                    nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                ),
                nn.AdaptiveAvgPool2d((1, 1)),
            )
            self.classifier = nn.Sequential(
                nn.Flatten(),
                nn.Linear(128, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x = self.features(x)
            return self.classifier(x)

    class _ResidualBasicBlock(nn.Module):
        """Standard torchvision-compatible ResNet BasicBlock."""

        expansion = 1

        def __init__(
            self,
            in_planes: int,
            planes: int,
            stride: int = 1,
        ) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(
                in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
            )
            self.bn1 = nn.BatchNorm2d(planes)
            self.relu = nn.ReLU(inplace=True)
            self.conv2 = nn.Conv2d(
                planes, planes, kernel_size=3, stride=1, padding=1, bias=False
            )
            self.bn2 = nn.BatchNorm2d(planes)

            self.downsample = None
            if stride != 1 or in_planes != planes:
                self.downsample = nn.Sequential(
                    nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False),
                    nn.BatchNorm2d(planes),
                )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            identity = x
            out = self.relu(self.bn1(self.conv1(x)))
            out = self.bn2(self.conv2(out))
            if self.downsample is not None:
                identity = self.downsample(x)
            out = out + identity
            return self.relu(out)

    class ResNet18Audio(nn.Module):
        """Model 1 — ResNet18 adapted for 1-channel Log-Mel Spectrogram input."""

        def __init__(self, num_classes: int = 2) -> None:
            super().__init__()
            self.in_planes = 64
            self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
            self.bn1 = nn.BatchNorm2d(64)
            self.relu = nn.ReLU(inplace=True)
            self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
            self.layer1 = self._make_layer(64, num_blocks=2, stride=1)
            self.layer2 = self._make_layer(128, num_blocks=2, stride=2)
            self.layer3 = self._make_layer(256, num_blocks=2, stride=2)
            self.layer4 = self._make_layer(512, num_blocks=2, stride=2)
            self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
            self.fc = nn.Linear(512, num_classes)

        def _make_layer(self, planes: int, num_blocks: int, stride: int) -> nn.Sequential:
            strides = [stride] + [1] * (num_blocks - 1)
            layers = []
            for s in strides:
                layers.append(_ResidualBasicBlock(self.in_planes, planes, stride=s))
                self.in_planes = planes
            return nn.Sequential(*layers)

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            x = self.maxpool(self.relu(self.bn1(self.conv1(x))))
            x = self.layer1(x)
            x = self.layer2(x)
            x = self.layer3(x)
            x = self.layer4(x)
            x = self.avgpool(x)
            x = torch.flatten(x, 1)
            return self.fc(x)

    class CNNBiGRU(nn.Module):
        """Model 2 — CNN-BiGRU combining 2D CNN, linear projection, and Bidirectional GRU."""

        def __init__(
            self,
            num_classes: int = 2,
            n_mels: int = 128,
            gru_hidden_size: int = 128,
            gru_layers: int = 1,
            proj_dim: int = 256,
            dropout: float = 0.3,
        ) -> None:
            super().__init__()
            self.cnn = nn.Sequential(
                nn.Sequential(
                    nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(32),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                ),
                nn.Sequential(
                    nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(64),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                ),
                nn.Sequential(
                    nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
                    nn.BatchNorm2d(128),
                    nn.ReLU(inplace=True),
                    nn.MaxPool2d(kernel_size=2, stride=2),
                ),
            )
            cnn_out_dim = 128 * (n_mels // 8)
            self.proj = nn.Sequential(
                nn.Linear(cnn_out_dim, proj_dim),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            )
            self.gru = nn.GRU(
                input_size=proj_dim,
                hidden_size=gru_hidden_size,
                num_layers=gru_layers,
                batch_first=True,
                bidirectional=True,
                dropout=dropout if gru_layers > 1 else 0.0,
            )
            self.classifier = nn.Sequential(
                nn.Linear(gru_hidden_size * 4, 64),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
                nn.Linear(64, num_classes),
            )

        def forward(self, x: "torch.Tensor") -> "torch.Tensor":
            # x: (B, 1, F, T) -> (B, 128, F/8, T')
            feat = self.cnn(x)
            feat = feat.permute(0, 3, 1, 2).flatten(2)  # (B, T', 128 * F/8)
            proj_feat = self.proj(feat)  # (B, T', 256)
            seq_out, _ = self.gru(proj_feat)  # (B, T', 256)
            mean_pool = torch.mean(seq_out, dim=1)
            max_pool = torch.max(seq_out, dim=1).values
            pooled = torch.cat([mean_pool, max_pool], dim=1)  # (B, 512)
            return self.classifier(pooled)

    MODEL_CLASS_REGISTRY: Dict[str, Type[nn.Module]] = {
        "simple_cnn": SimpleCNN,
        "resnet18": ResNet18Audio,
        "cnn_bigru": CNNBiGRU,
    }
else:
    MODEL_CLASS_REGISTRY = {}


def build_model(model_key: str) -> "nn.Module":
    """Instantiate a model architecture by registry key."""
    if not TORCH_AVAILABLE:
        raise RuntimeError("PyTorch is not installed in the current Python environment.")
    if model_key not in MODEL_CLASS_REGISTRY:
        raise KeyError(f"Unknown model key '{model_key}'. Expected one of: {list(MODEL_CLASS_REGISTRY)}")
    return MODEL_CLASS_REGISTRY[model_key]()


def count_parameters(model: "nn.Module") -> int:
    """Return total trainable + non-trainable parameter count."""
    return sum(p.numel() for p in model.parameters())
