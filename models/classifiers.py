"""Classification heads for multi-label cardiac disease diagnosis."""

import torch
import torch.nn as nn


class ClassificationHead(nn.Module):
    """Original two-layer classification head.

    Keeps the exact layer naming of earlier checkpoints so that old
    `final_ecg_model_*.pt` files can still be loaded for evaluation.
    """

    def __init__(self, input_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.classifier = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)


class DeeperClassificationHead(nn.Module):
    """Deeper classification head with batch normalization.

    Use this for Stage 3 v2 experiments when training from scratch (or from
    alignment weights). The extra non-linearity and normalization usually help
    imbalanced multi-label classification.

    Args:
        input_dim: Dimension of encoder features.
        num_classes: Number of disease classes.
        dropout: Dropout probability applied after each hidden layer.
        hidden_dims: List of hidden layer widths. Default [512, 256].
    """

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        dropout: float = 0.3,
        hidden_dims=None,
    ):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [512, 256]

        layers = []
        prev_dim = input_dim
        for h in hidden_dims:
            layers.extend(
                [
                    nn.Linear(prev_dim, h),
                    nn.BatchNorm1d(h),
                    nn.ReLU(inplace=True),
                    nn.Dropout(dropout),
                ]
            )
            prev_dim = h
        layers.append(nn.Linear(prev_dim, num_classes))
        self.classifier = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(x)
