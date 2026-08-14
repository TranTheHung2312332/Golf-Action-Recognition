from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from torchvision.models import resnet18


class SimCCPose20(nn.Module):
    """ResNet-18 SimCC model used by the pose v1.2 checkpoint."""

    def __init__(
        self,
        num_keypoints: int = 20,
        input_width: int = 288,
        input_height: int = 384,
        split_ratio: int = 2,
    ) -> None:
        super().__init__()
        base = resnet18(weights=None)
        self.backbone = nn.Sequential(*list(base.children())[:-2])
        self.kpt_conv = nn.Conv2d(512, num_keypoints, 1)
        token_count = (input_height // 32) * (input_width // 32)
        self.token_proj = nn.Sequential(
            nn.Linear(token_count, 256), nn.LayerNorm(256), nn.GELU()
        )
        layer = nn.TransformerEncoderLayer(
            256, 4, 512, dropout=0.0, activation="gelu", batch_first=True
        )
        self.mixer = nn.TransformerEncoder(layer, 2)
        self.x_head = nn.Linear(256, input_width * split_ratio)
        self.y_head = nn.Linear(256, input_height * split_ratio)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.kpt_conv(self.backbone(x)).flatten(2)
        tokens = self.mixer(self.token_proj(tokens))
        return self.x_head(tokens), self.y_head(tokens)


class LSTMAttentionClassifier(nn.Module):
    def __init__(
        self,
        input_dim: int = 60,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_classes: int = 2,
        num_heads: int = 4,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 128), nn.ReLU(inplace=True), nn.Dropout(dropout)
        )
        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        output_dim = hidden_dim * 2
        self.attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.classifier = nn.Sequential(
            nn.Linear(output_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout + 0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.input_proj(x)
        x, _ = self.lstm(x)
        x, _ = self.attention(x, x, x, need_weights=False)
        return self.classifier(x.mean(dim=1))


class StrokeMIL(nn.Module):
    def __init__(
        self,
        input_dim: int = 105,
        projection_dim: int = 128,
        hidden_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.3,
        mil_temperature: float = 0.5,
    ) -> None:
        super().__init__()
        self.mil_temperature = mil_temperature
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, projection_dim), nn.ReLU(inplace=True), nn.Dropout(dropout)
        )
        self.lstm = nn.LSTM(
            input_size=projection_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        output_dim = hidden_dim * 2
        self.attention = nn.MultiheadAttention(
            embed_dim=output_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        self.temporal_score = nn.Sequential(nn.Linear(output_dim, 128), nn.Tanh(), nn.Linear(128, 1))
        self.window_classifier = nn.Sequential(
            nn.Linear(output_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout + 0.1),
            nn.Linear(128, 1),
        )

    def encode_windows(self, windows: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        projected = self.input_proj(windows)
        lengths = frame_mask.sum(dim=1).clamp_min(1).cpu()
        packed = pack_padded_sequence(projected, lengths, batch_first=True, enforce_sorted=False)
        packed_output, _ = self.lstm(packed)
        output, _ = pad_packed_sequence(
            packed_output, batch_first=True, total_length=windows.size(1)
        )
        attended, _ = self.attention(
            output, output, output, key_padding_mask=~frame_mask, need_weights=False
        )
        temporal_logits = self.temporal_score(attended).squeeze(-1)
        temporal_logits = temporal_logits.masked_fill(
            ~frame_mask, torch.finfo(temporal_logits.dtype).min
        )
        weights = torch.softmax(temporal_logits, dim=1)
        pooled = torch.sum(attended * weights.unsqueeze(-1), dim=1)
        return self.window_classifier(pooled).squeeze(-1)

    def forward(
        self, x: torch.Tensor, frame_mask: torch.Tensor, window_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, max_windows, _, _ = x.shape
        valid_logits = self.encode_windows(x[window_mask], frame_mask[window_mask]).float()
        window_logits = torch.full(
            (batch_size, max_windows), -1e4, device=x.device, dtype=torch.float32
        )
        window_logits[window_mask] = valid_logits
        mil_weights = torch.softmax(window_logits / self.mil_temperature, dim=1)
        return torch.sum(mil_weights * window_logits, dim=1), window_logits
