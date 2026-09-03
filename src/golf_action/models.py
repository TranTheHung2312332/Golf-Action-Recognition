from __future__ import annotations

import torch
import torch.nn.functional as F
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


class ResidualTemporalBlock(nn.Module):
    """Masked residual dilated TCN block used by the gate v1.4 checkpoint."""

    def __init__(self, dim: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Conv1d(
            dim,
            dim,
            kernel_size=3,
            dilation=dilation,
            padding=dilation,
        )
        self.pointwise = nn.Conv1d(dim, dim, kernel_size=1)
        self.dropout = nn.Dropout(dropout)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, frame_mask: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.conv(x.transpose(1, 2))
        y = F.gelu(y)
        y = self.dropout(y)
        y = self.pointwise(y).transpose(1, 2)
        y = self.dropout(y)
        y = self.norm(residual + y)
        return y * frame_mask.unsqueeze(-1).to(y.dtype)


class TCNTransformerMIL(nn.Module):
    """TCN + Transformer MIL stroke gate from Baseline 3.2c / gate v1.4."""

    def __init__(
        self,
        input_dim: int = 105,
        d_model: int = 192,
        tcn_dilations: tuple[int, ...] = (1, 2, 4),
        tcn_dropout: float = 0.15,
        transformer_layers: int = 2,
        transformer_heads: int = 6,
        transformer_ffn: int = 384,
        transformer_dropout: float = 0.15,
        pool_hidden: int = 96,
        window_length: int = 64,
        mil_temperature: float = 0.8,
    ) -> None:
        super().__init__()
        self.mil_temperature = float(mil_temperature)
        self.window_length = int(window_length)
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, d_model), nn.GELU(), nn.LayerNorm(d_model)
        )
        self.tcn = nn.ModuleList(
            ResidualTemporalBlock(d_model, int(dilation), tcn_dropout)
            for dilation in tcn_dilations
        )
        self.position = nn.Parameter(torch.zeros(1, window_length, d_model))
        nn.init.trunc_normal_(self.position, std=0.02)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=transformer_heads,
            dim_feedforward=transformer_ffn,
            dropout=transformer_dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer,
            num_layers=transformer_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False,
        )
        self.temporal_score = nn.Sequential(
            nn.Linear(d_model, pool_hidden), nn.Tanh(), nn.Linear(pool_hidden, 1)
        )
        self.window_classifier = nn.Sequential(
            nn.Linear(d_model, pool_hidden),
            nn.GELU(),
            nn.Dropout(transformer_dropout),
            nn.Linear(pool_hidden, 1),
        )

    def encode_windows(
        self, windows: torch.Tensor, frame_mask: torch.Tensor
    ) -> torch.Tensor:
        mask_f = frame_mask.unsqueeze(-1).to(windows.dtype)
        x = self.input_proj(windows) * mask_f
        for block in self.tcn:
            x = block(x, frame_mask)
        x = (x + self.position[:, : x.size(1)]) * mask_f
        x = self.transformer(x, src_key_padding_mask=~frame_mask)
        x = x * mask_f
        temporal_logits = self.temporal_score(x).squeeze(-1)
        temporal_logits = temporal_logits.masked_fill(
            ~frame_mask, torch.finfo(temporal_logits.dtype).min
        )
        temporal_weights = torch.softmax(temporal_logits.float(), dim=1).to(x.dtype)
        pooled = torch.sum(x * temporal_weights.unsqueeze(-1), dim=1)
        return self.window_classifier(pooled).squeeze(-1)

    def forward(
        self, x: torch.Tensor, frame_mask: torch.Tensor, window_mask: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size, max_windows = x.shape[:2]
        valid_logits = self.encode_windows(
            x[window_mask], frame_mask[window_mask]
        ).float()
        window_logits = torch.full(
            (batch_size, max_windows), -1e4, dtype=torch.float32, device=x.device
        )
        window_logits[window_mask] = valid_logits
        mil_weights = torch.softmax(window_logits / self.mil_temperature, dim=1)
        track_logits = torch.sum(mil_weights * window_logits, dim=1)
        return track_logits, window_logits
