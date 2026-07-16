class LSTMAttentionClassifier(nn.Module):
    """
    BiLSTM + Multi-head Self-Attention for sequence classification.

    Input:  (B, T, V*C) = (B, 64, 60) with V=20 keypoints, C=3 channels
    Output: (B, num_classes)
    """

    def __init__(
        self,
        input_dim=NUM_KEYPOINTS * NUM_CHANNELS,  # 60
        hidden_dim=LSTM_HIDDEN,                    # 256
        num_layers=LSTM_LAYERS,                    # 2
        num_classes=NUM_CLASSES,
        num_heads=LSTM_ATTN_HEADS,                 # 4
        dropout=LSTM_DROPOUT,
    ):
        super().__init__()
        self.input_proj = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )

        self.lstm = nn.LSTM(
            input_size=128,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )

        lstm_out_dim = hidden_dim * 2  # bidirectional
        self.attention = nn.MultiheadAttention(
            embed_dim=lstm_out_dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )

        self.classifier = nn.Sequential(
            nn.Linear(lstm_out_dim, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout + 0.2),
            nn.Linear(128, num_classes),
        )

        self._init_weights()

    def _init_weights(self):
        for name, param in self.named_parameters():
            if 'weight' in name and param.dim() >= 2:
                nn.init.xavier_uniform_(param)
            elif 'bias' in name:
                nn.init.zeros_(param)

    def forward(self, x):
        """
        Args:
            x: (B, T, V*C) tensor
        Returns:
            logits: (B, num_classes)
        """
        B, T, _ = x.shape

        # Input projection
        x = self.input_proj(x)  # (B, T, 128)

        # BiLSTM
        x, _ = self.lstm(x)  # (B, T, 512)

        # Multi-head Self-Attention
        x, _ = self.attention(x, x, x)  # (B, T, 512)

        # Global Average Pooling
        x = x.mean(dim=1)  # (B, 512)

        # Classifier
        logits = self.classifier(x)  # (B, num_classes)
        return logits


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
