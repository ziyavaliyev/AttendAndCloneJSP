import torch
import torch.nn as nn
import math

def sinusoidal_positional_encoding(max_len: int, hidden_dim: int) -> torch.Tensor:
    pe = torch.zeros(max_len, hidden_dim)
    position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, hidden_dim, 2, dtype=torch.float32)
        * (-math.log(10000.0) / hidden_dim))
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe.unsqueeze(0)

class JSPTransformerPolicy(nn.Module):
    def __init__(
        self,
        token_dim: int = 16,
        hidden_dim: int = 128,
        n_heads: int = 4,
        n_layers: int = 3,
        dropout: float = 0.1,
        n_tokens: int = 100,
        pos_encoding: str = "sinusoidal",
        max_tokens: int = 2000,
    ):
        super().__init__()

        self.input_proj = nn.Linear(token_dim, hidden_dim)

        self.pos_encoding = pos_encoding
        self.max_tokens = max_tokens

        if pos_encoding == "learned":
            self.pos_embedding = nn.Parameter(torch.zeros(1, n_tokens, hidden_dim))
            nn.init.normal_(self.pos_embedding, std=0.02)

        elif pos_encoding == "sinusoidal":
            self.register_buffer(
                "pos_embedding",
                sinusoidal_positional_encoding(max_tokens, hidden_dim),
                persistent=False,
            )

        else:
            raise ValueError(f"Unknown pos_encoding: {pos_encoding}")

        layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=4 * hidden_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            #norm_first=True,#NEW
        )

        self.encoder = nn.TransformerEncoder(layer, num_layers=n_layers)

        self.actor_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, tokens: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        tokens: [B, T, token_dim]
        mask:   [B, T], True means valid action

        returns logits: [B, T]
        """
        z = self.input_proj(tokens)
        if z.size(1) > self.pos_embedding.size(1):
            raise ValueError(
                f"Sequence length {z.size(1)} exceeds positional encoding length "
                f"{self.pos_embedding.size(1)}"
            )
        z = z + self.pos_embedding[:, : z.size(1), :]
        z = self.encoder(z)

        logits = self.actor_head(z).squeeze(-1)

        if mask is not None:
            logits = logits.masked_fill(~mask.bool(), -1e9)

        return logits