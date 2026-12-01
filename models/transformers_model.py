"""Transformer encoder-decoder with a VAE latent space and an RUL regressor."""

import math

import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Add a fixed sinusoidal positional encoding to a sequence.

    PE(pos, 2i) = sin(pos * w_i) and PE(pos, 2i + 1) = cos(pos * w_i) with
    w_i = (d_model / 10000)^(2i).

    Note: the original transformer uses w_i = 10000^(-2i / d_model). The
    variant above is kept so that trained models stay reproducible.

    Args:
        d_model: Feature size (even).
        max_seq_length: Longest supported sequence.
    """

    def __init__(self, d_model, max_seq_length):
        super().__init__()
        position = torch.arange(max_seq_length, dtype=torch.float32).unsqueeze(1)
        frequency = torch.exp(
            torch.arange(0, d_model, 2) * -torch.log(torch.tensor(10000) / d_model)
        )

        pe = torch.zeros(max_seq_length, d_model)
        pe[:, 0::2] = torch.sin(position * frequency)
        pe[:, 1::2] = torch.cos(position * frequency)

        # buffer: stored in the state dict, not trained; shape (1, max_seq_length, d_model)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        """Add the encoding to ``x`` of shape (batch, seq_length, d_model)."""
        return x + self.pe[:, : x.shape[1]]


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention.

    Args:
        d_model: Feature size, divisible by ``num_heads``.
        num_heads: Number of attention heads.
    """

    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # projections of query, key, value and output
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def split_heads(self, x):
        """Reshape (batch, seq, d_model) to (batch, heads, seq, d_k)."""
        batch_size, seq_length, _ = x.shape
        return x.reshape(batch_size, seq_length, self.num_heads, self.d_k).transpose(
            1, 2
        )

    def combine_heads(self, x):
        """Reshape (batch, heads, seq, d_k) to (batch, seq, d_model)."""
        batch_size, _, seq_length, _ = x.shape
        return x.transpose(1, 2).reshape(batch_size, seq_length, self.d_model)

    def forward(self, Q, K, V):
        """Attend from ``Q`` to ``K`` and ``V``, all of shape (batch, seq, d_model)."""
        Q = self.split_heads(self.W_q(Q))
        K = self.split_heads(self.W_k(K))
        V = self.split_heads(self.W_v(V))

        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)
        attention = torch.softmax(scores, dim=-1) @ V
        return self.W_o(self.combine_heads(attention))


class PositionWiseFeedForward(nn.Module):
    """Two linear layers with ReLU, applied to every position.

    Args:
        d_model: Input and output size.
        d_ff: Hidden size.
    """

    def __init__(self, d_model, d_ff):
        super().__init__()
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()

    def forward(self, x):
        """Apply the feed-forward network to ``x`` of shape (..., d_model)."""
        return self.fc2(self.relu(self.fc1(x)))


class EncoderLayer(nn.Module):
    """Self-attention and feed-forward block with residuals and post-LayerNorm.

    The decoder of the VAE uses the same block.

    Args:
        d_model: Feature size.
        num_heads: Number of attention heads.
        d_ff: Hidden size of the feed-forward network.
        p_drop: Dropout probability.
    """

    def __init__(self, d_model, num_heads, d_ff, p_drop):
        super().__init__()
        self.multi_head_attention = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = PositionWiseFeedForward(d_model, d_ff)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(p_drop)

    def forward(self, x):
        """Transform ``x`` of shape (batch, seq, d_model), shape is kept."""
        x = self.norm1(x + self.dropout(self.multi_head_attention(x, x, x)))
        return self.norm2(x + self.dropout(self.feed_forward(x)))


class Encoder(nn.Module):
    """Positional encoding, a stack of encoder layers and flattening.

    Args:
        seq_length: Sequence (window) length.
        d_model: Feature size.
        num_heads: Number of attention heads.
        d_ff: Hidden size of the feed-forward networks.
        p_drop: Dropout probability.
        n_layers: Number of encoder layers.
    """

    def __init__(self, seq_length, d_model, num_heads, d_ff, p_drop, n_layers):
        super().__init__()
        self.positional_encoding = PositionalEncoding(d_model, seq_length)
        self.encoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, p_drop) for _ in range(n_layers)]
        )
        self.flatten = nn.Flatten()

    def forward(self, x):
        """Encode ``x`` (batch, seq, d_model) into (batch, seq * d_model)."""
        x = self.positional_encoding(x)
        for layer in self.encoder_layers:
            x = layer(x)
        return self.flatten(x)


class LatentSpace(nn.Module):
    """Map the encoder output to a Gaussian latent vector.

    Args:
        d_encoder: Size of the flattened encoder output.
        d_z: Latent size.
    """

    def __init__(self, d_encoder, d_z):
        super().__init__()
        self.latent_mean = nn.Linear(d_encoder, d_z)
        self.latent_log_var = nn.Linear(d_encoder, d_z)

    def forward(self, x):
        """Return ``(z, mean, log_var)``.

        ``z`` is sampled with the reparameterization trick in training mode and
        equals ``mean`` in eval mode.
        """
        mean = self.latent_mean(x)
        log_var = self.latent_log_var(x)

        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)
        z = mean + eps * std if self.training else mean

        return z, mean, log_var


class DecoderVAE(nn.Module):
    """Stack of self-attention layers that rebuilds the window from ``z``.

    Args:
        d_model: Feature size.
        num_heads: Number of attention heads.
        d_ff: Hidden size of the feed-forward networks.
        p_drop: Dropout probability.
        n_layers: Number of decoder layers.
    """

    def __init__(self, d_model, num_heads, d_ff, p_drop, n_layers):
        super().__init__()
        self.decoder_layers = nn.ModuleList(
            [EncoderLayer(d_model, num_heads, d_ff, p_drop) for _ in range(n_layers)]
        )

    def forward(self, x):
        """Decode ``x`` of shape (batch, seq, d_model), shape is kept."""
        for layer in self.decoder_layers:
            x = layer(x)
        return x


class TransformerVAE(nn.Module):
    """Transformer VAE that predicts the RUL from its latent vector.

    Regression: window (B, W, D) -> optional linear embedding -> encoder ->
    latent ``z`` -> optional tanh -> MLP -> RUL. Reconstruction: compressed
    ``z`` -> linear -> decoder -> optional linear back to D features.

    Args:
        seq_length: Window size W.
        d_model: Number of input features D.
        num_heads: Number of attention heads.
        d_ff: Hidden size of the feed-forward networks and of the regressor MLP.
        p_drop: Dropout probability.
        n_layers_encoder: Number of encoder layers.
        n_layers_decoder: Number of decoder layers.
        d_z: Latent size.
        compress_value_layer: Apply tanh to ``z`` before regressor and decoder.
        embedding_extended: Feature size inside the transformer; ``None`` keeps D.
    """

    def __init__(
        self,
        seq_length,
        d_model,
        num_heads,
        d_ff,
        p_drop,
        n_layers_encoder,
        n_layers_decoder,
        d_z,
        compress_value_layer=False,
        embedding_extended=None,
    ):
        super().__init__()
        d_input = d_model
        d_model = embedding_extended or d_input
        project = d_model != d_input

        # creation order fixes the initial weights for a given seed
        self.embedding_extended = (
            nn.Linear(d_input, d_model) if project else nn.Identity()
        )
        self.encoder = Encoder(
            seq_length, d_model, num_heads, d_ff, p_drop, n_layers_encoder
        )
        self.compress_value_layer = nn.Tanh() if compress_value_layer else nn.Identity()
        self.linear_expanse_z = nn.Sequential(
            nn.Linear(d_z, d_ff), nn.ReLU(), nn.Linear(d_ff, d_ff)
        )
        self.regressor = nn.Linear(d_ff, 1)
        self.latent_space = LatentSpace(d_model * seq_length, d_z)
        self.fc_z = nn.Linear(d_z, d_model * seq_length)
        self.decoder = DecoderVAE(d_model, num_heads, d_ff, p_drop, n_layers_decoder)
        self.linear_decoder = nn.Linear(d_model, d_input) if project else nn.Identity()

        self.seq_length = seq_length
        self.d_model = d_model

    def forward(self, x):
        """Run the model on windows ``x`` of shape (batch, seq_length, D).

        Returns:
            Tuple ``(x_rec, rul, z, z_compressed, mean, log_var)``: reconstructed
            windows (batch, seq_length, D), predicted RUL (batch,), the latent
            vector before and after the optional tanh, and the latent mean and
            log variance (batch, d_z).
        """
        z, mean, log_var = self.latent_space(self.encoder(self.embedding_extended(x)))
        z_compressed = self.compress_value_layer(z)

        # regression head
        rul = self.regressor(self.linear_expanse_z(z_compressed)).squeeze(-1)

        # decoder rebuilds the window from the latent vector
        h = self.fc_z(z_compressed).view(-1, self.seq_length, self.d_model)
        x_rec = self.linear_decoder(self.decoder(h))

        return x_rec, rul, z, z_compressed, mean, log_var
