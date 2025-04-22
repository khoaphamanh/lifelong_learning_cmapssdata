import torch
import torch.nn as nn
import numpy as np
from torchinfo import summary


# Encoder Transformer
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"

        # dimension embedding
        self.d_model = d_model

        # number of the heads
        self.num_heads = num_heads

        # dimension
        self.d_k = d_model // num_heads

        # Wq, Wk, Wv as weights of the linear layer with in and out_chanels equal to d_models
        # X [B,S,D] @ Wq [D,D] = Q [B,S,D]
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def split_head(self, x: torch.Tensor):
        """
        create the Q,K,V based on num_heads
        """
        # split Q, K, V [batch_size, seq_length, d_model] with heads.
        batch_size, seq_length, d_model = x.shape
        return x.reshape(batch_size, seq_length, self.num_heads, self.d_k).transpose(
            1, 2
        )  # shape [batch_size, self.num_heads, seq_length, self.d_k]

    def scaled_dot_product_attention(
        self, Q: torch.Tensor, K: torch.Tensor, V: torch.Tensor
    ):
        # attention score. Q,K,V [batch_size, self.num_heads, seq_length, self.d_k],
        # K.T [batch_size, self.num_heads, self.d_k, seq_length]
        # attention score [batch_size, num_heads, seq_len, seq_len]
        attention_score = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)

        # attention weights [batch_size, num_heads, seq_len, seq_len]
        attention_weights = torch.softmax(attention_score, dim=-1)

        # attention output [batch_size, self.num_heads, seq_length, self.d_k]
        attention_output = torch.matmul(attention_weights, V)

        return attention_output

    def combine_heads(self, x: torch.Tensor):
        """
        combine heads of the attention output
        """
        batch_size, num_heads, seq_length, d_k = x.size()
        # shape [batch_size, seq_len, self.d_model]
        return x.transpose(1, 2).reshape(batch_size, seq_len, self.d_model)

    def forward(self, x: torch.Tensor):

        # Q,K,V from x and W from linear layer
        Q = self.W_q(x)
        K = self.W_k(x)
        V = self.W_v(x)

        # split to num_heads
        Q = self.split_head(Q)
        K = self.split_head(K)
        V = self.split_head(V)

        # attention output
        attention_output = self.scaled_dot_product_attention(Q=Q, K=K, V=V)

        # combine heads
        combine_heads = self.combine_heads(attention_output)

        # output same shape with X
        output = self.W_o(combine_heads)

        return output


class PostionWiseFeedForward(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()

        self.fc1 = nn.Linear(in_features=d_model, out_features=d_ff)
        self.fc2 = nn.Linear(in_features=d_ff, out_features=d_model)
        self.relu = nn.ReLU()

    def forward(self, x: torch.Tensor):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)

        return x


class EncoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, p_drop):
        super().__init__()
        self.attention = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
        self.feed_forward = PostionWiseFeedForward(d_model=d_model, d_ff=d_ff)
        self.norm1 = nn.LayerNorm(normalized_shape=d_model)
        self.norm2 = nn.LayerNorm(normalized_shape=d_model)
        self.dropout = nn.Dropout(p=p_drop)

    def forward(self, x: torch.Tensor):
        attention_output = self.attention(x)
        x = self.norm1(x + self.dropout(attention_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x


class Encoder(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, p_drop, n_layers, d_output):
        super().__init__()
        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model=d_model, num_heads=num_heads, d_ff=d_ff, p_drop=p_drop
                )
                for _ in range(n_layers)
            ]
        )
        self.fc = nn.Linear(in_features=d_model, out_features=d_output)

    def forward(self, x: torch.Tensor):
        for layer in self.encoder_layers:
            x = layer(x)
        x = self.fc(x)
        return x


if __name__ == "__main__":
    torch.manual_seed(1998)
    batch_size = 5
    seq_len = 4
    embedding = 32
    num_heads = 2
    n_layers = 2
    d_ff = 8
    p_drop = 0.1
    d_output = 1
    X = torch.randn(batch_size, seq_len, embedding)
    print("X shape:", X.shape)

    # mha = MultiHeadAttention(d_model=embedding, num_heads=num_heads)
    # out = mha(X)
    encoder = Encoder(
        d_model=embedding,
        num_heads=num_heads,
        d_ff=d_ff,
        p_drop=p_drop,
        n_layers=n_layers,
        d_output=1,
    )

    out = encoder(X)
    print("out shape:", out.shape)

    summary(encoder)
