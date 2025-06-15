import torch
import torch.nn as nn
import numpy as np
from torchinfo import summary


# Encoder Transformer
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_seq_length):
        super().__init__()
        """
        PE(pos,2i) = sin(pos/10000^(2i/d_model))    (for i even)
        PE(pos,2i+1) = cos(pos/10000^(2i/d_model))  (for i odd)
        """
        # init matrix positional encoding shape [max_seq_length, d_model]
        pe = torch.zeros(size=(max_seq_length, d_model))

        # postion from 0 to max_seq_length
        position = torch.arange(0, max_seq_length, dtype=torch.float32).unsqueeze(1)

        # denominator
        denominator = torch.exp(
            torch.arange(0, d_model, 2) * -torch.log(torch.tensor(10000) / d_model)
        )

        pe[:, 0::2] = torch.sin(position * denominator)
        pe[:, 1::2] = torch.cos(position * denominator)

        # save pe as register buffer (should use for non-trainable parameters and updated after iterations, this buffer parameters will be saved in state dict)
        self.register_buffer(
            "pe", pe.unsqueeze(0)
        )  # shape [1, max_seq_length, d_model]

    def forward(self, x: torch.Tensor):
        """
        perform positional encoding x + pe
        x shape [batch_size, seq_length, d_model]
        pe [1,max_seq_length, d_model]
        """
        seq_lenght = x.shape[1]
        return x + self.pe[:, :seq_lenght]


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
        # X [batch_size, seq_length, d_model] @ Wq [d_model,d_model] = Q [batch_size, seq_length, d_model]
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
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor = None,
    ):
        # attention score. Q,K,V [batch_size, self.num_heads, seq_length, self.d_k],
        # K.T [batch_size, self.num_heads, self.d_k, seq_length]
        # attention score [batch_size  , num_heads, seq_len, seq_len]
        attention_score = torch.matmul(Q, K.transpose(-2, -1)) / np.sqrt(self.d_k)

        # apply mask
        if mask is not None:
            # add mask to attention score
            attention_score = attention_score.masked_fill(mask == 0, -1e9)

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
        return x.transpose(1, 2).reshape(batch_size, seq_length, self.d_model)

    def forward(
        self,
        Q: torch.Tensor,
        K: torch.Tensor,
        V: torch.Tensor,
        mask: torch.Tensor = None,
    ):

        # Q,K,V from x and W from linear layer
        Q = self.W_q(Q)
        K = self.W_k(K)
        V = self.W_v(V)

        # split to num_heads
        Q = self.split_head(Q)
        K = self.split_head(K)
        V = self.split_head(V)

        # attention output
        attention_output = self.scaled_dot_product_attention(Q=Q, K=K, V=V, mask=mask)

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
        self.multi_head_attention = MultiHeadAttention(
            d_model=d_model, num_heads=num_heads
        )
        self.feed_forward = PostionWiseFeedForward(d_model=d_model, d_ff=d_ff)
        self.norm1 = nn.LayerNorm(normalized_shape=d_model)
        self.norm2 = nn.LayerNorm(normalized_shape=d_model)
        self.dropout = nn.Dropout(p=p_drop)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        attention_output = self.multi_head_attention(x, x, x, mask=mask)
        x = self.norm1(x + self.dropout(attention_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))

        return x


# class Regressor(nn.Module):
#     def __init__(self, d_z, d_regressor):
#         super().__init__()
#         self.embedding_reg = nn.Linear(d_encoder, d_reg_embedding)
#         self.regressor = nn.Linear(d_reg_embedding, d_regressor)

#     def embedding_regressor(self, x: torch.Tensor):
#         """
#         embedding for ploting, a layer before regressor
#         """
#         x = self.embedding_reg(x)
#         return x

#     def forward(self, x: torch.Tensor):
#         x = self.embedding_regressor(x)
#         rul = self.regressor(x)
#         return rul.reshape(len(x))

#     def return_embedding_regressor(self, x: torch.Tensor):
#         """
#         embedding output in no_grad mode
#         """
#         with torch.no_grad():
#             x = self.embedding_regressor(x)
#         return x


class Encoder(nn.Module):
    def __init__(
        self,
        seq_length,
        d_model,
        num_heads,
        d_ff,
        p_drop,
        n_layers,
    ):
        super().__init__()
        self.positional_encoding = PositionalEncoding(
            d_model=d_model, max_seq_length=seq_length
        )
        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model=d_model, num_heads=num_heads, d_ff=d_ff, p_drop=p_drop
                )
                for _ in range(n_layers)
            ]
        )
        self.flatten = nn.Flatten()

    def forward(self, x: torch.Tensor):
        """
        embedding of the encoder
        """
        x = self.positional_encoding(x)
        for layer in self.encoder_layers:
            x = layer(x)
        x = self.flatten(x)

        return x


class LatentSpace(nn.Module):
    def __init__(self, d_encoder, d_z):
        super().__init__()
        self.latent_mean = nn.Linear(d_encoder, d_z)
        self.latent_log_var = nn.Linear(d_encoder, d_z)

    def forward(self, x: torch.Tensor):
        """
        latent space z
        """
        mean = self.latent_mean(x)
        log_var = self.latent_log_var(x)

        # reparameterization trick
        std = torch.exp(0.5 * log_var)
        eps = torch.randn_like(std)

        # non-deterministic sampling for training
        if self.training:
            z = mean + eps * std
        # deterministic sampling for inference
        else:
            z = mean

        return z, mean, log_var


class DecoderLayerVAE(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, p_drop):
        super().__init__()

        self.multi_head_attention = MultiHeadAttention(
            d_model=d_model, num_heads=num_heads
        )
        self.feed_forward = PostionWiseFeedForward(d_model=d_model, d_ff=d_ff)
        self.norm1 = nn.LayerNorm(normalized_shape=d_model)
        self.norm2 = nn.LayerNorm(normalized_shape=d_model)
        self.dropout = nn.Dropout(p=p_drop)

    def forward(self, x: torch.Tensor, mask: torch.Tensor = None):
        """
        one layer of the decoder
        """
        attention_output = self.multi_head_attention(x, x, x, mask=mask)
        x = self.norm1(x + self.dropout(attention_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x


class DecoderVAE(nn.Module):
    def __init__(
        self,
        d_model,
        num_heads,
        d_ff,
        p_drop,
        n_layers,
    ):
        super().__init__()
        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayerVAE(
                    d_model=d_model,
                    num_heads=num_heads,
                    d_ff=d_ff,
                    p_drop=p_drop,
                )
                for _ in range(n_layers)
            ]
        )

    def forward(self, x: torch.Tensor):
        """
        decoder of the VAE
        """
        for layer in self.decoder_layers:
            x = layer(x)
        return x


class TransformerVAE(nn.Module):
    def __init__(
        self,
        seq_length,
        d_model,
        num_heads,
        d_ff,
        p_drop,
        n_layers_encoder,
        n_layers_decoder,
        d_regressor,
        d_z,
        compress_value_layer=False,
        embedding_extended=None,
    ):
        super().__init__()

        self.embedding_extended = (
            nn.Identity()
            if embedding_extended in [None, d_model]
            else nn.Linear(d_model, embedding_extended)
        )
        d_model_origin = d_model
        d_model = (
            embedding_extended if embedding_extended not in [None, d_model] else d_model
        )
        self.encoder = Encoder(
            seq_length=seq_length,
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers=n_layers_encoder,
        )
        self.compress_value_layer = (
            nn.Tanh() if compress_value_layer == True else nn.Identity()
        )

        self.linear_expanse_z = nn.Sequential(
            nn.Linear(d_z, d_ff),
            nn.ReLU(),
            nn.Linear(d_ff, d_ff),
            # nn.ReLU(),
            # nn.Linear(d_ff, d_ff),
        )
        self.regressor = nn.Linear(d_ff, d_regressor)

        self.seq_length = seq_length
        self.d_model = d_model

        d_encoder = d_model * seq_length
        self.latent_space = LatentSpace(d_encoder=d_encoder, d_z=d_z)
        self.fc_z = nn.Linear(d_z, d_model * seq_length)
        self.decoder = DecoderVAE(
            d_model=d_model,
            num_heads=num_heads,
            d_ff=d_ff,
            p_drop=p_drop,
            n_layers=n_layers_decoder,
        )
        self.linear_decoder = (
            nn.Identity()
            if embedding_extended in [None, d_model_origin]
            else nn.Linear(d_model, d_model_origin)
        )

    def forward(self, x: torch.Tensor):

        # embedding extended
        x = self.embedding_extended(x)

        # encode the input
        x = self.encoder(x)

        # get the latent space z, mean and log_var
        z, mean, log_var = self.latent_space(x)
        z_ = self.compress_value_layer(z)
        z__ = self.linear_expanse_z(z_)

        # regressor
        rul = self.regressor(z__)

        # reshape z to the decoder
        z_reshape = self.fc_z(z_)
        z_reshape = z_reshape.view(z_reshape.shape[0], -1, self.d_model)

        # reconstruct the x_
        x_ = self.decoder(z_reshape)

        # reshape x_ to the original shape
        x_ = self.linear_decoder(x_)

        return x_, rul.reshape(len(rul)), z, z_, mean, log_var


"""
##################################################################################################################################################################
THIS CODE IS FOR THE TRANSFORMER TRANSLATOR 
##################################################################################################################################################################
"""


class DecoderLayer(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, p_drop):
        super().__init__()
        self.multi_head_attention = MultiHeadAttention(
            d_model=d_model, num_heads=num_heads
        )
        self.cross_attention = MultiHeadAttention(d_model=d_model, num_heads=num_heads)
        self.feed_forward = PostionWiseFeedForward(d_model=d_model, d_ff=d_ff)
        self.norm1 = nn.LayerNorm(normalized_shape=d_model)
        self.norm2 = nn.LayerNorm(normalized_shape=d_model)
        self.norm3 = nn.LayerNorm(normalized_shape=d_model)
        self.dropout = nn.Dropout(p=p_drop)

    def forward(
        self,
        x: torch.Tensor,
        encoder_output: torch.Tensor,
        source_mask: torch.Tensor = None,
        target_mask: torch.Tensor = None,
    ):
        # attention_mask_output from target sequence
        attention_mask_output = self.multi_head_attention(x, x, x, mask=target_mask)
        x = self.norm1(x + self.dropout(attention_mask_output))

        # attention from encoder and attention_mask_output
        attention_encoder_output = self.cross_attention(
            x, encoder_output, encoder_output, mask=source_mask
        )
        x = self.norm2(x + self.dropout(attention_encoder_output))

        # feed forward
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))

        return x


class TransformerTranslator(nn.Module):
    def __init__(
        self,
        sorce_vocab_size=100,
        target_vocab_size=100,
        d_model=512,
        num_heads=8,
        d_ff=2048,
        p_drop=0.1,
        num_layers=6,
        seq_length=10,
    ):
        super().__init__()
        # embedding layer
        self.encoder_embedding = nn.Embedding(
            num_embeddings=sorce_vocab_size, embedding_dim=d_model
        )
        self.decoder_embedding = nn.Embedding(
            num_embeddings=target_vocab_size, embedding_dim=d_model
        )

        # positional encoding
        self.positional_encoding = PositionalEncoding(
            d_model=d_model, max_seq_length=seq_length
        )

        # encoder layers
        self.encoder_layers = nn.ModuleList(
            [
                EncoderLayer(
                    d_model=d_model, num_heads=num_heads, d_ff=d_ff, p_drop=p_drop
                )
                for _ in range(num_layers)
            ]
        )

        # decoder layers
        self.decoder_layers = nn.ModuleList(
            [
                DecoderLayer(
                    d_model=d_model, num_heads=num_heads, d_ff=d_ff, p_drop=p_drop
                )
                for _ in range(num_layers)
            ]
        )

        # fully connected layer
        self.fc = nn.Linear(d_model, target_vocab_size)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(p=p_drop)

    def generate_mask(self, src, tgt):
        """
        create the mask for the encoder and decoder
        input X shape [batch_size = 5, seq_length = 4]
        also False if padding
        encoder mask:
        [[[[True, True, True, True]]],


        [[[True, True, True, True]]],


        [[[True, True, True, True]]],


        [[[True, True, True, True]]],


        [[[True, True, True, True]]]]

        decoder mask:

        [[[[ True, False, False, False],
          [ True,  True, False, False],
          [ True,  True,  True, False],
          [ True,  True,  True,  True]]],


        [[[ True, False, False, False],
          [ True,  True, False, False],
          [ True,  True,  True, False],
          [ True,  True,  True,  True]]],


        [[[ True, False, False, False],
          [ True,  True, False, False],
          [ True,  True,  True, False],
          [ True,  True,  True,  True]]],


        [[[ True, False, False, False],
          [ True,  True, False, False],
          [ True,  True,  True, False],
          [ True,  True,  True,  True]]],


        [[[ True, False, False, False],
          [ True,  True, False, False],
          [ True,  True,  True, False],
          [ True,  True,  True,  True]]]]
        """
        src_mask = (src != 0).unsqueeze(1).unsqueeze(2)
        tgt_mask = (tgt != 0).unsqueeze(1).unsqueeze(3)
        seq_length = tgt.size(1)
        nopeak_mask = (
            1 - torch.triu(torch.ones(1, seq_length, seq_length), diagonal=1)
        ).bool()
        tgt_mask = tgt_mask & nopeak_mask
        return src_mask, tgt_mask

    def forward(self, src: torch.Tensor, tgt: torch.Tensor):

        # init the mask
        src_mask, tgt_mask = self.generate_mask(src, tgt)

        # embedding
        src_embedding = self.encoder_embedding(src)
        tgt_embedding = self.decoder_embedding(tgt)

        # positional encoding
        src_embedding = self.positional_encoding(src_embedding)
        tgt_embedding = self.positional_encoding(tgt_embedding)

        # encoder
        encoder_output = src_embedding
        for layer in self.encoder_layers:
            encoder_output = layer(encoder_output, mask=src_mask)

        # decoder
        decoder_output = tgt_embedding
        for layer in self.decoder_layers:
            decoder_output = layer(
                decoder_output,
                encoder_output,
                source_mask=src_mask,
                target_mask=tgt_mask,
            )
        output = self.fc(decoder_output)
        return output

    def generate(self, src, max_len=20, sos_token=1, eos_token=2):
        # Encode source
        src_mask = (src != 0).unsqueeze(1).unsqueeze(2)
        src_embedding = self.encoder_embedding(src)
        src_embedding = self.positional_encoding(src_embedding)
        encoder_output = src_embedding
        for layer in self.encoder_layers:
            encoder_output = layer(encoder_output, mask=src_mask)

        # Initialize target sequence with <sos>
        # Start with a target sequence tensor containing only the <sos> (start-of-sequence) token for each batch item.
        tgt = torch.full((src.size(0), 1), sos_token, dtype=torch.long).to(src.device)

        for _ in range(max_len):
            tgt_mask = self.generate_mask(src, tgt)[1]  # get tgt_mask for current tgt
            tgt_embedding = self.decoder_embedding(tgt)
            tgt_embedding = self.positional_encoding(tgt_embedding)

            decoder_output = tgt_embedding
            for layer in self.decoder_layers:
                decoder_output = layer(
                    decoder_output,
                    encoder_output,
                    source_mask=src_mask,
                    target_mask=tgt_mask,
                )

            output = self.fc(decoder_output)  # [batch, seq_len, vocab_size]
            # print("output:", output)
            next_token_logits = output[:, -1, :]  # take logits for last token
            # print("next_token_logits:", next_token_logits)
            next_token = next_token_logits.argmax(dim=-1, keepdim=True)
            # print("next_token:", next_token)

            tgt = torch.cat([tgt, next_token], dim=1)

            if (next_token == eos_token).all():
                break

        return tgt


if __name__ == "__main__":
    torch.manual_seed(98789)
    batch_size = 5
    seq_len = 10
    embedding = 14
    num_heads = 2
    n_layers_encoder = 2
    n_layers_decoder = 2
    embedding_extended = 24
    d_ff = 8
    p_drop = 0.1
    d_out_embedding = 3
    d_regressor = 1
    d_z = 2
    X = torch.randn(batch_size, seq_len, embedding)
    # print("X shape:", X.shape)

    # mha = MultiHeadAttention(d_model=embedding, num_heads=num_heads)
    # out = mha(X)

    # encoder = Encoder(
    #     d_model=embedding,
    #     num_heads=num_heads,
    #     d_ff=d_ff,
    #     p_drop=p_drop,
    #     n_layers=n_layers,
    #     d_regressor=d_regressor,
    #     d_out_embedding=d_out_embedding,
    #     seq_length=seq_len,
    # )

    # out = encoder(X)
    # print("out shape:", out.shape)

    # summary(encoder)

    # pe = PositionalEncoding(d_model=embedding, max_seq_length=seq_len)
    # out = pe(X)
    # print("out shape:", out.shape)

    vae = TransformerVAE(
        seq_length=seq_len,
        d_model=embedding,
        num_heads=num_heads,
        d_ff=d_ff,
        p_drop=p_drop,
        n_layers_encoder=n_layers_encoder,
        n_layers_decoder=n_layers_decoder,
        embedding_extended=embedding_extended,
        d_regressor=d_regressor,
        d_z=d_z,
    )
    summary(vae, input_size=(batch_size, seq_len, embedding))
    out = vae(X)
    for i in out:
        print("out shape:", i.shape)

    """
    ##################################################################################################################################################################
    THIS CODE IS FOR THE TRANSFORMER TRANSLATOR 
    ##################################################################################################################################################################
    """

    # sorce_vocab_size = 100
    # target_vocab_size = 4
    # transfomer_translator = TransformerTranslator(
    #     sorce_vocab_size=sorce_vocab_size,
    #     target_vocab_size=target_vocab_size,
    #     d_model=embedding,
    #     num_heads=num_heads,
    #     d_ff=d_ff,
    #     p_drop=p_drop,
    #     num_layers=n_layers,
    #     seq_length=seq_len,
    # )
    # src = torch.randint(2, sorce_vocab_size, (batch_size, seq_len))
    # tgt = torch.randint(1, target_vocab_size, (batch_size, seq_len))
    # src_mask, tgt_mask = transfomer_translator.generate_mask(src, tgt)
    # print("src_mask shape:", src_mask.shape)
    # print("tgt_mask shape:", tgt_mask.shape)

    # out = transfomer_translator(src, tgt)
    # print("out shape:", out.shape)

    # # batch size = 2, sequence length = 5
    # src = torch.tensor(
    #     [
    #         [5, 7, 9, 4],  # padded source sentence 1
    #         [8, 3, 1, 0],  # padded source sentence 2
    #     ]
    # )

    # # Put model in eval mode for inference
    # transfomer_translator.eval()

    # # Generate output sequences (batch size 2)
    # generated_sequences = transfomer_translator.generate(
    #     src, max_len=10, sos_token=1, eos_token=2
    # )

    # print("generated_sequences shape:", generated_sequences.shape)
    # print(generated_sequences)
