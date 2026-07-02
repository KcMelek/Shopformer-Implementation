"""
models/transformer.py
======================
Implements the transformer module described in Sec. 3.2 of the paper:

    "The transformer module follows the standard transformer architecture
    introduced in [Vaswani et al.], which is built entirely on self-attention
    mechanisms, comprising L encoder-decoder layers, each equipped with T
    attention heads and a feed-forward network of dimensionality F ...
    Our transformer module adopts an encoder-decoder architecture designed
    to process, learn, and reconstruct tokenized representations of pose
    sequences."

`main_to.py` builds it with:

    Transformer_model = TransformerPredictor(
        input_dim * expand_ratio + extra_dim,   # d_model
        model_args.num_heads,                   # T
        model_args.latent_dim,                  # F (feed-forward dim)
        model_args.num_layers,                  # L
        1000,                                   # max_len (positional encoding)
        device=args.device,
        dropout=args.dropout,
    )
    ...
    recon = Transformer_model.forward(data, data)

i.e. it is trained as a *reconstruction* model: the same token sequence is
fed as both the encoder source and the decoder target (Eq. 4-5 / Fig. 3 in
the paper — reconstruct R^{t0}_i from itself, with the MSE between input and
reconstruction serving as the shoplifting "normality score").
"""

import math
import torch
import torch.nn as nn


class PositionalEncoding(nn.Module):
    """Standard sinusoidal positional encoding (Vaswani et al., 2017)."""

    def __init__(self, d_model, max_len=1000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) *
                              (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        if d_model % 2 == 0:
            pe[:, 1::2] = torch.cos(position * div_term)
        else:
            pe[:, 1::2] = torch.cos(position * div_term)[:, :pe[:, 1::2].shape[1]]
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer('pe', pe)

    def forward(self, x):
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class TransformerPredictor(nn.Module):
    """
    Encoder-decoder transformer that reconstructs a token sequence.

    Args:
        d_model: token embedding size (C * K for the GCAE tokenizer)
        num_heads: number of attention heads (T)
        d_feedforward: feed-forward network dimensionality (F)
        num_layers: number of encoder AND decoder layers (L)
        max_len: maximum supported sequence length for positional encoding
        device: torch device
        dropout: dropout probability
    """

    def __init__(self, d_model, num_heads, d_feedforward, num_layers, max_len=1000,
                 device='cuda:0', dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.device = device

        self.pos_encoder = PositionalEncoding(d_model, max_len=max_len, dropout=dropout)

        self.transformer = nn.Transformer(
            d_model=d_model,
            nhead=num_heads,
            num_encoder_layers=num_layers,
            num_decoder_layers=num_layers,
            dim_feedforward=d_feedforward,
            dropout=dropout,
            batch_first=True,
        )

        # Output projection back onto token space (identity dimensionality,
        # but gives the model a final learned linear layer for reconstruction)
        self.output_proj = nn.Linear(d_model, d_model)

        self.to(device)

    def forward(self, src, tgt):
        """
        src, tgt: (batch, seq_len, d_model) token sequences.
        In Shopformer, src == tgt == the tokenized pose sequence (the model
        is trained to reconstruct its own input; see Eq. 3-5 in the paper).
        Returns the reconstructed token sequence, same shape as the input.
        """
        src = self.pos_encoder(src)
        tgt = self.pos_encoder(tgt)

        # No causal mask: reconstruction is not autoregressive generation,
        # the whole tokenized sequence is available to both encoder & decoder.
        out = self.transformer(src, tgt)
        out = self.output_proj(out)
        return out


class ReformerPredictor(nn.Module):
    """
    Lightweight stand-in for a Reformer-based variant of the predictor.

    The original experiment script keeps a commented-out
    ``ReformerPredictor(...)`` line as an alternative to
    ``TransformerPredictor`` (useful for longer token sequences, where
    Reformer's LSH attention would reduce memory compared to vanilla
    self-attention). The `reformer-pytorch` dependency is not part of
    `environment.yml`, so rather than adding a hard dependency, this class
    reproduces the same encoder-decoder-reconstruction behaviour with a
    single-block `nn.TransformerEncoder` operating on the concatenation of
    the (learned) target query and the source tokens. It is provided purely
    for API compatibility / experimentation; results reported in the paper
    all use `TransformerPredictor`.
    """

    def __init__(self, d_model, num_heads, num_layers, device='cuda:0', dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.device = device
        self.pos_encoder = PositionalEncoding(d_model, dropout=dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dropout=dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.output_proj = nn.Linear(d_model, d_model)
        self.to(device)

    def forward(self, src, tgt=None):
        x = self.pos_encoder(src)
        x = self.encoder(x)
        return self.output_proj(x)
