import torch as t
import torch.nn as nn
import einops
from jaxtyping import Float, Int
from torch import Tensor, sqrt
from dataclasses import dataclass

@dataclass
class Config:
    d_model: int = 768
    debug: bool = True
    layer_norm_eps: float = 1e-5
    d_vocab: int = 50257
    init_range: float = 0.02
    n_ctx: int = 1024
    d_head: int = 64
    d_mlp: int = 3072
    n_heads: int = 12
    n_layers: int = 12

# Set device
device = t.device("cuda" if t.cuda.is_available() else "cpu")

class LayerNorm(nn.Module):
    """
    Class implementing LayerNorm as described in https://arxiv.org/abs/1607.06450.
    We use a biased estimator for the variance as it often has lower total MSE.

    Parameters
    ----------
    cfg : `Config` object
        Model configuration
    """
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.w = nn.Parameter(t.ones(cfg.d_model))
        self.b = nn.Parameter(t.zeros(cfg.d_model))

    def forward(
        self, residual: Float[Tensor, "batch posn d_model"]
    ) -> Float[Tensor, "batch posn d_model"]:
            """
            Implements forward pass of LayerNorm. Computes mean and variance along last `d_model` dimensions.

            Parameters
            ----------
            residual : torch.Tensor
                Input tensor of shape (batch_size, seq_len, d_model)            

            Returns
            -------
            torch.Tensor
                Output tensor of shape (batch_size, seq_len, d_model) with mean zero and variance one
            """
            residual = residual.float()
            mean = residual.mean(dim=-1, keepdim=True)
            variance = residual.var(dim=-1, keepdim=True, unbiased=False)
            return (residual - mean) / sqrt(variance + self.cfg.layer_norm_eps) * self.w + self.b
    

class Embed(nn.Module):
    """
    Class implementing token embedding, effectively a look-up table from tokens to residual stream vectors.

    Parameters
    ----------
    cfg : `Config` object
        Model configuration
    """
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_E = nn.Parameter(t.empty((cfg.d_vocab, cfg.d_model)))
        nn.init.normal_(self.W_E, std=self.cfg.init_range)

    def forward(
        self, tokens: Int[Tensor, "batch position"]
    ) -> Float[Tensor, "batch position d_model"]:
        """
        Implements forward pass of Embed. In linear algebra terms, this multiplies the embedding matrix `W_E`
        by one-hot vectors of token indices. This can apparently be done super simply in torch language.

        Parameters
        ----------
        tokens : torch.Tensor
            Input tensor of shape (batch_size, seq_len)            

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        return self.W_E[tokens]


class PosEmbed(nn.Module):
    """
    Class implementing positional embedding, a look-up table from positions to residual stream vectors.
    
    Parameters
    ----------
    cfg : `Config` object
        Model configuration
    """
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.W_pos = nn.Parameter(t.empty((cfg.n_ctx, cfg.d_model)))
        nn.init.normal_(self.W_pos, std=self.cfg.init_range)
    
    def forward(
        self, tokens: Int[Tensor, "batch position"]
    ) -> Float[Tensor, "batch position d_model"]:
        """
        Implements forward pass of PosEmbed. Returns positional embeddings for each position in the sequence,
        repeated across the batch dimension. The same positional embeddings apply to all sequences in the batch.
        
        Parameters
        ----------
        tokens : torch.Tensor
            Input tensor of shape (batch_size, seq_len), used only to determine sequence length
            
        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, seq_len, d_model)
        """
        batch, seq_len = tokens.shape
        return einops.repeat(self.W_pos[:seq_len], "seq d_model -> batch seq d_model", batch=batch)
    

class Attention(nn.Module):
    IGNORE: Float[Tensor, ""]

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("IGNORE", t.tensor(float("-inf"), dtype=t.float32, device=device))

    def apply_causal_mask(
        self,
        attn_scores: Float[Tensor, "batch n_heads query_pos key_pos"],
    ) -> Float[Tensor, "batch n_heads query_pos key_pos"]:
        """
        Applies a causal mask to attention scores, and returns masked scores.
        """
        raise NotImplementedError()