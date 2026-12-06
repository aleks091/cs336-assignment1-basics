import math
import torch


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Applies numerically stable softmax along the specified dimension.
    """
    max_val = torch.max(x, dim=dim, keepdim=True).values
    exps = torch.exp(x - max_val)
    # Handle rows where all elements were -inf (nan_to_num converts NaN to 0.0)
    exps = torch.nan_to_num(exps, nan=0.0)
    sum_exps = torch.sum(exps, dim=dim, keepdim=True)
    sum_exps = torch.where(sum_exps == 0, torch.ones_like(sum_exps), sum_exps)
    return exps / sum_exps


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Computes Scaled Dot-Product Attention:
        Attention(Q, K, V) = softmax( (Q @ K^T) / sqrt(d_k) ) @ V

    Args:
        q (torch.Tensor): Query tensor of shape (batch_size, ..., seq_len_q, d_k)
        k (torch.Tensor): Key tensor of shape (batch_size, ..., seq_len_k, d_k)
        v (torch.Tensor): Value tensor of shape (batch_size, ..., seq_len_k, d_v)
        mask (torch.Tensor | None): Optional boolean mask tensor where True indicates position
                                    to attend to and False indicates position to mask out (-inf).
                                    Can have shape (seq_len_q, seq_len_k) or any broadcastable shape.

    Returns:
        torch.Tensor: Output tensor of shape (batch_size, ..., seq_len_q, d_v)
    """
    d_k = q.size(-1)
    scale = 1.0 / math.sqrt(d_k)

    # Compute dot product attention scores: Q @ K^T / sqrt(d_k)
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale

    if mask is not None:
        # Mask is True where attention is allowed, False where masked out.
        # Fill False positions with -inf before softmax.
        scores = scores.masked_fill(~mask, float("-inf"))

    # Apply softmax along the keys dimension (last dimension)
    attn_weights = softmax(scores, dim=-1)

    # Weighted sum of values: attn_weights @ V
    output = torch.matmul(attn_weights, v)

    return output


# Aliases for flexible imports
sdpa = scaled_dot_product_attention
