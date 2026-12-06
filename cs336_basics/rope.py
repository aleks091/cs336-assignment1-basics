import torch
import torch.nn as nn


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """
    Rotates consecutive pairs of elements in the last dimension of x.
    Transforms [x0, x1, x2, x3, ...] -> [-x1, x0, -x3, x2, ...]
    """
    x_pairs = x.unflatten(-1, (-1, 2))
    x0 = x_pairs[..., 0]
    x1 = x_pairs[..., 1]
    x_rot = torch.stack([-x1, x0], dim=-1)
    return x_rot.flatten(-2)


class RotaryPositionalEmbedding(nn.Module):
    """
    Rotary Position Embedding (RoPE).

    Applies pairwise 2D rotation matrices to key and query vectors based on
    their absolute sequence positions.
    """

    def __init__(
        self,
        theta: float,
        d_k: int,
        max_seq_len: int,
        device: torch.device | None = None,
    ):
        """
        Construct the RoPE module and precompute frequency buffers.

        Args:
            theta (float): Base frequency scaling constant (e.g. 10000.0).
            d_k (int): Dimension of query and key vectors (must be even).
            max_seq_len (int): Maximum sequence length to precompute positions for.
            device (torch.device | None): Optional device to place precomputed buffers on.
        """
        super().__init__()
        self.theta = float(theta)
        self.d_k = d_k
        self.max_seq_len = max_seq_len

        # Inverse frequencies: theta^(-2k / d_k) for k in [0, d_k // 2)
        inv_freq = 1.0 / (
            self.theta ** (torch.arange(0, d_k, 2, device=device, dtype=torch.float32) / d_k)
        )

        # Positions t in [0, max_seq_len)
        t = torch.arange(max_seq_len, device=device, dtype=torch.float32)

        # Outer product to get angles for each (position, frequency_pair): shape (max_seq_len, d_k // 2)
        freqs = torch.outer(t, inv_freq)

        # Precompute cos and sin, expanding each frequency pair to cover consecutive elements
        cos = torch.cos(freqs).repeat_interleave(2, dim=-1)
        sin = torch.sin(freqs).repeat_interleave(2, dim=-1)

        # Register non-persistent buffers (omitted from state_dict checkpoints)
        self.register_buffer("cos_cached", cos, persistent=False)
        self.register_buffer("sin_cached", sin, persistent=False)

    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        """
        Apply Rotary Position Embedding to input tensor x.

        Args:
            x (torch.Tensor): Input query or key tensor of shape (..., seq_len, d_k).
            token_positions (torch.Tensor): Integer token positions tensor of shape (..., seq_len).

        Returns:
            torch.Tensor: Tensor of same shape as x with positional rotations applied.
        """
        token_positions = token_positions.long()

        # Slice precomputed cos and sin buffers by token_positions: shape (*token_positions.shape, d_k)
        cos = self.cos_cached[token_positions]
        sin = self.sin_cached[token_positions]

        # Match data type and device of input x
        cos = cos.to(dtype=x.dtype, device=x.device)
        sin = sin.to(dtype=x.dtype, device=x.device)

        # Unsqueeze extra singleton dimensions if x has additional batch/head dimensions
        while cos.ndim < x.ndim:
            cos = cos.unsqueeze(-3)
            sin = sin.unsqueeze(-3)

        # Pairwise rotation: x * cos + rotate_half(x) * sin
        return (x * cos) + (rotate_half(x) * sin)


# Aliases for flexible imports
RoPE = RotaryPositionalEmbedding
RotaryEmbedding = RotaryPositionalEmbedding
