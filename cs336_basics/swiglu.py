import math
import torch
import torch.nn as nn

from cs336_basics.linear import Linear

class SwiGLU(nn.Module):
    """
    SwiGLU Position-Wise Feed-Forward Network.

    Implements:
        FFN(x) = SwiGLU(x, W1, W2, W3) = W2( SiLU(W1 x) * W3 x )

    where:
        - W1 (w1): linear mapping from d_model to d_ff (gate branch)
        - W3 (w3): linear mapping from d_model to d_ff (up projection branch)
        - W2 (w2): linear mapping from d_ff to d_model (down projection)
        - SiLU(x) = x * sigmoid(x)
        - d_ff is set to ~ 8/3 * d_model rounded to the nearest multiple of 64
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """
        Construct the SwiGLU feed-forward network.

        Args:
            d_model (int): Input and output hidden dimension.
            d_ff (int | None): Inner feed-forward dimension. If None, calculated as
                               approximately 8/3 * d_model rounded to nearest multiple of 64.
            device (torch.device | None): Device to store parameters on.
            dtype (torch.dtype | None): Data type of parameters.
        """
        super().__init__()
        self.d_model = d_model

        if d_ff is None:
            raw_d_ff = (8.0 / 3.0) * d_model
            d_ff = int(64 * round(raw_d_ff / 64.0))

        self.d_ff = d_ff

        # W1: gate projection (d_model -> d_ff)
        self.w1 = Linear(d_model, d_ff, device=device, dtype=dtype)
        # W2: down projection (d_ff -> d_model)
        self.w2 = Linear(d_ff, d_model, device=device, dtype=dtype)
        # W3: up projection (d_model -> d_ff)
        self.w3 = Linear(d_model, d_ff, device=device, dtype=dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply position-wise SwiGLU feed-forward transformation.

        Args:
            x (torch.Tensor): Input tensor of shape (..., d_model).

        Returns:
            torch.Tensor: Transformed tensor of shape (..., d_model).
        """
        # Gate projection: W1 x
        gate = self.w1(x)
        # SiLU activation: SiLU(gate) = gate * sigmoid(gate)
        silu_gate = gate * torch.sigmoid(gate)
        # Up projection: W3 x
        up = self.w3(x)
        # Gated product
        hidden = silu_gate * up
        # Down projection: W2(hidden)
        out = self.w2(hidden)
        return out


# Alias names for flexible imports
PositionwiseFeedForward = SwiGLU
SwiGLUFeedForward = SwiGLU
