import torch
import torch.nn as nn


class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).

    Rescales activations along the hidden dimension (d_model) according to:
        RMSNorm(x_i) = (x_i / RMS(x)) * g_i

    where:
        RMS(x) = sqrt(1/d_model * sum(x_i^2) + eps)
        g_i is a learnable gain parameter initialized to 1.0.
    """

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-5,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """
        Construct the RMSNorm module.

        Args:
            d_model (int): Hidden dimension of the model.
            eps (float): Epsilon value for numerical stability. Default: 1e-5.
            device (torch.device | None): Device to store parameters on.
            dtype (torch.dtype | None): Data type of parameters.
        """
        super().__init__()
        self.d_model = d_model
        self.eps = eps

        # Learnable gain parameter initialized to ones
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    @property
    def g(self) -> nn.Parameter:
        return self.weight

    @g.setter
    def g(self, value: torch.Tensor | nn.Parameter):
        if not isinstance(value, nn.Parameter):
            value = nn.Parameter(value)
        self.weight = value

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Process an input tensor and return a normalized tensor of the same shape.

        Args:
            x (torch.Tensor): Input tensor of shape (..., d_model).

        Returns:
            torch.Tensor: Normalized tensor of shape (..., d_model).
        """
        in_dtype = x.dtype
        x_fp32 = x.to(torch.float32)

        # Compute RMS variance along the final dimension
        variance = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        rms = torch.sqrt(variance + self.eps)
        x_norm = x_fp32 / rms

        # Scale by learnable gain/weight parameter
        result = x_norm * self.weight

        return result.to(in_dtype)
