import math
import torch
import torch.nn as nn


class Linear(nn.Module):
    """
    Custom Linear transformation module without bias for modern Transformer architectures.

    Performs the linear transformation:
        y = x @ W^T

    Where:
        - W is an nn.Parameter of shape (out_features, in_features)
        - x is an input tensor of shape (..., in_features)
        - y is an output tensor of shape (..., out_features)
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """
        Construct a linear transformation module.

        Args:
            in_features (int): Final dimension of the input tensor.
            out_features (int): Final dimension of the output tensor.
            device (torch.device | None): Device to store parameters on.
            dtype (torch.dtype | None): Data type of the parameters.
        """
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features

        # Construct and store parameter as W (not W^T) in an nn.Parameter
        self.W = nn.Parameter(
            torch.empty((out_features, in_features), device=device, dtype=dtype)
        )

        # Weight Initialization: Truncated Normal N(0, 2 / (in_features + out_features)) bounded in [-3std, 3std]
        std = math.sqrt(2.0 / (in_features + out_features))
        nn.init.trunc_normal_(self.W, mean=0.0, std=std, a=-3.0 * std, b=3.0 * std)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply the linear transformation to the input tensor.

        Args:
            x (torch.Tensor): Input tensor of shape (..., in_features).

        Returns:
            torch.Tensor: Transformed tensor of shape (..., out_features).
        """
        return x @ self.W.T


if __name__ == "__main__":
    # Sanity checks
    in_dim, out_dim = 16, 32
    layer = Linear(in_dim, out_dim)

    # Validate Parameter Shape & Type
    assert hasattr(layer, "W"), "Module must store weights in parameter 'W'"
    assert isinstance(layer.W, nn.Parameter), "W must be an instance of nn.Parameter"
    assert layer.W.shape == (out_dim, in_dim), f"Expected shape {(out_dim, in_dim)}, got {layer.W.shape}"

    # Test 3D Input (batch_size, sequence_length, in_features)
    x = torch.randn(2, 8, in_dim)
    output = layer(x)
    assert output.shape == (2, 8, out_dim), f"Expected shape (2, 8, 32), got {output.shape}"

    print("Linear module passed all local verification checks!")
