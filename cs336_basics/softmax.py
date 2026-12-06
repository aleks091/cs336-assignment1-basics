import torch


def softmax(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """
    Applies the numerically stable softmax function to an input tensor along a specified dimension.

    Formula:
        softmax(v)_i = exp(v_i - max(v)) / sum_j exp(v_j - max(v))

    Args:
        x (torch.Tensor): Input tensor of arbitrary shape.
        dim (int): Dimension along which softmax will be computed (default: -1).

    Returns:
        torch.Tensor: Tensor of the same shape as x containing normalized probability distributions along dim.
    """
    # Subtract maximum value along dimension dim for numerical stability
    max_val = torch.max(x, dim=dim, keepdim=True).values
    exps = torch.exp(x - max_val)
    return exps / torch.sum(exps, dim=dim, keepdim=True)


# Function alias
run_softmax = softmax
