import torch
import torch.nn as nn


class Embedding(nn.Module):
    """
    Custom Embedding module for mapping integer token IDs to dense vectors.

    Performs embedding lookup by indexing into a parameter matrix W of shape
    (num_embeddings, embedding_dim).
    """

    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """
        Construct an embedding module.

        Args:
            num_embeddings (int): Size of the vocabulary.
            embedding_dim (int): Dimension of the embedding vectors (d_model).
            device (torch.device | None): Device to store the parameters on.
            dtype (torch.dtype | None): Data type of the parameters.
        """
        super().__init__()
        self.num_embeddings = num_embeddings
        self.embedding_dim = embedding_dim

        # Construct and store weight parameter as W of shape (num_embeddings, embedding_dim)
        self.W = nn.Parameter(
            torch.empty((num_embeddings, embedding_dim), device=device, dtype=dtype)
        )

        # Truncated normal initialization: N(mean=0.0, std=1.0) in [-3.0, 3.0]
        torch.nn.init.trunc_normal_(self.W, mean=0.0, std=1.0, a=-3.0, b=3.0)

    @property
    def weight(self) -> nn.Parameter:
        return self.W

    @weight.setter
    def weight(self, value: torch.Tensor | nn.Parameter):
        if not isinstance(value, nn.Parameter):
            value = nn.Parameter(value)
        self.W = value

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        """
        Lookup the embedding vectors for the given token IDs.

        Args:
            token_ids (torch.Tensor): Tensor of integer token IDs with shape (..., sequence_length).

        Returns:
            torch.Tensor: Embedded output tensor of shape (..., sequence_length, embedding_dim).
        """
        return self.W[token_ids]
