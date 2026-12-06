import math
import torch
import torch.nn as nn

# Import definitions from previous modules
from cs336_basics.linear import Linear
from cs336_basics.rope import RotaryPositionalEmbedding
from cs336_basics.scaled_dot_product_attention import scaled_dot_product_attention


class CausalSelfAttention(nn.Module):
    """
    Causal Multi-Head Self-Attention with Rotary Position Embedding (RoPE).

    Implements Equation (14) & Section 3.4.5:
        MultiHeadSelfAttention(x) = W_O * MultiHead(W_Q * x, W_K * x, W_V * x)
    with causal attention masking and RoPE positional rotations applied to Q and K.
    """

    def __init__(
        self,
        d_model: int,
        num_heads: int,
        max_seq_len: int = 2048,
        theta: float = 10000.0,
        rope: RotaryPositionalEmbedding | None = None,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ):
        """
        Construct Causal Multi-Head Self-Attention module.

        Args:
            d_model (int): Hidden dimension of input activations.
            num_heads (int): Number of attention heads.
            max_seq_len (int): Maximum context length for precomputing RoPE buffers.
            theta (float): RoPE frequency scaling parameter.
            rope (RotaryPositionalEmbedding | None): Optional shared RoPE module.
            device (torch.device | None): Device to store parameters on.
            dtype (torch.dtype | None): Data type of parameters.
        """
        super().__init__()
        if d_model % num_heads != 0:
            raise ValueError(f"d_model ({d_model}) must be divisible by num_heads ({num_heads}).")

        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads

        # Linear projections for Query, Key, Value, and Output
        self.q_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.k_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.v_proj = Linear(d_model, d_model, device=device, dtype=dtype)
        self.out_proj = Linear(d_model, d_model, device=device, dtype=dtype)

        # Shared or internal RoPE module
        if rope is not None:
            self.rope = rope
        else:
            self.rope = RotaryPositionalEmbedding(
                theta=theta, d_k=self.d_k, max_seq_len=max_seq_len, device=device
            )

    # Alias properties for alternative attribute naming conventions
    @property
    def w_q(self): return self.q_proj
    @property
    def w_k(self): return self.k_proj
    @property
    def w_v(self): return self.v_proj
    @property
    def w_o(self): return self.out_proj

    def _load_from_state_dict(
        self, state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        """
        Flexible state dict loader mapping common weight naming variations
        (e.g., q_proj, w_q, W_q, .weight, .W) to the module parameters.
        """
        prefix_mapping = [
            ("w_q.", "q_proj."),
            ("w_k.", "k_proj."),
            ("w_v.", "v_proj."),
            ("w_o.", "out_proj."),
            ("W_q.", "q_proj."),
            ("W_k.", "k_proj."),
            ("W_v.", "v_proj."),
            ("W_o.", "out_proj."),
            ("q.", "q_proj."),
            ("k.", "k_proj."),
            ("v.", "v_proj."),
            ("o.", "out_proj."),
        ]

        keys_to_remap = []
        for key in list(state_dict.keys()):
            if key.startswith(prefix):
                sub_key = key[len(prefix):]
                new_sub_key = sub_key
                for old_pfx, new_pfx in prefix_mapping:
                    if new_sub_key.startswith(old_pfx):
                        new_sub_key = new_pfx + new_sub_key[len(old_pfx):]
                        break

                # Remap .weight to .W for Linear parameters
                if new_sub_key.endswith(".weight"):
                    new_sub_key = new_sub_key[:-7] + ".W"

                if new_sub_key != sub_key:
                    keys_to_remap.append((key, prefix + new_sub_key))

        for old_k, new_k in keys_to_remap:
            state_dict[new_k] = state_dict.pop(old_k)
            if old_k in unexpected_keys:
                unexpected_keys.remove(old_k)

        super()._load_from_state_dict(
            state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
        )

    def forward(
        self,
        x: torch.Tensor,
        token_positions: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Forward pass for Causal Multi-Head Self-Attention.

        Args:
            x (torch.Tensor): Input activation tensor of shape (batch_size, seq_len, d_model).
            token_positions (torch.Tensor | None): Position IDs of shape (batch_size, seq_len) or (seq_len,).
                                                   If None, defaults to torch.arange(seq_len).

        Returns:
            torch.Tensor: Transformed tensor of shape (batch_size, seq_len, d_model).
        """
        batch_size, seq_len, _ = x.shape

        if token_positions is None:
            token_positions = torch.arange(seq_len, device=x.device)

        # 1. Linear projections -> (batch_size, seq_len, d_model)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x)

        # 2. Reshape and transpose to multi-head shape: (batch_size, num_heads, seq_len, d_k)
        q = q.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)

        # 3. Apply RoPE to query and key vectors
        q = self.rope(q, token_positions)
        k = self.rope(k, token_positions)

        # 4. Construct Causal Mask (lower triangular matrix of True)
        causal_mask = torch.tril(torch.ones((seq_len, seq_len), dtype=torch.bool, device=x.device))

        # 5. Compute Scaled Dot-Product Attention with Causal Mask
        attn_out = scaled_dot_product_attention(q, k, v, mask=causal_mask)

        # 6. Concatenate heads back to (batch_size, seq_len, d_model)
        attn_out = attn_out.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)

        # 7. Final output projection
        out = self.out_proj(attn_out)
        return out


# Aliases for flexible imports
MultiHeadSelfAttention = CausalSelfAttention
CausalMultiHeadSelfAttention = CausalSelfAttention
