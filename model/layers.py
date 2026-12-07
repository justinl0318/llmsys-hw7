from __future__ import annotations

import jax
import jax.numpy as jnp


def precompute_rope_freqs(
    max_seq_len: int,
    head_dim: int,
    theta: float = 10000.0,
) -> tuple[jax.Array, jax.Array]:
    """Precompute RoPE cosine and sine tables in float32.

    Returns:
        (cos, sin), each of shape [max_seq_len, head_dim // 2] in float32.
    """
    half_dim = head_dim // 2
    inv_freq = 1.0 / (theta ** (jnp.arange(0, half_dim, dtype=jnp.float32) * 2.0 / head_dim))
    positions = jnp.arange(max_seq_len, dtype=jnp.float32)
    angles = jnp.outer(positions, inv_freq)  # [max_seq_len, head_dim // 2]
    return jnp.cos(angles), jnp.sin(angles)


def rms_norm(x: jax.Array, weight: jax.Array, eps: float = 1e-6) -> jax.Array:
    """Root Mean Square Layer Normalization.

    Args:
        x: Input activations of shape [..., d_model].
        weight: Scale parameter of shape [d_model].
        eps: Small constant for numerical stability.

    Returns:
        Normalized activations of shape [..., d_model] with the same dtype as `x`.

    Constraints:
        Accumulate normalization in float32 and cast back to `x.dtype` (preserving bfloat16).
    """
    # BEGIN Part 1.1
    x_fp32 = x.astype(jnp.float32) # (B, T, d_model)
    rms = jnp.sqrt(jnp.mean(x_fp32 ** 2, axis=-1, keepdims=True) + eps) # (B, T, 1)
    out = (x_fp32 / rms) * weight
    return out.astype(x.dtype)
    # END Part 1.1


def apply_rope(
    x: jax.Array,
    positions: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
) -> jax.Array:
    """Apply Rotary Position Embeddings (rotate-half convention) to Q or K.

    Args:
        x: Tensor of shape [B, T, H, head_dim].
        positions: Integer token positions of shape [B, T] (int32).
        cos: Precomputed cosines of shape [max_seq_len, head_dim // 2] (float32).
        sin: Precomputed sines of shape [max_seq_len, head_dim // 2] (float32).

    Returns:
        Rotated tensor of shape [B, T, H, head_dim] with the same dtype as `x`.

    Constraints:
        Compute rotation in float32; preserve `x.dtype`, vector norms, and
        relative-position inner products.
    """
    # BEGIN Part 1.2
    # ROPE:
    # 1. different token positions rotate the vectors by different angles
    # 2. different dimension pairs rotate at different speeds
    # cos[positions]: each integer in `positions` is replaced by a vector of length D/2 => (B, T, D/2)
    c = cos[positions][:, :, None, :] # (B, T, 1, D/2)
    s = sin[positions][:, :, None, :] # (B, T, 1, D/2)
    
    # split the vector into two halves
    x_fp32 = x.astype(jnp.float32)
    x1, x2 = jnp.split(x_fp32, 2, axis=-1) # x1.shape = x2.shape = (B, T, H, D/2)
    
    # rotate the vector
    # ex: suppose the vector is x = [1, 2, 3, 4, 5, 6]
    # 1. split it into two halves => x1 = [1, 2, 3], x2 = [4, 5, 6].
    # 2. rotate 3 independent 2D pairs: (1, 4) by angle theta_0, (2, 5) by angle theta_1, (3, 6) by angle theta_2
    # 
    # Formula for rotating a 2D vector (a, b) by angle theta:
    # - a' = a cos(theta) - b sin(theta)
    # - b' = b cos(theta) + a sin(theta)
    #
    # => we get
    # - y1 = x1 cos - x2 sin
    # - y2 = x2 cos + x1 sin
    y1 = x1 * c - x2 * s
    y2 = x2 * c + x1 * s
    
    return jnp.concatenate([y1, y2], axis=-1).astype(x.dtype)
    # END Part 1.2


def swiglu_mlp(
    x: jax.Array,
    w_gate: jax.Array,
    w_up: jax.Array,
    w_down: jax.Array,
) -> jax.Array:
    """SwiGLU feed-forward network: (SiLU(x @ W_gate) * (x @ W_up)) @ W_down.

    Args:
        x: Input activations of shape [B, T, d_model].
        w_gate: Gate projection of shape [d_model, d_ff].
        w_up: Up projection of shape [d_model, d_ff].
        w_down: Down projection of shape [d_ff, d_model].

    Returns:
        Output activations of shape [B, T, d_model].
    """
    # BEGIN Part 1.3
    # SWIGLU: y = (SILU(x W_gate) * (x W_up)) W_down
    # - the gate `W_gate` controls how much information from each hidden feature passes through
    gate = jax.nn.silu(x @ w_gate)
    up = x @ w_up
    return (gate * up) @ w_down
    # END Part 1.3
