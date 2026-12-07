from __future__ import annotations

import jax
import jax.numpy as jnp


def make_attention_mask(
    cache_valid_mask: jax.Array,
    cache_index: jax.Array | int,
    query_len: int,
) -> jax.Array:
    """Build a combined causal + valid-token boolean attention mask.

    Args:
        cache_valid_mask: Boolean mask of shape [B, max_seq_len] indicating which
            KV cache slots hold valid (non-pad, already-written) tokens.
        cache_index: Scalar int32 starting cache slot of the current queries.
        query_len: Static Python int T (number of query tokens in this step).

    Returns:
        Boolean attention mask of shape [B, 1, query_len, max_seq_len] where
        entry (b, 0, t, s) is True iff `cache_valid_mask[b, s]` is True and
        `s <= cache_index + t`.
    """
    # BEGIN Part 3.1
    max_seq_len = cache_valid_mask.shape[1]
    
    key_positions = jnp.arange(max_seq_len) # (S,)
    query_positions = cache_index + jnp.arange(query_len) # (T,)
    # ex: max_seq_len = 6, cache_index = 2, query_len = 3
    # key_positions = [0, 1, 2, 3, 4, 5]
    # query_positions = [2, 3, 4]
    # causal_mask = 
    #          K0 K1 K2 K3 K4 K5
    # Q2        T  T  T  F  F  F
    # Q3        T  T  T  T  F  F
    # Q4        T  T  T  T  T  F
    causal_mask = (key_positions[None, :] <= query_positions[:, None]) # (T, S)
    
    return (
        cache_valid_mask[:, None, None, :] # (B, 1, 1, S)
        & causal_mask[None, None, :, :] # (1, 1, T, S)
    ) # (B, 1, T, S), the second dim is for broadcasting to the number of attention heads
    # END Part 3.1


def gqa_attention(
    q: jax.Array,
    k_cache: jax.Array,
    v_cache: jax.Array,
    attn_mask: jax.Array,
) -> jax.Array:
    """Grouped-Query Attention over a static-shape KV cache.

    Args:
        q: Query tensor of shape [B, T, n_heads, head_dim].
        k_cache: Key cache of shape [B, max_seq_len, n_kv_heads, head_dim].
        v_cache: Value cache of shape [B, max_seq_len, n_kv_heads, head_dim].
        attn_mask: Boolean mask of shape [B, 1, T, max_seq_len] (True = attend).

    Returns:
        Attention output of shape [B, T, n_heads, head_dim] with dtype `q.dtype`.

    Constraints:
        - Group query heads so each KV head serves `n_heads // n_kv_heads` query heads
          without copying `k_cache` or `v_cache`.
        - Compute attention scores and softmax in float32.
        - Masked-out slots must have zero effect on outputs, and all-masked query rows
          (from left-padding) must produce finite values (no NaN/Inf).
    """
    # BEGIN Part 3.2
    B, T, H, D = q.shape
    H_kv = k_cache.shape[2] # num of groups
    G = H // H_kv # size of each group
    
    q_grouped = q.reshape(B, T, H_kv, G, D) # (B, T, H_kv, G, D)
    scores = jnp.einsum(
        "btkgd,bskd->bkgts",
        q_grouped,
        k_cache,
        preferred_element_type=jnp.float32
    ) / jnp.sqrt(D) # (B, H_kv, G, T, S)
    
    mask = attn_mask[:, :, None, :, :] # (B, 1, 1, T, S)
    scores = jnp.where(mask, scores, jnp.finfo(jnp.float32).min)
    probs = jax.nn.softmax(scores, axis=-1)
    
    out = jnp.einsum(
        "bkgts,bskd->btkgd",
        probs,
        v_cache
    ) # (B, T, H_kv, G, D)
    
    out = out.reshape(B, T, H, D).astype(q.dtype) # (B, T, H, D)
    return out
    # END Part 3.2
