from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp

from .attention import gqa_attention, make_attention_mask
from .config import LayerKVCache, ModelConfig, ModelKVCache
from .kv_cache import init_kv_cache, update_kv_cache
from .layers import apply_rope, rms_norm, swiglu_mlp


def transformer_block(
    x: jax.Array,
    layer_params: dict[str, jax.Array],
    layer_cache: LayerKVCache,
    positions: jax.Array,
    cos: jax.Array,
    sin: jax.Array,
    cache_index: jax.Array | int,
    attn_mask: jax.Array,
    config: ModelConfig,
) -> tuple[jax.Array, LayerKVCache]:
    """Run one pre-norm LLaMA Transformer block with KV cache update.

    Args:
        x: Hidden states of shape [B, T, d_model].
        layer_params: Dictionary of weights for this layer.
        layer_cache: Existing LayerKVCache for this layer.
        positions: Token RoPE positions of shape [B, T] (int32).
        cos, sin: RoPE tables of shape [max_seq_len, head_dim // 2].
        cache_index: Scalar int32 start offset in the KV cache.
        attn_mask: Boolean mask of shape [B, 1, T, max_seq_len].
        config: ModelConfig.

    Returns:
        (out, new_layer_cache) where `out` has shape [B, T, d_model].
    """
    # BEGIN Part 4.1
    B, T, _= x.shape
    H = config.n_heads
    H_kv = config.n_kv_heads
    D = config.head_dim
    
    h = rms_norm(x, layer_params["attn_norm"])
    
    q = (h @ layer_params["w_q"]).reshape(B, T, H, D)
    k = (h @ layer_params["w_k"]).reshape(B, T, H_kv, D)
    v = (h @ layer_params["w_v"]).reshape(B, T, H_kv, D)
    
    q = apply_rope(q, positions, cos, sin)
    k = apply_rope(k, positions, cos, sin)
    
    new_layer_cache = update_kv_cache(layer_cache, k, v, cache_index)
    
    attn_out = gqa_attention(q, new_layer_cache.k, new_layer_cache.v, attn_mask) # (B, T, H, D)
    attn_out = attn_out.reshape(B, T, H * D) # (B, T, _)
    x = x + attn_out @ layer_params["w_o"]
    
    h = rms_norm(x, layer_params["mlp_norm"])
    x = x + swiglu_mlp(h, layer_params["w_gate"], layer_params["w_up"], layer_params["w_down"])
    return x, new_layer_cache
    # END Part 4.1


def prefill(
    params: dict[str, Any],
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    config: ModelConfig,
    max_seq_len: int,
    cos: jax.Array,
    sin: jax.Array,
) -> tuple[jax.Array, ModelKVCache, jax.Array, jax.Array]:
    """Run the compute-bound prefill phase over a left-padded prompt batch.

    Args:
        params: Model parameter PyTree.
        prompt_ids: Left-padded prompt token IDs of shape [B, P] (int32).
        prompt_mask: Boolean/int mask of shape [B, P] (True/1 for real tokens).
        config: ModelConfig.
        max_seq_len: Static maximum sequence length for the KV cache.
        cos, sin: RoPE tables of shape [max_seq_len, head_dim // 2].

    Returns:
        logits: Output logits of shape [B, P, vocab_size].
        cache: Populated ModelKVCache with prompts written to slots [0, P).
        cache_valid_mask: Boolean mask of shape [B, max_seq_len].
        next_positions: True RoPE position for the first decode token, shape [B, 1] (int32).

    Constraints:
        - Support left-padded prompts: real tokens of sequence b receive RoPE positions
          0, 1, ..., L_b - 1 (pad tokens receive 0), and `next_positions[b, 0] == L_b`.
        - Support both tied (`embed_tokens.T`) and untied (`lm_head`) output projections.
    """
    # BEGIN Part 4.2
    B, P = prompt_ids.shape
    prompt_mask = prompt_mask.astype(jnp.bool_)
    
    # ex: prompt_mask     = [F, F, T, T, T]
    # jnp.cumsum(...) - 1 = [0, 0, 1, 2, 3] - 1 = [-1, -1, 0, 1, 2]
    # jnp.maximum(...)    = [0, 0, 0, 1, 2]
    positions = jnp.maximum(
        jnp.cumsum(prompt_mask, axis=1, dtype=jnp.int32) - 1, 0
    )
    # next_positions: determine the ROPE position of the first generated token for each sequence
    next_positions = jnp.sum(prompt_mask, axis=1, keepdims=True, dtype=jnp.int32)
    
    x = params["embed_tokens"][prompt_ids] # (B, P, d_model)
    
    cache = init_kv_cache(config, B, max_seq_len, dtype=x.dtype)
    
    # extend `prompt_mask` from (B, P) to (B, max_seq_len) by marking all unfilled cache slots as invalid
    cache_valid_mask = jnp.pad(
        prompt_mask,
        ((0, 0), (0, max_seq_len - P))
    ) # (B, max_seq_len)
    
    attn_mask = make_attention_mask(cache_valid_mask, 0, P) # (B, 1, P, S)
    
    new_cache = []
    for layer_params, layer_cache in zip(params["layers"], cache):
        x, updated_cache = transformer_block(
            x,
            layer_params,
            layer_cache,
            positions,
            cos,
            sin,
            0,
            attn_mask,
            config
        )
        
        new_cache.append(updated_cache)
        
    cache = tuple(new_cache)
    
    x = rms_norm(x, params["final_norm"])
    
    if config.tie_word_embeddings: # reuse the input embedding matrix for the output projection
        logits = x @ params["embed_tokens"].T # (B, P, d_model) @ (d_model, vocab_size) = (B, P, vocab_size)
    else: # use a separate weight matrix
        logits = x @ params["lm_head"]
        
    return logits, cache, cache_valid_mask, next_positions    
    # END Part 4.2


def decode_step(
    params: dict[str, Any],
    token_ids: jax.Array,
    positions: jax.Array,
    cache: ModelKVCache,
    cache_valid_mask: jax.Array,
    cache_index: jax.Array | int,
    cos: jax.Array,
    sin: jax.Array,
    config: ModelConfig,
) -> tuple[jax.Array, ModelKVCache, jax.Array]:
    """Run one memory-bandwidth-bound autoregressive decode step (T = 1).

    Args:
        params: Model parameter PyTree.
        token_ids: Current input token IDs of shape [B, 1] (int32).
        positions: Per-sequence true RoPE positions of shape [B, 1] (int32).
        cache: Current ModelKVCache.
        cache_valid_mask: Boolean mask of shape [B, max_seq_len].
        cache_index: Scalar int32 write slot in the KV cache (P + step).
        cos, sin: RoPE tables of shape [max_seq_len, head_dim // 2].
        config: ModelConfig.

    Returns:
        logits: Next-token logits of shape [B, 1, vocab_size].
        new_cache: Updated ModelKVCache.
        new_cache_valid_mask: Updated boolean mask of shape [B, max_seq_len].

    Constraints:
        Marks column `cache_index` valid, writes single-token K/V at `cache_index`,
        and must trace only once under `@jax.jit` across consecutive decode steps.
    """
    # BEGIN Part 4.3
    x = params["embed_tokens"][token_ids] # (B, 1, d_model)
    
    # mark the position of the current token to be decoded as valid
    new_cache_valid_mask = cache_valid_mask.at[:, cache_index].set(True)
    
    attn_mask = make_attention_mask(new_cache_valid_mask, cache_index, 1)
    
    new_cache = []
    for layer_params, layer_cache in zip(params["layers"], cache):
        x, updated_cache = transformer_block(
            x,
            layer_params,
            layer_cache,
            positions,
            cos,
            sin,
            cache_index,
            attn_mask,
            config
        )
        
        new_cache.append(updated_cache)
        
    new_cache = tuple(new_cache)
    
    x = rms_norm(x, params["final_norm"])
    
    if config.tie_word_embeddings:
        logits = x @ params["embed_tokens"].T # (B, 1, vocab_size)
    else:
        logits = x @ params["lm_head"] # (B, 1, vocab_size)
    
    return logits, new_cache, new_cache_valid_mask
    # END Part 4.3
