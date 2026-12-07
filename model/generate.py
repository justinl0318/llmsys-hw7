from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp

from .config import ModelConfig
from .layers import precompute_rope_freqs
from .transformer import decode_step, prefill


def sample_next_token(
    logits: jax.Array,
    rng_key: jax.Array,
    temperature: float = 0.0,
    top_k: int = 0,
) -> jax.Array:
    """Sample the next token ID for each sequence in the batch.

    Args:
        logits: Unnormalized logits of shape [B, vocab_size].
        rng_key: JAX PRNG key.
        temperature: Sampling temperature. If <= 0.0, perform greedy argmax.
        top_k: If > 0 (and temperature > 0), restrict sampling to the top-k logits.

    Returns:
        Sampled token IDs of shape [B] (int32).
    """
    # BEGIN Part 5.1
    if temperature <= 0.0:
        return jnp.argmax(logits, axis=-1).astype(jnp.int32) # (B,)
    
    scaled_logits = logits.astype(jnp.float32) / temperature
    if 0 < top_k < logits.shape[-1]:
        top_logits, top_indices = jax.lax.top_k(scaled_logits, top_k) # shape = (B, top_k)
        # sampled: each element is an index within the top-k candidates, not the original vocabulary token ID
        sampled = jax.random.categorical(rng_key, top_logits, axis=-1) # (B,)
        return jnp.take_along_axis(
            top_indices, sampled[:, None], axis=-1
        ).squeeze(-1).astype(jnp.int32) # (B,)
        
    return jax.random.categorical(
        rng_key, scaled_logits, axis=-1
    ).astype(jnp.int32) # (B,)
        
    # END Part 5.1


@functools.partial(
    jax.jit,
    static_argnames=("config", "max_new_tokens", "temperature", "top_k"),
)
def generate(
    params: dict[str, Any],
    prompt_ids: jax.Array,
    prompt_mask: jax.Array,
    config: ModelConfig,
    max_new_tokens: int,
    rng_key: jax.Array,
    temperature: float = 0.0,
    top_k: int = 0,
) -> jax.Array:
    """End-to-end JIT-compiled prefill + jax.lax.scan batched decode.

    Args:
        params: Model parameter PyTree.
        prompt_ids: Left-padded prompt token IDs of shape [B, P] (int32).
        prompt_mask: Boolean/int mask of shape [B, P] (True/1 for real tokens).
        config: ModelConfig (static).
        max_new_tokens: Number of new tokens to generate (static, >= 1).
        rng_key: JAX PRNG key.
        temperature: Sampling temperature (static; <= 0.0 for greedy).
        top_k: Top-k cutoff (static; 0 disables top-k filtering).

    Returns:
        Generated token IDs of shape [B, max_new_tokens] (int32), excluding the prompt.
    """
    # BEGIN Part 5.2
    # init and run prefill
    B, P = prompt_ids.shape
    max_seq_len = P + max_new_tokens
    
    cos, sin = precompute_rope_freqs(max_seq_len, config.head_dim, config.rope_theta)
    
    logits, cache, cache_valid_mask, positions = prefill(
        params, prompt_ids, prompt_mask, config, max_seq_len, cos, sin
    ) # logits.shape: (B, P, vocab_size)
    
    # sample tokens
    # jax random keys do not automatically update after generating random numbers.
    # Reusing the same key with the same inputs produces the same result
    # Thus, we need to call split to create 2 new keys:
    # 1. sample_key: used to sample the current token
    # 2. rng_key: saved for generating new random keys in subsequent decoding steps
    rng_key, sample_key = jax.random.split(rng_key)
    
    first_token = sample_next_token(logits[:, -1, :], sample_key, temperature, top_k) # (B,)
    if max_new_tokens == 1:
        return first_token[:, None] # (B, 1)
    
    def body(carry, _):
        token, cache, valid_mask, positions, cache_index, rng_key = carry
        
        logits, cache, valid_mask = decode_step(
            params, token[:, None], positions, cache, 
            valid_mask, cache_index, cos, sin, config
        )
        
        rng_key, sample_key = jax.random.split(rng_key) # generate new key
        
        next_token = sample_next_token(logits[:, 0, :], sample_key, temperature, top_k)
        
        new_carry = (next_token, cache, valid_mask, positions + 1, cache_index + 1, rng_key)
        return new_carry, next_token
    
    initial_carry = (first_token, cache, cache_valid_mask, positions, jnp.asarray(P, dtype=jnp.int32), rng_key)
    
    # Generate remaining tokens
    # jax.lax.scan: works like a compiled loop
    _, remaining_tokens = jax.lax.scan(
        body, initial_carry, xs=None, length=max_new_tokens - 1
    ) # remaining_tokens.shape: (max_new_tokens - 1, B)
    
    # combine first token with remaining tokens
    return jnp.concatenate(
        [first_token[:, None], remaining_tokens.T],
        axis=1
    ).astype(jnp.int32) # (B, max_new_tokens)
    # END Part 5.2
