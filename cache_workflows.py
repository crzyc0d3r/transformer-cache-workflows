"""Real Transformers cache operations for one unpadded token sequence."""

import copy
import torch
from transformers import DynamicCache, StaticCache, LlamaConfig, LlamaForCausalLM


def token_ids(values, vocab_size):
    if not isinstance(values, (list, tuple)) or not values:
        raise ValueError("tokens must be a nonempty list or tuple")
    if any(type(x) is not int or not 0 <= x < vocab_size for x in values):
        raise ValueError("tokens must be integer IDs within the model vocabulary")
    return list(values)


def positive(value, name):
    if type(value) is not int or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return value


def matching_prefix(left, right):
    """Return the number of equal token IDs from the beginning."""
    for index, (a, b) in enumerate(zip(left, right)):
        if a != b:
            return index
    return min(len(left), len(right))


def tiny_model(seed=7):
    """Construct random CPU weights locally; never download a model/tokenizer."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        config = LlamaConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
                             num_hidden_layers=2, num_attention_heads=2,
                             num_key_value_heads=1, max_position_embeddings=128,
                             pad_token_id=0, bos_token_id=1, eos_token_id=None,
                             attention_dropout=0.0)
        config._attn_implementation = "eager"
        return LlamaForCausalLM(config).float().cpu().eval()


class TokenSession:
    """Track exactly which tokens have been consumed by a mutable native cache.

    Full input IDs are accepted; only an exact uncached suffix is forwarded.
    Editing or truncating the consumed prefix discards the entire cache.
    This single-sequence helper assumes an unchanged model in eval mode.
    """

    def __init__(self, model, cache=None, capacity=None):
        if model.training:
            raise ValueError("model must be in eval mode")
        self.model = model
        self.capacity = None if capacity is None else positive(capacity, "capacity")
        if self.capacity is not None and self.capacity > model.config.max_position_embeddings:
            raise ValueError("static capacity exceeds model context capacity")
        if cache is not None:
            if not isinstance(cache, (DynamicCache, StaticCache)) or int(cache.get_seq_length()) != 0:
                raise ValueError("injected cache must be a fresh empty DynamicCache or StaticCache")
            if isinstance(cache, StaticCache) != (self.capacity is not None):
                raise ValueError("static cache injection requires an explicit capacity")
            if isinstance(cache, StaticCache) and cache.get_max_cache_shape() != self.capacity:
                raise ValueError("injected static cache capacity must match the declared capacity")
        self.cache = cache if cache is not None else (DynamicCache() if self.capacity is None else
                     StaticCache(config=model.config, max_cache_len=self.capacity))
        self.consumed = []
        self.last_logits = None
        self.last_reused_tokens = 0
        self.resets = 0

    def _reset(self):
        self.cache = (DynamicCache() if self.capacity is None else
                      StaticCache(config=self.model.config, max_cache_len=self.capacity))
        self.consumed = []
        self.last_logits = None
        self.resets += 1

    @torch.inference_mode()
    def logits(self, full_tokens):
        ids = token_ids(full_tokens, self.model.config.vocab_size)
        if self.capacity is not None and len(ids) > self.capacity:
            raise ValueError("tokens exceed static cache capacity")
        if len(ids) > self.model.config.max_position_embeddings:
            raise ValueError("tokens exceed model context capacity")
        common = matching_prefix(self.consumed, ids)
        if common < len(self.consumed):
            self._reset()
        self.last_reused_tokens = len(self.consumed)
        if len(ids) == len(self.consumed):
            return self.last_logits.clone()
        start = len(self.consumed)
        device = next(self.model.parameters()).device
        suffix = torch.tensor([ids[start:]], device=device)
        output = self.model(input_ids=suffix,
                            attention_mask=torch.ones((1, len(ids)), dtype=torch.long, device=device),
                            cache_position=torch.arange(start, len(ids), device=device),
                            past_key_values=self.cache, use_cache=True)
        self.cache = output.past_key_values
        self.consumed = ids
        self.last_logits = output.logits[:, -1, :].detach().clone()
        return self.last_logits.clone()

    def generate(self, full_tokens, new_tokens=4):
        """Greedy fixed-count decoding; final sampled token is not yet cached."""
        ids = token_ids(full_tokens, self.model.config.vocab_size)
        count = positive(new_tokens, "new_tokens")
        limit = self.capacity or self.model.config.max_position_embeddings
        if len(ids) + count > limit:
            raise ValueError("prompt plus requested tokens exceeds capacity")
        for _ in range(count):
            next_token = int(self.logits(ids).argmax(dim=-1).item())
            ids.append(next_token)
        return ids


class SharedPrefix:
    """A prefilled StaticCache copied independently for each continuation."""

    def __init__(self, model, prefix, capacity=64):
        self.model = model
        self.prefix = token_ids(prefix, model.config.vocab_size)
        self.capacity = positive(capacity, "capacity")
        if self.capacity > model.config.max_position_embeddings:
            raise ValueError("static capacity exceeds model context capacity")
        cache = StaticCache(config=model.config, max_cache_len=self.capacity)
        self._base = TokenSession(model, cache, self.capacity)
        self._base.logits(self.prefix)

    def branch(self, full_tokens):
        ids = token_ids(full_tokens, self.model.config.vocab_size)
        if ids[:len(self.prefix)] != self.prefix:
            raise ValueError("branch input must retain the exact tokenized shared prefix")
        branch = TokenSession(self.model, capacity=self.capacity)
        branch.cache = copy.deepcopy(self._base.cache)
        branch.consumed = self.prefix.copy()
        branch.last_logits = self._base.last_logits.clone()
        return branch

    @property
    def cached_tokens(self):
        return int(self._base.cache.get_seq_length())


@torch.inference_mode()
def inspect_dynamic_generation(model, prompt, new_tokens=4):
    ids = token_ids(prompt, model.config.vocab_size)
    count = positive(new_tokens, "new_tokens")
    if len(ids) + count > model.config.max_position_embeddings:
        raise ValueError("requested generation exceeds context capacity")
    cache = DynamicCache()
    inputs = torch.tensor([ids], device=next(model.parameters()).device)
    output = model.generate(input_ids=inputs, attention_mask=torch.ones_like(inputs),
                            past_key_values=cache, max_new_tokens=count, do_sample=False,
                            pad_token_id=model.config.pad_token_id, eos_token_id=None)
    return {"prompt_tokens": len(ids), "output_ids": output[0].tolist(),
            "total_tokens": output.shape[1], "cached_tokens": int(cache.get_seq_length())}


def quantized_generation_options(nbits=4, residual_length=128):
    """Return documented generation options without initializing a backend."""
    if type(nbits) is not int or nbits not in {2, 4}:
        raise ValueError("Quanto supports this example's 2-bit or 4-bit cache")
    if type(residual_length) is not int or residual_length < 0:
        raise ValueError("residual_length must be a nonnegative integer")
    return {"cache_implementation": "quantized",
            "cache_config": {"backend": "quanto", "nbits": nbits,
                             "axis_key": 0, "axis_value": 0,
                             "q_group_size": 64, "residual_length": residual_length}}
