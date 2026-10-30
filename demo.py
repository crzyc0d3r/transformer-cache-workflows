"""Exercise real tiny-model cache tensors entirely offline."""

import json
import torch
from cache_workflows import (SharedPrefix, TokenSession, inspect_dynamic_generation,
                             quantized_generation_options, tiny_model, matching_prefix)
from prompt_cache import cache_payload


def smoke():
    torch.set_num_threads(1)
    model = tiny_model()
    prompt = [1, 4, 5, 6]
    dynamic = inspect_dynamic_generation(model, prompt, 4)
    session = TokenSession(model)
    first = session.generate(prompt, 3)
    next_turn = first + [7, 8]
    continued = session.generate(next_turn, 3)
    fresh = TokenSession(model).generate(next_turn, 3)
    shared = SharedPrefix(model, prompt)
    left, right = shared.branch(prompt + [9]), shared.branch(prompt + [10])
    left_result = left.generate(prompt + [9], 3)
    right_result = right.generate(prompt + [10], 3)
    before_reset = session.resets
    changed = next_turn.copy()
    changed[1] = 11
    changed_output = session.generate(changed, 2)
    reset_parity = changed_output == TokenSession(model).generate(changed, 2)
    return {"offline": True, "random_weights": True, "parameters": model.num_parameters(),
            "language_quality_or_performance_evidence": False,
            "dynamic_generation": dynamic,
            "continued_vs_fresh_equal": continued == fresh,
            "mutation_reset": session.resets == before_reset + 1,
            "mutation_vs_fresh_equal": reset_parity,
            "divergent_token_position": matching_prefix(next_turn, changed),
            "branches_independent": left.cache is not right.cache,
            "base_prefix_unchanged": shared.cached_tokens == len(prompt),
            "branch_outputs": [left_result, right_result],
            "quantized_config_only": quantized_generation_options(),
            "provider_payload_only": cache_payload("MODEL_ID", "Stable instructions " * 200,
                                                    "Changing question")["system"][0]["cache_control"]}


if __name__ == "__main__":
    print(json.dumps(smoke(), indent=2, allow_nan=False))
