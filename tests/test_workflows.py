import json
import os
import socket
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import torch
from cache_workflows import (SharedPrefix, TokenSession, inspect_dynamic_generation,
                             matching_prefix, quantized_generation_options, tiny_model)
from prompt_cache import ask, cache_payload, usage_counters


class NativeCacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = tiny_model()

    def setUp(self):
        self.socket_guard = patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden"))
        self.socket_guard.start()
        self.addCleanup(self.socket_guard.stop)

    def test_dynamic_generate_cache_lags_final_token(self):
        result = inspect_dynamic_generation(self.model, [1, 4, 5], 4)
        self.assertEqual(result["total_tokens"], 7)
        self.assertEqual(result["cached_tokens"], 6)
        self.assertEqual(len(result["output_ids"]), 7)

    def test_cached_logits_equal_full_prefill(self):
        cached = TokenSession(self.model)
        cached.logits([1, 4, 5])
        actual = cached.logits([1, 4, 5, 6, 7])
        expected = TokenSession(self.model).logits([1, 4, 5, 6, 7])
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        self.assertEqual(cached.last_reused_tokens, 3)
        self.assertEqual(int(cached.cache.get_seq_length()), 5)

    def test_greedy_native_generate_parity(self):
        prompt = [1, 4, 5, 6]
        native = inspect_dynamic_generation(self.model, prompt, 5)["output_ids"]
        self.assertEqual(TokenSession(self.model).generate(prompt, 5), native)

    def test_multiturn_consumes_previous_final_token(self):
        cached = TokenSession(self.model)
        first = cached.generate([1, 4, 5], 3)
        self.assertEqual(cached.consumed, first[:-1])
        full = first + [7, 8]
        self.assertEqual(cached.generate(full, 4), TokenSession(self.model).generate(full, 4))
        self.assertEqual(cached.resets, 0)

    def test_mutated_prefix_resets_and_matches_fresh(self):
        cached = TokenSession(self.model)
        cached.logits([1, 4, 5, 6])
        actual = cached.logits([1, 4, 9, 6, 7])
        self.assertEqual(cached.resets, 1)
        self.assertEqual(cached.last_reused_tokens, 0)
        torch.testing.assert_close(actual, TokenSession(self.model).logits([1, 4, 9, 6, 7]))

    def test_shortened_prefix_resets(self):
        cached = TokenSession(self.model)
        cached.logits([1, 4, 5, 6])
        torch.testing.assert_close(cached.logits([1, 4]), TokenSession(self.model).logits([1, 4]))
        self.assertEqual(cached.resets, 1)

    def test_exact_repeat_does_not_append_duplicate_positions(self):
        cached = TokenSession(self.model)
        first = cached.logits([1, 4, 5])
        second = cached.logits([1, 4, 5])
        torch.testing.assert_close(first, second)
        self.assertEqual(int(cached.cache.get_seq_length()), 3)
        with torch.inference_mode():
            second.zero_()
        self.assertFalse(torch.equal(second, cached.last_logits))

    def test_static_branches_are_tensor_independent(self):
        shared = SharedPrefix(self.model, [1, 4, 5], capacity=32)
        left = shared.branch([1, 4, 5, 6])
        right = shared.branch([1, 4, 5, 7])
        self.assertNotEqual(left.cache.layers[0].keys.data_ptr(), right.cache.layers[0].keys.data_ptr())
        right_before = right.cache.layers[0].keys.clone()
        a = left.generate([1, 4, 5, 6], 3)
        torch.testing.assert_close(right.cache.layers[0].keys, right_before)
        b = right.generate([1, 4, 5, 7], 3)
        self.assertEqual(a, TokenSession(self.model).generate([1, 4, 5, 6], 3))
        self.assertEqual(b, TokenSession(self.model).generate([1, 4, 5, 7], 3))
        self.assertEqual(shared.cached_tokens, 3)

    def test_static_branch_rejects_nonmatching_token_prefix(self):
        shared = SharedPrefix(self.model, [1, 4, 5])
        for ids in ([1, 4], [1, 4, 9], [2, 4, 5, 6]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                shared.branch(ids)

    def test_injected_static_capacity_must_match_before_forward(self):
        from transformers import StaticCache
        cache = StaticCache(config=self.model.config, max_cache_len=4)
        with self.assertRaisesRegex(ValueError, "capacity must match"):
            TokenSession(self.model, cache=cache, capacity=8)
        self.assertEqual(int(cache.get_seq_length()), 0)

    def test_validation_before_cache_mutation(self):
        cached = TokenSession(self.model)
        cached.logits([1, 4])
        for ids in ([], [True], [32], [-1], "abc"):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                cached.logits(ids)
        self.assertEqual(cached.consumed, [1, 4])

    def test_context_and_static_capacity_guards(self):
        with self.assertRaises(ValueError):
            TokenSession(self.model).generate([1] * 128, 1)
        branch = SharedPrefix(self.model, [1, 4], capacity=4).branch([1, 4])
        with self.assertRaises(ValueError):
            branch.generate([1, 4, 5], 2)
        with self.assertRaises(ValueError):
            SharedPrefix(self.model, [1, 4], capacity=129)

    def test_prefilled_cache_injection_rejected(self):
        previous = TokenSession(self.model)
        previous.logits([1, 4, 5])
        with self.assertRaisesRegex(ValueError, "fresh empty"):
            TokenSession(self.model, cache=previous.cache)

    def test_quantized_options_config_only(self):
        from transformers import GenerationConfig
        options = quantized_generation_options(4, 16)
        config = GenerationConfig(**options)
        self.assertEqual(config.cache_config["nbits"], 4)
        self.assertEqual(config.cache_implementation, "quantized")
        with self.assertRaises(ValueError):
            quantized_generation_options(3)

    def test_exact_divergence(self):
        self.assertEqual(matching_prefix([1, 4, 5], [1, 4, 9]), 2)
        self.assertEqual(matching_prefix([1, 4], [1, 4, 5]), 2)
        self.assertEqual(matching_prefix([], [1]), 0)


class ProviderContracts(unittest.TestCase):
    def test_payload_stable_system_changing_question(self):
        one = cache_payload("MODEL_ID", "stable instructions", "question one")
        two = cache_payload("MODEL_ID", "stable instructions", "question two")
        self.assertEqual(one["system"], two["system"])
        self.assertNotIn("cache_control", one["messages"][0])
        self.assertEqual(one["system"][0]["cache_control"], {"type":"ephemeral"})

    def test_fake_client_usage(self):
        response = SimpleNamespace(usage=SimpleNamespace(cache_creation_input_tokens=17,
                                  cache_read_input_tokens=0, input_tokens=3, output_tokens=4))
        client = SimpleNamespace(messages=SimpleNamespace(create=Mock(return_value=response)))
        actual, usage = ask(client, "MODEL_ID", "stable", "question")
        self.assertIs(actual, response)
        self.assertEqual(usage["cache_creation_input_tokens"], 17)
        client.messages.create.assert_called_once_with(**cache_payload("MODEL_ID", "stable", "question"))

    def test_missing_usage_counters_remain_missing(self):
        self.assertIsNone(usage_counters({"usage":{"input_tokens":5}})["cache_read_input_tokens"])
        with self.assertRaises(ValueError):
            usage_counters({"usage":{"input_tokens":True}})

    def test_actual_sdk_with_mock_transport_never_uses_network(self):
        try:
            import anthropic
            import httpx
        except ImportError:
            self.skipTest("Optional Anthropic SDK not installed")
        requests = []
        def handler(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json={"id":"msg_fixture", "type":"message", "role":"assistant",
                "content":[{"type":"text", "text":"Synthetic fixture"}], "model":"MODEL_ID",
                "stop_reason":"end_turn", "stop_sequence":None,
                "usage":{"input_tokens":3, "output_tokens":2, "cache_creation_input_tokens":17, "cache_read_input_tokens":0}})
        with patch.object(socket.socket, "connect", side_effect=AssertionError("Network forbidden")):
            with anthropic.Anthropic(api_key="test-placeholder", http_client=httpx.Client(transport=httpx.MockTransport(handler))) as client:
                _, usage = ask(client, "MODEL_ID", "stable", "question")
        self.assertEqual(len(requests), 1)
        self.assertEqual(requests[0]["system"][0]["cache_control"], {"type":"ephemeral"})
        self.assertEqual(usage["cache_creation_input_tokens"], 17)


if __name__ == "__main__":
    unittest.main()
