"""在第一章目录运行 python -m unittest -v test_jiao_transformer。只需 PyTorch。"""

import unittest

import torch

from jiao_transformer import JiaoConfig, JiaoForCausalLM


def small_model(**options):
    config = JiaoConfig(
        vocab_size=16, hidden_size=32, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=16, rope_theta=10000.0, **options,
    )
    return JiaoForCausalLM(config).eval()


class TestJiaoTransformer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.ids = torch.tensor([3, 4, 5, 6, 7])

    @torch.no_grad()
    def test_shared_weight_reload(self):
        model = small_model()
        for missing in ("lm_head.weight", "model.embed_tokens.weight"):
            state = model.state_dict()
            del state[missing]
            loaded = small_model()
            # 模拟非持久缓冲区没有随权重恢复的情况。
            loaded.model.freqs_cos.zero_()
            loaded.model.freqs_sin.zero_()
            loaded.load_state_dict(state, strict=True)
            self.assertNotIn(missing, state)
            self.assertIs(loaded.lm_head.weight, loaded.model.embed_tokens.weight)
            torch.testing.assert_close(loaded.model.freqs_cos, model.model.freqs_cos)
            torch.testing.assert_close(loaded.model.freqs_sin, model.model.freqs_sin)
            torch.testing.assert_close(loaded(self.ids).logits, model(self.ids).logits)

    def test_separate_weights_and_strict_loading(self):
        model = small_model(tie_word_embeddings=False)
        state = model.state_dict()
        loaded = small_model(tie_word_embeddings=False)
        loaded.load_state_dict(state)
        self.assertIsNot(loaded.lm_head.weight, loaded.model.embed_tokens.weight)
        torch.testing.assert_close(loaded(self.ids).logits, model(self.ids).logits)
        with self.assertRaisesRegex(ValueError, "tie_word_embeddings=False"):
            small_model().load_state_dict(state)
        del state["lm_head.weight"]
        with self.assertRaises(RuntimeError):
            loaded.load_state_dict(state)
        del state["model.norm.weight"]
        with self.assertRaisesRegex(RuntimeError, "model.norm.weight"):
            small_model().load_state_dict(state)

    @torch.no_grad()
    def test_cached_chunks_match_full_sequence(self):
        batch = torch.stack([self.ids, self.ids.flip(0)])
        for flash in (False, True):
            model = small_model(flash_attn=flash)
            for ids in (self.ids, batch):
                expected = model(ids)
                self.assertIsNone(expected.cache)
                prefix = model(ids[..., :2], past_key_values=[(None, None)] * 2, use_cache=True)
                middle = model(ids[..., 2:4], cache=prefix.cache, use_cache=True)
                last = model(ids[..., 4:], past_key_values=middle.past_key_values, use_cache=True)
                self.assertIs(middle["cache"], middle.past_key_values)
                self.assertEqual(prefix.cache[0][0].size(-3), 2)
                self.assertEqual(last.cache[1][0].size(-3), 5)
                actual = torch.cat([prefix.logits, middle.logits, last.logits], dim=-2)
                torch.testing.assert_close(actual, expected.logits, atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_dynamic_cache_updates_each_layer(self):
        # 用最小实现验证外部缓存的调用约定，读者无需另外安装库。
        class Cache:
            def __init__(self):
                self.layers = {}

            def get_seq_length(self):
                return self.layers[0][0].size(-2) if self.layers else 0

            def update(self, key, value, layer_idx):
                if layer_idx in self.layers:
                    old_k, old_v = self.layers[layer_idx]
                    key = torch.cat([old_k, key], dim=-2)
                    value = torch.cat([old_v, value], dim=-2)
                self.layers[layer_idx] = (key, value)
                return key, value

        model = small_model()
        cache = Cache()
        model(self.ids[:3], cache=cache, use_cache=True)
        tail = model(self.ids[3:], past_key_values=cache, use_cache=True)
        self.assertIs(tail.cache, cache)
        for i in range(2):
            self.assertEqual(cache.layers[i][0].shape, (1, 2, 5, 8))
        torch.testing.assert_close(tail.logits, model(self.ids).logits[3:], atol=1e-5, rtol=1e-5)

    @torch.no_grad()
    def test_padding_and_causal_mask(self):
        ids = torch.tensor([[0, 0, 3, 4, 5], [3, 4, 5, 0, 0]])
        mask = ids != 0
        for flash in (False, True):
            model = small_model(flash_attn=flash)
            expected = model(self.ids[:3]).logits
            full = model(ids, attention_mask=mask).logits
            self.assertTrue(torch.isfinite(full).all())
            for i in range(2):
                torch.testing.assert_close(full[i, mask[i]], expected, atol=1e-5, rtol=1e-5)
            prefix = model(ids[:, :3], attention_mask=mask[:, :3], use_cache=True)
            tail = model(ids[:, 3:], cache=prefix.cache, attention_mask=mask)
            torch.testing.assert_close(tail.logits, full[:, 3:], atol=1e-5, rtol=1e-5)

    def test_fully_masked_attention_is_zero(self):
        for flash in (False, True):
            model = small_model(flash_attn=flash).model
            attention = model.layers[0].self_attn
            output, _ = attention(
                model.embed_tokens(self.ids), (model.freqs_cos, model.freqs_sin),
                attention_mask=torch.zeros_like(self.ids),
            )
            torch.testing.assert_close(output, torch.zeros_like(output))
            output.sum().backward()
            self.assertTrue(torch.isfinite(attention.q_proj.weight.grad).all())

    def test_invalid_cache_and_mask(self):
        model = small_model()
        with self.assertRaisesRegex(ValueError, "层数"):
            model(self.ids, past_key_values=[None])
        prefix = model(self.ids, use_cache=True)
        with self.assertRaisesRegex(ValueError, "历史长度"):
            model(self.ids[:1], cache=[prefix.cache[0], None])
        with self.assertRaisesRegex(ValueError, "attention_mask"):
            model(self.ids[:1], cache=prefix.cache, attention_mask=torch.ones(1))
        with self.assertRaisesRegex(ValueError, "max_position_embeddings"):
            model(self.ids.repeat(3), cache=prefix.cache)


if __name__ == "__main__":
    unittest.main()
