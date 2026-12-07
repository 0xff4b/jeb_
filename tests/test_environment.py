import unittest
from unittest.mock import patch

import datasets
import torch
import transformers

from src.config import JebConfig
from src.dataset import JebStreamingDataset, collate_batch
from src.jeb import Jeb
from src.masking import mask_tokens
from src.precision import autocast_dtype, cuda_autocast_dtype


class FakeSource:
    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        yield {"text": "example"}


class FakeTokenizer:
    sep_token_id = 2
    eos_token_id = None
    cls_token_id = 1

    def num_special_tokens_to_add(self, pair=False):
        return 2

    def __call__(self, text, **kwargs):
        return {"input_ids": [3, 4, 5, 6, 7, 8]}

    def get_special_tokens_mask(self, input_ids, already_has_special_tokens=False):
        return [int(token in (1, 2)) for token in input_ids]


class EnvironmentTests(unittest.TestCase):
    def test_training_precision_selection(self):
        with patch("torch.cuda.is_bf16_supported", return_value=True):
            self.assertEqual(cuda_autocast_dtype(torch.device("cuda")), torch.bfloat16)
        with patch("torch.cuda.is_bf16_supported", return_value=False):
            self.assertEqual(cuda_autocast_dtype(torch.device("cuda")), torch.float16)
        with patch("torch.cuda.is_bf16_supported", side_effect=AssertionError):
            self.assertIsNone(cuda_autocast_dtype(torch.device("mps")))
            self.assertIsNone(cuda_autocast_dtype(torch.device("cpu")))

    def test_mps_precision_selection(self):
        for supported, expected in ((True, torch.bfloat16), (False, torch.float16)):
            with patch("torch.backends.mps.is_macos_or_newer", return_value=supported) as check:
                self.assertEqual(autocast_dtype(torch.device("mps")), expected)
                check.assert_called_once_with(14, 0)
        self.assertIsNone(autocast_dtype(torch.device("cpu")))

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS hardware required")
    def test_mps_mixed_precision_training_step(self):
        device = torch.device("mps")
        dtype = autocast_dtype(device)
        model = Jeb(JebConfig(
            vocab_size=16, hidden_size=8, num_layers=1, num_heads=2,
            intermediate_size=16, max_seq_len=8,
        )).to(device).train()
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        scaler = torch.amp.GradScaler("mps", enabled=dtype == torch.float16)
        ids = torch.tensor([[1, 3, 4, 5, 6, 7, 8, 2]])
        special = (ids == 1) | (ids == 2)
        masked, labels = mask_tokens(ids, special, 9, vocab_size=16, mask_probability=1.0)
        masked, labels = masked.to(device), labels.to(device)
        prediction_mask = labels != -100
        before = model.mlm_bias.detach().clone()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("mps", dtype=dtype):
            logits = model(masked, torch.ones_like(masked), prediction_mask)
            loss = torch.nn.functional.cross_entropy(logits.float(), labels[prediction_mask])
        self.assertEqual(logits.dtype, dtype)
        self.assertTrue(torch.isfinite(loss).item())
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        self.assertFalse(torch.equal(before, model.mlm_bias))
        self.assertEqual(model.token_embeddings.weight.dtype, torch.float32)

    def test_default_model_parameter_budget_excludes_vocabulary(self):
        for vocab_size in (256, 50_368):
            with self.subTest(vocab_size=vocab_size), torch.device("meta"):
                model = Jeb(JebConfig(vocab_size=vocab_size))
                trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
                vocabulary = model.token_embeddings.weight.numel() + model.mlm_bias.numel()
                self.assertAlmostEqual(trainable - vocabulary, 32_000_000, delta=50_000)

    def test_model_initialization_and_embedding_normalization(self):
        torch.manual_seed(42)
        model = Jeb(JebConfig(
            vocab_size=256, hidden_size=32, num_layers=2, num_heads=4,
            intermediate_size=64, max_seq_len=32, embed_dim=16,
        ))
        for module in model.modules():
            if isinstance(module, (torch.nn.Embedding, torch.nn.Linear)):
                self.assertAlmostEqual(module.weight.std().item(), 0.02, delta=0.005)
                if isinstance(module, torch.nn.Linear) and module.bias is not None:
                    self.assertTrue(torch.equal(module.bias, torch.zeros_like(module.bias)))
            elif isinstance(module, (torch.nn.LayerNorm, torch.nn.RMSNorm)):
                self.assertTrue(torch.equal(module.weight, torch.ones_like(module.weight)))
                if hasattr(module, "bias") and module.bias is not None:
                    self.assertTrue(torch.equal(module.bias, torch.zeros_like(module.bias)))
        first, second = model.layers
        self.assertFalse(torch.equal(first.qkv.weight, second.qkv.weight))
        self.assertFalse(torch.equal(first.gate_up.weight, second.gate_up.weight))
        ids = torch.tensor([[1, 2, 3, 4]])
        embeddings = model.embed_proj(model.token_embeddings(ids))
        normalized = model.embedding_norm(embeddings)
        rms = normalized.pow(2).mean(-1).sqrt()
        self.assertTrue(torch.allclose(rms, torch.ones(1, 4), atol=5e-2))

    def test_padding_tokens_are_masked_in_attention(self):
        torch.manual_seed(0)
        model = Jeb(JebConfig(
            vocab_size=32, hidden_size=16, num_layers=2, num_heads=4,
            intermediate_size=32, max_seq_len=16, embed_dim=8,
        )).eval()
        ids_a = torch.tensor([[1, 5, 6, 7, 0, 0]])
        ids_b = torch.tensor([[1, 5, 6, 7, 19, 23]])
        attn = torch.tensor([[1, 1, 1, 1, 0, 0]])
        with torch.no_grad():
            out_a = model.encode(ids_a, attn)[:, :4]
            out_b = model.encode(ids_b, attn)[:, :4]
        self.assertTrue(torch.allclose(out_a, out_b, atol=1e-5))

    def test_model_checkpoint_roundtrip_and_tied_projection(self):
        config = JebConfig(
            vocab_size=16, hidden_size=8, num_layers=1, num_heads=2,
            intermediate_size=16, max_seq_len=8,
        )
        model = Jeb(config).eval()
        restored = Jeb(config).eval()
        restored.load_state_dict(model.state_dict())
        ids = torch.tensor([[1, 3, 4, 2]])
        mask = torch.tensor([[False, True, True, False]])
        with torch.no_grad():
            full = model(ids)
            selected = model(ids, prediction_mask=mask)
            self.assertTrue(torch.allclose(full[mask], selected, atol=1e-6))
            self.assertTrue(torch.equal(full, restored(ids)))
        with patch("src.jeb.F.linear", wraps=torch.nn.functional.linear) as linear:
            model(ids, prediction_mask=mask)
            self.assertIs(linear.call_args.args[1], model.token_embeddings.weight)

    def test_dependency_versions(self):
        self.assertEqual(torch.__version__.split("+")[0], "2.14.0")
        self.assertEqual(transformers.__version__, "5.17.0")
        self.assertEqual(datasets.__version__, "5.0.1")

    def test_mlm_corruption_branches_preserve_targets(self):
        ids = torch.tensor([[1, 3, 4, 5, 6, 7, 8, 10, 2]])
        original = ids.clone()
        special = (ids == 1) | (ids == 2)
        selected = torch.tensor([[0, 1, 1, 1, 1, 1, 1, 0, 0]], dtype=torch.float)
        corruption = torch.tensor([[0.0, 0.0, 0.799, 0.8, 0.899, 0.9, 0.999, 0.0, 0.0]])
        with patch("src.masking.torch.bernoulli", return_value=selected), \
             patch("src.masking.torch.rand_like", return_value=corruption), \
             patch("src.masking.torch.randint", return_value=torch.full_like(ids, 12)) as random:
            masked, labels = mask_tokens(ids, special, 9, vocab_size=16)
        self.assertTrue(torch.equal(masked, torch.tensor([[1, 9, 9, 12, 12, 7, 8, 10, 2]])))
        self.assertTrue(torch.equal(labels, torch.tensor([[-100, 3, 4, 5, 6, 7, 8, -100, -100]])))
        self.assertTrue(torch.equal(ids, original))
        random.assert_called_once_with(16, ids.shape, dtype=ids.dtype, device=ids.device)

    def test_mlm_fallback_never_selects_special_tokens(self):
        ids = torch.tensor([[1, 3, 2], [1, 2, 2]])
        special = (ids == 1) | (ids == 2)
        masked, labels = mask_tokens(ids, special, 9, vocab_size=16, mask_probability=0.0)
        self.assertTrue(torch.equal(labels, torch.tensor([[-100, 3, -100], [-100, -100, -100]])))
        self.assertTrue(torch.equal(masked[special], ids[special]))
        self.assertTrue(((masked >= 0) & (masked < 16)).all().item())

    def test_streaming_mlm_training_step(self):
        tokenizer = FakeTokenizer()
        dataset = JebStreamingDataset(
            FakeSource(), tokenizer, max_length=8,
            text_column="text", max_tokens=8,
        )
        chunks = list(dataset)
        self.assertEqual(len(chunks), 1)
        batch = collate_batch(chunks, pad_token_id=0)
        masked_ids, labels = mask_tokens(
            batch["input_ids"], batch["special_tokens_mask"],
            mask_token_id=9, vocab_size=16, mask_probability=1.0,
        )
        prediction_mask = labels != -100
        self.assertEqual(prediction_mask.sum().item(), 6)
        config = JebConfig(
            vocab_size=16, hidden_size=8, num_layers=1,
            num_heads=2, intermediate_size=16, max_seq_len=8,
        )
        model = Jeb(config)
        logits = model(masked_ids, batch["attention_mask"], prediction_mask)
        self.assertEqual(tuple(logits.shape), (6, 16))
        loss = torch.nn.functional.cross_entropy(logits, labels[prediction_mask])
        self.assertTrue(torch.isfinite(loss).item())
        loss.backward()
        self.assertIsNotNone(model.token_embeddings.weight.grad)
        with torch.no_grad():
            full_logits = model(batch["input_ids"], batch["attention_mask"])
        self.assertEqual(tuple(full_logits.shape), (1, 8, 16))


if __name__ == "__main__":
    unittest.main()
