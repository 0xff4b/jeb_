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
        masked, labels = mask_tokens(ids, special, 9, mask_probability=1.0)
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

    def test_dependency_versions(self):
        self.assertEqual(torch.__version__.split("+")[0], "2.14.0")
        self.assertEqual(transformers.__version__, "5.17.0")
        self.assertEqual(datasets.__version__, "5.0.1")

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
            mask_token_id=9, mask_probability=1.0,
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
