import math
import unittest
from unittest.mock import patch

import torch

from src.config import JebConfig
from src.jeb import Jeb
from validate_mlm import evaluate, parse_args


class FixedModel(torch.nn.Module):
    def forward(self, input_ids, attention_mask, prediction_mask):
        return torch.tensor([[0., 2., 0.], [2., 0., 0.]], device=input_ids.device)[
            :prediction_mask.sum().item()
        ]


class ValidationTests(unittest.TestCase):
    def test_token_weighted_metrics_and_mask_only_accuracy(self):
        model = FixedModel().train()
        batch = {
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.ones(1, 2, dtype=torch.long),
            "special_tokens_mask": torch.zeros(1, 2, dtype=torch.bool),
        }
        short = {key: value[:, :1] for key, value in batch.items()}
        with patch("validate_mlm.mask_tokens", side_effect=[
            (torch.tensor([[0, 2]]), torch.tensor([[1, 2]])),
            (torch.tensor([[0]]), torch.tensor([[1]])),
        ]):
            metrics = evaluate(model, [batch, short], 0, 3, "cpu")
        self.assertAlmostEqual(metrics["mlm_loss"], math.log(math.exp(2) + 2) - 4 / 3, places=6)
        self.assertAlmostEqual(metrics["target_accuracy"], 2 / 3)
        self.assertEqual(metrics["mask_token_accuracy"], 1.0)
        self.assertEqual(metrics["prediction_targets"], 3)
        self.assertEqual(metrics["tokens"], 3)
        self.assertTrue(model.training)

    def test_repeatable_masking_rng_and_batch_limit(self):
        model = Jeb(JebConfig(
            vocab_size=16, hidden_size=8, num_layers=1, num_heads=2,
            intermediate_size=16, max_seq_len=8,
        )).eval()
        ids = torch.tensor([[1, 3, 4, 5, 6, 7, 8, 2]])
        batch = {
            "input_ids": ids,
            "attention_mask": torch.ones_like(ids),
            "special_tokens_mask": (ids == 1) | (ids == 2),
        }
        state = torch.random.get_rng_state().clone()
        first = evaluate(model, [batch, batch], 9, 16, "cpu", max_batches=1)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
        second = evaluate(model, [batch, batch], 9, 16, "cpu", max_batches=1)
        self.assertEqual(first, second)
        self.assertEqual(first["batches"], 1)
        self.assertFalse(model.training)

    def test_empty_and_padding_only_data_fail(self):
        model = FixedModel().train()
        for loader in ([], [{
            "input_ids": torch.tensor([[1, 2]]),
            "attention_mask": torch.zeros(1, 2, dtype=torch.long),
            "special_tokens_mask": torch.zeros(1, 2, dtype=torch.bool),
        }]):
            with self.assertRaisesRegex(RuntimeError, "no maskable"):
                evaluate(model, loader, 0, 3, "cpu")
            self.assertTrue(model.training)

    def test_cli_requires_explicit_validation_data(self):
        for argv in ([], ["--dataset", "example"],
                     ["--text-file", "heldout.txt", "--batch-size", "0"]):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                parse_args(argv)
        args = parse_args(["--dataset", "example", "--split", "validation"])
        self.assertEqual(args.split, "validation")


if __name__ == "__main__":
    unittest.main()
