import json
from pathlib import Path
import tempfile
import unittest

import torch

from src.config import JebConfig
from src.decision import JebDecisionModel
from src.decision_data import (
    DecisionExample,
    format_candidate_text,
    load_jsonl_decision_dataset,
)
from src.jeb import Jeb
from train_decision import evaluate_decision, parse_args


class DecisionModelTests(unittest.TestCase):
    def _small_config(self):
        return JebConfig(
            vocab_size=32, hidden_size=16, num_layers=2, num_heads=4,
            intermediate_size=32, max_seq_len=32, embed_dim=8, dropout=0.0,
        )

    def test_load_mlm_backbone_and_checkpoint_roundtrip(self):
        cfg = self._small_config()
        mlm = Jeb(cfg).eval()
        decision = JebDecisionModel(cfg, head_hidden=12, pooling="mean").eval()
        decision.load_mlm_backbone(mlm.state_dict())
        self.assertTrue(torch.equal(
            decision.encoder.token_embeddings.weight,
            mlm.token_embeddings.weight,
        ))

        payload = decision.checkpoint_payload("fake-tokenizer")
        restored = JebDecisionModel.from_checkpoint(payload).eval()
        ids = torch.tensor([[1, 4, 5, 6, 2], [1, 7, 8, 0, 0]])
        attn = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
        with torch.no_grad():
            self.assertTrue(torch.equal(decision(ids, attn), restored(ids, attn)))

    def test_marker_pooling_and_padding_invariance(self):
        torch.manual_seed(0)
        cfg = self._small_config()
        for pooling in ("attn", "mean", "marker"):
            with self.subTest(pooling=pooling):
                model = JebDecisionModel(
                    cfg, head_hidden=12, pooling=pooling,
                    marker_token_id=9 if pooling == "marker" else None,
                ).eval()
                ids_a = torch.tensor([[1, 9, 4, 5, 0, 0]])
                ids_b = torch.tensor([[1, 9, 4, 5, 22, 23]])
                attn = torch.tensor([[1, 1, 1, 1, 0, 0]])
                with torch.no_grad():
                    self.assertTrue(torch.allclose(model(ids_a, attn), model(ids_b, attn), atol=1e-5))

    def test_layer_wise_lr_decay_param_groups(self):
        from train_decision import build_param_groups
        cfg = self._small_config()
        model = JebDecisionModel(cfg, head_hidden=8, pooling="attn")
        groups = build_param_groups(
            model, encoder_lr=1e-4, head_lr=1e-3, weight_decay=0.01, layer_decay=0.8,
        )
        lrs = sorted({round(g["base_lr"], 10) for g in groups})
        # Embedding (0.8^3), layer 0 (0.8^2), layer 1 (0.8^1), final_norm (1.0), head (1e-3)
        self.assertGreaterEqual(len(lrs), 4)
        self.assertAlmostEqual(lrs[-1], 1e-3)
        self.assertLess(lrs[0], 1e-4)

    def test_group_scores_variable_option_counts(self):
        flat = torch.tensor([1.0, 2.0, 3.0, 0.5, 4.5])
        grouped = JebDecisionModel.group_scores(flat, [3, 2])
        self.assertEqual(tuple(grouped.shape), (2, 3))
        self.assertEqual(grouped[0].tolist(), [1.0, 2.0, 3.0])
        self.assertEqual(grouped[1, :2].tolist(), [0.5, 4.5])
        self.assertTrue(torch.isneginf(grouped[1, 2]).item())
        from train_decision import listwise_cross_entropy
        loss = listwise_cross_entropy(grouped, torch.tensor([2, 1]), [3, 2], label_smoothing=0.05)
        self.assertTrue(torch.isfinite(loss).item())

    def test_jsonl_loader_and_evaluate_decision(self):
        rows = [
            {
                "state": "Rain outside",
                "question": "What should you bring?",
                "options": [
                    {"name": "umbrella", "description": "keeps you dry"},
                    {"name": "sunglasses", "description": None},
                ],
                "label": "umbrella",
            },
            {
                "state": "",
                "question": "Pick a number",
                "options": ["one", "two", "three"],
                "label": 2,
            },
        ]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.jsonl"
            path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
            examples = load_jsonl_decision_dataset(path)
        self.assertEqual(len(examples), 2)
        self.assertEqual(examples[0].label, 0)
        self.assertIn("umbrella: keeps you dry", examples[0].options[0])
        self.assertEqual(examples[1].label, 2)
        text = format_candidate_text(examples[0].state, examples[0].question, examples[0].options[0])
        self.assertIn("State:\nRain outside", text)
        self.assertIn("Option:\numbrella: keeps you dry", text)

        cfg = self._small_config()
        model = JebDecisionModel(cfg, head_hidden=8, pooling="mean")
        batch = {
            "input_ids": torch.tensor([[1, 2, 3], [1, 4, 5], [1, 6, 7], [1, 8, 9], [1, 10, 11]]),
            "attention_mask": torch.ones(5, 3, dtype=torch.long),
            "option_counts": [2, 3],
            "targets": torch.tensor([0, 2]),
            "sources": ["a", "b"],
        }
        metrics = evaluate_decision(model, [batch], torch.device("cpu"))
        self.assertEqual(metrics["examples"], 2)
        self.assertIn("a", metrics["per_source"])
        self.assertIn("b", metrics["per_source"])

    def test_train_decision_cli_defaults(self):
        args = parse_args([])
        self.assertEqual(args.pooling, "attn")
        self.assertIn("sciq", args.datasets)
        self.assertEqual(args.layer_decay, 0.9)
        self.assertEqual(args.epochs, 4)


if __name__ == "__main__":
    unittest.main()
