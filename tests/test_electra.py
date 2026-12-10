import unittest

import torch

from src.config import JebConfig
from src.decision import JebDecisionModel
from src.electra import JebElectra, default_generator_config, mask_for_electra
from train_electra import parse_args


class ElectraTests(unittest.TestCase):
    def test_electra_step_gdes_and_decision_compatibility(self):
        torch.manual_seed(0)
        disc_cfg = JebConfig(
            vocab_size=64, hidden_size=32, num_layers=2, num_heads=4,
            intermediate_size=64, max_seq_len=16, embed_dim=16,
        )
        gen_cfg = default_generator_config(disc_cfg)
        self.assertEqual(gen_cfg.embed_dim, disc_cfg.embed_dim)
        self.assertLess(gen_cfg.hidden_size, disc_cfg.hidden_size)

        electra = JebElectra(disc_cfg, gen_cfg)
        ids = torch.randint(3, 60, (2, 12))
        special = torch.zeros_like(ids, dtype=torch.bool)
        special[:, 0] = True
        special[:, -1] = True
        attn = torch.ones_like(ids)

        masked_ids, mask_pos = mask_for_electra(ids, special, mask_token_id=2, mask_probability=0.25)
        self.assertTrue((masked_ids[mask_pos] == 2).all().item())
        self.assertFalse((mask_pos & special).any().item())

        out = electra(ids, masked_ids, mask_pos, attention_mask=attn)
        self.assertTrue(torch.isfinite(out["loss"]).item())
        out["loss"].backward()

        # Discriminator MLM head is unused/frozen, RTD & encoder weights receive gradients.
        self.assertIsNone(electra.discriminator.mlm_bias.grad)
        self.assertIsNotNone(electra.discriminator.token_embeddings.weight.grad)
        self.assertIsNotNone(electra.generator.token_embeddings.weight.grad)

        # Exported discriminator weights load cleanly into JebDecisionModel.
        exported = electra.discriminator_state_dict()
        expected_emb = (
            electra.generator.token_embeddings.weight.detach()
            + electra.discriminator.token_embeddings.weight.detach()
        )
        self.assertTrue(torch.allclose(exported["token_embeddings.weight"], expected_emb))

        decision = JebDecisionModel(disc_cfg, head_hidden=16, pooling="attn")
        decision.load_mlm_backbone(exported)
        self.assertTrue(torch.equal(decision.encoder.token_embeddings.weight, expected_emb))

    def test_train_electra_cli_defaults(self):
        args = parse_args([])
        self.assertEqual(args.token_budget, 5_000_000_000)
        self.assertEqual(args.rtd_weight, 50.0)
        self.assertEqual(args.short_seq_prob, 0.15)


if __name__ == "__main__":
    unittest.main()
