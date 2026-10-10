import unittest
from unittest.mock import patch

import torch

from src.batch_calibration import _probe_batch_size, calibrate_batch_size
from src.config import JebConfig
from src.jeb import Jeb
from src.precision import autocast_dtype


class BatchCalibrationTests(unittest.TestCase):
    def setUp(self):
        self.model = Jeb(JebConfig(
            vocab_size=16, hidden_size=8, num_layers=1, num_heads=2,
            intermediate_size=16, max_seq_len=8,
        ))
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=1e-4)
        self.options = dict(seq_len=8, vocab_size=16, mask_token_id=9)

    def test_non_cuda_retains_fallback(self):
        with patch('src.batch_calibration._probe_batch_size') as probe:
            for device in ('cpu', 'mps'):
                self.assertEqual(calibrate_batch_size(
                    self.model, self.optimizer, torch.device(device),
                    fallback_batch_size=7, **self.options,
                ), 7)
            probe.assert_not_called()

    def test_invalid_settings(self):
        for options in (dict(memory_margin=0), dict(memory_margin=1),
                        dict(max_batch_size=0), dict(mask_token_id=16)):
            with self.assertRaises(ValueError):
                calibrate_batch_size(self.model, self.optimizer,
                                     torch.device('cpu'),
                                     **(self.options | options))

    def mock_search(self, probe, **options):
        with patch('torch.cuda.synchronize'), patch('torch.cuda.empty_cache'), \
             patch('torch.cuda.mem_get_info', return_value=(8 * 2**30, 10 * 2**30)), \
             patch('torch.cuda.memory_reserved', return_value=2**30), \
             patch('torch.cuda.reset_peak_memory_stats'), \
             patch('torch.cuda.device'), patch('torch.cuda.manual_seed'), \
             patch('torch.random.fork_rng'), \
             patch('src.batch_calibration._probe_batch_size', side_effect=probe):
            return calibrate_batch_size(
                self.model, self.optimizer, torch.device('cuda:0'),
                **self.options, **options,
            )

    def test_search_respects_memory_and_throughput_plateau(self):
        attempted = []

        def probe(*args):
            size = args[3]
            attempted.append(size)
            self.assertEqual(args[8], 8 * 2**30)
            return min(size, 4) * 100 if size <= 11 else None

        self.model.eval()
        self.assertEqual(self.mock_search(probe, max_batch_size=20), 4)
        self.assertIn(11, attempted)
        self.assertIn(12, attempted)
        self.assertFalse(self.model.training)

    def test_non_power_of_two_limit_is_probed(self):
        attempted = []

        def probe(*args):
            attempted.append(args[3])
            return args[3] * 100

        self.assertEqual(self.mock_search(probe, max_batch_size=7), 7)
        self.assertIn(7, attempted)
        self.assertLessEqual(max(attempted), 7)

    def test_probe_recovers_only_from_cuda_oom(self):
        arguments = (self.model, self.optimizer, torch.device('cpu'),
                     1, 8, 16, 9, None, 2**30)
        with patch.object(self.model, 'forward', side_effect=torch.cuda.OutOfMemoryError):
            self.assertIsNone(_probe_batch_size(*arguments))
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.assertFalse(self.optimizer.state)
        with patch.object(self.model, 'forward', side_effect=RuntimeError('bad kernel')):
            with self.assertRaisesRegex(RuntimeError, 'bad kernel'):
                _probe_batch_size(*arguments)

    def test_batch_one_failure_restores_mode(self):
        self.model.eval()
        with self.assertRaisesRegex(RuntimeError, 'batch size 1'):
            self.mock_search(lambda *args: None)
        self.assertFalse(self.model.training)

    def test_unrelated_error_is_not_swallowed(self):
        self.model.eval()
        with self.assertRaisesRegex(RuntimeError, 'unrelated'):
            self.mock_search(lambda *args: (_ for _ in ()).throw(RuntimeError('unrelated')))
        self.assertFalse(self.model.training)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA hardware required')
    def test_real_cuda_probes_preserve_training_state(self):
        device = torch.device('cuda')
        self.model.to(device).eval()
        # Preserve mixed train/eval modes, not just the root flag.
        self.model.mlm_head.train()
        modes = [module.training for module in self.model.modules()]
        weights = {key: value.clone() for key, value in self.model.state_dict().items()}
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state().clone()
        result = calibrate_batch_size(
            self.model, self.optimizer, device, max_batch_size=3,
            amp_dtype=autocast_dtype(device), **self.options,
        )
        self.assertTrue(1 <= result <= 3)
        self.assertEqual(modes, [module.training for module in self.model.modules()])
        self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(cuda_rng, torch.cuda.get_rng_state()))
        for key, value in self.model.state_dict().items():
            self.assertTrue(torch.equal(weights[key], value), key)
        self.assertFalse(self.optimizer.state)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))
        self.model.train()
        ids = torch.ones((result, 8), dtype=torch.long, device=device)
        prediction = torch.ones_like(ids, dtype=torch.bool)
        loss = torch.nn.functional.cross_entropy(
            self.model(ids, prediction_mask=prediction).float(), ids.flatten(),
        )
        loss.backward()
        self.optimizer.step()
        self.assertFalse(torch.equal(weights['mlm_bias'], self.model.mlm_bias))


if __name__ == '__main__':
    unittest.main()
