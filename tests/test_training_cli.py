import ast
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


TRAIN_SCRIPT = Path(__file__).resolve().parents[1] / "train_mlm.py"


class TrainingCliTests(unittest.TestCase):
    def parse_args(self, arguments):
        tree = ast.parse(TRAIN_SCRIPT.read_text(encoding="utf-8"))
        for index, node in enumerate(tree.body):
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "args"
                for target in node.targets
            ):
                tree.body = tree.body[:index + 1]
                break
        else:
            self.fail("Training script has no argument parsing")
        namespace = {}
        with patch.object(sys, "argv", [str(TRAIN_SCRIPT), *arguments]):
            exec(compile(tree, str(TRAIN_SCRIPT), "exec"), namespace)
        return namespace["args"]

    def test_defaults(self):
        args = self.parse_args([])
        self.assertEqual(args.token_budget, 500_000_000)
        self.assertEqual(args.batch_size, 32)
        self.assertEqual(args.lr, 8e-4)
        self.assertEqual(args.weight_decay, 0.05)
        self.assertEqual(args.warmup_ratio, 0.03)
        self.assertEqual(args.mask_prob, 0.30)
        self.assertEqual(args.grad_clip, 1.0)
        self.assertEqual(args.checkpoint_at, [])

    def test_overrides(self):
        args = self.parse_args([
            "--token-budget", "100000000", "--batch-size", "16",
            "--lr", "5e-4", "--mask-prob", "0.15",
            "--checkpoint-at", "50000000", "--checkpoint-at", "100000000",
        ])
        self.assertEqual(args.token_budget, 100_000_000)
        self.assertEqual(args.batch_size, 16)
        self.assertEqual(args.lr, 5e-4)
        self.assertEqual(args.mask_prob, 0.15)
        self.assertEqual(args.checkpoint_at, [50_000_000, 100_000_000])

    def test_help_without_training_setup(self):
        result = subprocess.run(
            [sys.executable, str(TRAIN_SCRIPT), "--help"],
            capture_output=True, text=True, timeout=30,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("--token-budget", result.stdout)
        self.assertIn("--batch-size", result.stdout)

    def test_invalid_values_exit_before_training(self):
        for option in ("--token-budget", "--batch-size"):
            for value in ("0", "-1", "abc"):
                with self.subTest(option=option, value=value):
                    result = subprocess.run(
                        [sys.executable, str(TRAIN_SCRIPT), option, value],
                        capture_output=True, text=True, timeout=30,
                    )
                    self.assertEqual(result.returncode, 2)
                    self.assertIn("must be a positive integer", result.stderr)
