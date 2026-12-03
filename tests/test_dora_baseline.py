import contextlib
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from peft import LoraConfig, PeftModel, get_peft_model

from train import build_output_dir, parse_args
from loraplusmseq.module_selection import CompensationModuleManager, set_lora_only_trainable
from loraplusmseq.seq_trainer import SequentialLoraPlusMTrainer


class TinyDoraModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(4, 3, bias=False)

    def forward(self, input_ids):
        logits = self.proj(input_ids)
        return SimpleNamespace(loss=logits.square().mean(), logits=logits)


class DoraBaselineTest(unittest.TestCase):
    def test_arguments_and_default_output_name(self):
        for enabled in (False, True):
            with patch("sys.argv", ["train.py", "--method", "lora", "--use_dora", str(enabled)]):
                args = parse_args()
            self.assertEqual(args.use_dora, enabled)
            self.assertIn("seq-dora" if enabled else "seq-lora", build_output_dir(args))
        for method in ("alpha", "static_random", "dynamic_random"):
            with self.subTest(method=method), patch("sys.argv", ["train.py", "--method", method, "--use_dora"]):
                with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                    parse_args()
                self.assertEqual(error.exception.code, 2)

    def test_magnitude_updates_and_adapter_merge(self):
        for optimizer_dtype in ("bf16", "fp32"):
            with self.subTest(optimizer_dtype=optimizer_dtype), tempfile.TemporaryDirectory() as tmp:
                torch.manual_seed(0)
                base = TinyDoraModel()
                base_state = {name: value.clone() for name, value in base.state_dict().items()}
                model = get_peft_model(base, LoraConfig(r=2, lora_alpha=2, target_modules=["proj"], use_dora=True))
                set_lora_only_trainable(model)
                manager = CompensationModuleManager(model, ["proj"], method="lora")
                manager.score_from_lora_grads = Mock(side_effect=AssertionError("DoRA must not compute module scores"))
                manager.set_module_phase = Mock(side_effect=AssertionError("DoRA must not replay modules"))
                magnitude = next(param for name, param in manager.lora_named_parameters() if "magnitude" in name)
                before = magnitude.detach().clone()
                inputs = torch.randn(3, 4)
                trainer = SequentialLoraPlusMTrainer(
                    model=model, train_dataset=[{"input_ids": row} for row in inputs],
                    data_collator=lambda rows: {"input_ids": torch.stack([row["input_ids"] for row in rows])},
                    module_manager=manager, output_dir=tmp, batch_size=1, gradient_accumulation_steps=1,
                    num_train_epochs=1, learning_rate=1e-2, module_learning_rate=1e-3,
                    weight_decay=0, warmup_steps=0, lr_scheduler_type="constant",
                    selection_interval=2, logging_steps=3, seed=0, bf16=False,
                    lora_optimizer_dtype=optimizer_dtype,
                )
                metrics = trainer.train()
                self.assertEqual(metrics["train_updates"], 3)
                self.assertFalse(torch.equal(before, magnitude))
                self.assertTrue(torch.isfinite(magnitude).all())
                torch.testing.assert_close(base.proj.base_layer.weight, base_state["proj.weight"], rtol=0, atol=0)
                model.eval()
                expected = model(inputs).logits.detach()
                adapter_path = Path(tmp) / "adapter"
                model.save_pretrained(adapter_path)
                self.assertTrue(json.loads((adapter_path / "adapter_config.json").read_text())["use_dora"])
                fresh_base = TinyDoraModel()
                fresh_base.load_state_dict(base_state)
                restored = PeftModel.from_pretrained(fresh_base, adapter_path).eval()
                torch.testing.assert_close(restored(inputs).logits, expected)
                merged = restored.merge_and_unload().eval()
                torch.testing.assert_close(merged(inputs).logits, expected)


if __name__ == "__main__":
    unittest.main()
