"""CPU-only checks. Run: python -B -m unittest discover -s tests -p test_baseline_optimization.py -v

Executes definition cells only. No dataset, study, training run, or result writes.
"""
import ast
import copy
import io
import json
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks/04_baseline_optimization.ipynb"
sys.path.insert(0, str(ROOT))
torch.set_num_threads(1)


def definitions():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    namespace = {"__name__": "optimization_test"}
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            source = "".join(cell["source"])
            compile(source, str(NOTEBOOK), "exec")
            if "definitions" in cell.get("metadata", {}).get("tags", []):
                exec(compile(source, str(NOTEBOOK), "exec"), namespace)
    return namespace


class OptimizationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if NOTEBOOK.exists():
            cls.ns = definitions()

    def setUp(self):
        self.assertTrue(NOTEBOOK.exists(), "The optimization notebook must be implemented.")
        self.cfg = dict(self.ns["SETTINGS"], image_size=16, base_channels=2)
        self.weights = torch.arange(1, 9, dtype=torch.float32)
        self.images = torch.rand(2, 3, 16, 16)
        self.targets = torch.arange(512).reshape(2, 16, 16) % 8
        self.targets[:, 0, 0] = 255

    def test_all_cells_compile_and_execution_is_disabled(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])
        self.assertFalse(self.ns["RUN_PREPARATION"])
        for flag in ["RUN_BENCHMARK", "RUN_SEARCH", "RUN_FINAL", "RUN_COMPARISON"]:
            self.assertFalse(self.ns[flag])
        self.assertEqual(self.ns["SETTINGS"]["min_delta"], 0.001)
        self.assertEqual(self.ns["PRUNER_SETTINGS"]["n_startup_trials"], 4)
        self.assertEqual(self.ns["PRUNER_SETTINGS"]["n_warmup_steps"], 2)
        self.assertNotIn("run_campaign", self.ns)
        self.assertEqual(self.ns["SETTINGS"]["image_size"], 256)
        self.assertEqual(self.ns["SETTINGS"]["base_channels"], 16)
        self.assertEqual(self.ns["SETTINGS"]["final_epochs"], 30)

    def test_weighted_ce_and_dice_match_manual_calculation(self):
        logits = torch.zeros(1, 8, 1, 3, requires_grad=True)
        targets = torch.tensor([[[0, 1, 255]]])
        ce = self.ns["segmentation_loss"](logits, targets, self.weights, "wce", 0.5)
        self.assertAlmostEqual(ce.item(), np.log(8), places=6)
        smooth = 1e-6
        dice_present = (0.25 + smooth) / (1.25 + smooth)
        dice_absent = smooth / (0.25 + smooth)
        expected_dice_loss = 1 - (2 * dice_present + 6 * dice_absent) / 8
        combined = self.ns["segmentation_loss"](logits, targets, self.weights, "wce_dice", 0.5)
        self.assertAlmostEqual(combined.item(), 0.5 * (np.log(8) + expected_dice_loss), places=6)
        combined.backward()
        self.assertTrue(torch.isfinite(logits.grad).all())
        self.assertEqual(logits.grad[..., 2].abs().sum().item(), 0)

    def test_ignored_pixels_do_not_change_loss(self):
        logits = torch.randn(1, 8, 1, 3, requires_grad=True)
        targets = torch.tensor([[[0, 1, 255]]])
        for loss_type in ["wce", "wce_dice"]:
            before = self.ns["segmentation_loss"](logits, targets, self.weights, loss_type, 0.5)
            changed = logits.detach().clone()
            changed[..., 2] = torch.randn(1, 8, 1) * 100
            after = self.ns["segmentation_loss"](changed, targets, self.weights, loss_type, 0.5)
            torch.testing.assert_close(before, after)

    def test_global_metrics_and_absent_class_policy(self):
        target = torch.tensor([[[0, 0, 1, 1, 255]]])
        prediction = torch.tensor([[[0, 1, 1, 1, 7]]])
        cm = self.ns["compute_confusion_matrix"](prediction, target)
        self.assertEqual(cm.sum().item(), 4)
        scores = self.ns["compute_metrics"](cm)
        self.assertAlmostEqual(scores.IoU.mean(), (0.5 + 2 / 3) / 2, places=6)
        self.assertTrue(scores.IoU.iloc[2:].isna().all())

    def test_epoch_ce_is_weight_aggregated_and_validation_is_read_only(self):
        class FixedModel(nn.Module):
            def forward(self, x):
                return x
        logits = torch.randn(3, 8, 2, 2)
        targets = torch.tensor([[[0, 0], [0, 255]], [[7, 7], [7, 7]], [[1, 2], [3, 4]]])
        expected = torch.nn.functional.cross_entropy(logits, targets, weight=self.weights, ignore_index=255)
        results = []
        for batch_size in [1, 3]:
            loader = DataLoader(TensorDataset(logits, targets), batch_size=batch_size)
            result = self.ns["validate"](FixedModel(), loader, self.weights, self.cfg, torch.device("cpu"))
            results.append(result)
            self.assertAlmostEqual(result["loss"], expected.item(), places=6)
        torch.testing.assert_close(results[0]["confusion"], results[1]["confusion"])

    def test_cpu_backward_and_all_ignored_batch_skips_update(self):
        model, optimizer, scaler = self.ns["new_components"](self.cfg, torch.device("cpu"))
        self.assertFalse(scaler.is_enabled())
        before = copy.deepcopy(model.state_dict())
        empty = DataLoader(TensorDataset(self.images, torch.full_like(self.targets, 255)), batch_size=2)
        with self.assertRaisesRegex(ValueError, "valid pixels"):
            self.ns["train_one_epoch"](model, empty, self.weights, optimizer, scaler, self.cfg, torch.device("cpu"))
        for key, value in before.items():
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)
        loader = DataLoader(TensorDataset(self.images, self.targets), batch_size=2)
        result = self.ns["train_one_epoch"](model, loader, self.weights, optimizer, scaler, self.cfg, torch.device("cpu"))
        self.assertTrue(np.isfinite(result["loss"]))
        self.assertFalse(torch.equal(before["output.weight"], model.state_dict()["output.weight"]))
        before = copy.deepcopy(model.state_dict())
        self.ns["validate"](model, loader, self.weights, self.cfg, torch.device("cpu"))
        for key, value in before.items():
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)

    def test_fresh_models_optimizers_scalers_and_seed(self):
        a, opt_a, scale_a = self.ns["new_components"](self.cfg, torch.device("cpu"))
        b, opt_b, scale_b = self.ns["new_components"](self.cfg, torch.device("cpu"))
        self.assertIsNot(opt_a, opt_b)
        self.assertIsNot(scale_a, scale_b)
        self.assertEqual(len(opt_b.state), 0)
        for x, y in zip(a.parameters(), b.parameters()):
            torch.testing.assert_close(x, y, rtol=0, atol=0)
            self.assertNotEqual(x.data_ptr(), y.data_ptr())
        for activation in ["relu", "leaky_relu", "silu"]:
            model, _, _ = self.ns["new_components"](dict(self.cfg, activation=activation), torch.device("cpu"))
            self.assertEqual(model(self.images).shape, (2, 8, 16, 16))

    def test_deadline_and_final_reserve(self):
        with self.assertRaises(TimeoutError):
            self.ns["check_deadline"](0)
        plan = self.ns["budget_plan"](self.ns["SETTINGS"], epoch_seconds=10, validation_seconds=2, remaining_seconds=7000)
        self.assertGreaterEqual(plan["final_reserve_seconds"], 30 * 10)
        self.assertEqual(plan["proposed_trials"], 16)
        smaller = self.ns["budget_plan"](self.ns["SETTINGS"], 100, 10, 7000)
        self.assertGreater(smaller["proposed_trials"], 0)
        self.assertLess(smaller["proposed_trials"], 16)
        self.assertEqual(self.ns["APPROVED_TRIALS"], 16)
        self.assertEqual(self.ns["budget_plan"](self.ns["SETTINGS"], 300, 10, 7000)["proposed_trials"], 0)
        model, optimizer, scaler = self.ns["new_components"](self.cfg, torch.device("cpu"))
        loader = DataLoader(TensorDataset(self.images, self.targets), batch_size=2)
        before = copy.deepcopy(model.state_dict())
        with self.assertRaises(TimeoutError):
            self.ns["train_one_epoch"](model, loader, self.weights, optimizer, scaler, self.cfg, torch.device("cpu"), deadline=0)
        for key, value in before.items():
            torch.testing.assert_close(value, model.state_dict()[key], rtol=0, atol=0)

    def test_approved_search_space(self):
        class RecordingTrial:
            def __init__(self):
                self.calls = {}
            def suggest_float(self, name, low, high, log):
                self.calls[name] = (low, high, log)
                return low
            def suggest_categorical(self, name, choices):
                self.calls[name] = choices
                return choices[0]
        trial = RecordingTrial()
        sampled = self.ns["sample_settings"](trial, self.ns["SETTINGS"])
        self.assertEqual(trial.calls, {
            "learning_rate": (1e-5, 0.003, True), "batch_size": [4, 8, 16, 32],
            "optimizer": ["Adam", "AdamW"], "weight_decay": [0.0, 0.0001, 0.001],
            "activation": ["relu", "leaky_relu", "silu"], "loss_type": ["wce", "wce_dice"]})
        self.assertEqual(sampled["image_size"], 256)
        self.assertEqual(sampled["base_channels"], 16)

    def test_training_weights_and_development_rows_only(self):
        loader = DataLoader(TensorDataset(self.images, self.targets), batch_size=2)
        counts, weights = self.ns["training_class_weights"](loader)
        expected_counts = torch.bincount(self.targets[self.targets != 255], minlength=8)
        torch.testing.assert_close(counts, expected_counts)
        expected = (counts.float() / counts.sum()).rsqrt()
        torch.testing.assert_close(weights, expected / expected.mean())
        text = 'split,region,image,mask\ntrain,a,a.png,a_mask.png\nvalidation,b,b.png,b_mask.png\ntest,DO_NOT_USE,secret,secret\n'
        with patch.object(Path, "open", return_value=io.StringIO(text)):
            pairs = self.ns["read_development_pairs"](Path("unused.csv"))
        self.assertEqual(set(pairs.split), {"train", "validation"})
        self.assertNotIn("DO_NOT_USE", pairs.region.to_list())

    def test_saved_baseline_strict_load_and_legacy_output_equivalence(self):
        legacy = {"torch": torch, "nn": nn}
        baseline = json.loads((ROOT / "notebooks/03_baseline_experiment.ipynb").read_text(encoding="utf-8"))
        for cell in baseline["cells"]:
            if cell["cell_type"] == "code":
                tree = ast.parse("".join(cell["source"]))
                for node in tree.body:
                    if isinstance(node, ast.ClassDef) and node.name in {"DoubleConv", "Down", "Up", "UNet"}:
                        exec(compile(ast.Module(body=[node], type_ignores=[]), "legacy", "exec"), legacy)
        # Trusted local project checkpoint: contains a NumPy scalar, not weights-only metadata.
        checkpoint = torch.load(ROOT / self.ns["BASELINE_CHECKPOINT"], map_location="cpu", weights_only=False)
        old_model = legacy["UNet"]().eval()
        new_model = self.ns["UNet"]().eval()
        old_model.load_state_dict(checkpoint["model"], strict=True)
        new_model.load_state_dict(checkpoint["model"], strict=True)
        generator = torch.Generator().manual_seed(42)
        sample = torch.rand(1, 3, 32, 32, generator=generator)
        with torch.inference_mode():
            old_output, new_output = old_model(sample), new_model(sample)
        torch.testing.assert_close(old_output, new_output, rtol=0, atol=0)
        self.assertTrue(torch.isfinite(new_output).all())
        table = pd.read_csv(ROOT / "results/models/baseline_experiment_best_validation_per_class.csv")
        self.assertAlmostEqual(float(checkpoint["val_miou"]), table.IoU.mean(), places=6)

    def test_disabled_notebook_opens_no_data_and_writes_nothing(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        namespace = {"__name__": "guard_test"}
        with patch.object(Path, "open", side_effect=AssertionError("Unexpected file access")), \
             patch.object(torch, "save", side_effect=AssertionError("Unexpected checkpoint write")), \
             patch("builtins.print"):
            for cell in notebook["cells"]:
                if cell["cell_type"] == "code":
                    exec(compile("".join(cell["source"]), str(NOTEBOOK), "exec"), namespace)

    def test_best_checkpoint_is_separate_from_early_stopping(self):
        loader = DataLoader(TensorDataset(self.images, self.targets), batch_size=2)
        records, saved = [], []
        scores = self.ns["compute_metrics"](torch.eye(8, dtype=torch.int64))
        results = [dict(loss=1.0, ce_loss=1.0, soft_dice_loss=0.5, miou=score,
                        dice=0.4, skipped_updates=0, scores=scores)
                   for score in [0.30, 0.3005, 0.299]]
        cfg = dict(self.cfg, patience=2)
        replacements = {
            "make_loaders": lambda *args: {"train": loader, "validation": loader},
            "write_row": lambda path, row: records.append((path.name, dict(row))),
        }
        with patch.dict(self.ns, replacements), \
             patch.object(Path, "mkdir"), patch.object(pd.DataFrame, "to_csv"), \
             patch.object(torch, "save", side_effect=lambda data, path: saved.append(data["epoch"])), \
             patch.dict(self.ns, {"validate": unittest.mock.Mock(side_effect=results)}):
            summary = self.ns["fit_run"](cfg, pd.DataFrame(), self.weights, torch.device("cpu"),
                                         Path("synthetic_run"), 5, None)
        self.assertEqual(summary["status"], "COMPLETE")
        self.assertEqual(summary["stop_reason"], "early_stopping")
        self.assertEqual(summary["epochs_completed"], 3)
        self.assertEqual(summary["best_epoch"], 2)
        self.assertEqual(saved, [1, 2])
        self.assertEqual([name for name, _ in records], ["history.csv"] * 3 + ["summary.csv"])

    def test_failures_record_reason_without_fake_scores(self):
        loader = DataLoader(TensorDataset(self.images, self.targets), batch_size=2)
        for error, reason in [(TimeoutError, "budget_interruption"),
                              (FloatingPointError, "numerical_failure"),
                              (torch.OutOfMemoryError, "out_of_memory"),
                              (KeyboardInterrupt, "user_interruption")]:
            with self.subTest(reason=reason):
                records = []
                replacements = {
                    "make_loaders": lambda *args: {"train": loader, "validation": loader},
                    "write_row": lambda path, row: records.append(dict(row)),
                    "train_one_epoch": unittest.mock.Mock(side_effect=error("synthetic failure")),
                }
                with patch.dict(self.ns, replacements), patch.object(Path, "mkdir"), patch.object(pd.DataFrame, "to_csv"):
                    with self.assertRaises(error):
                        self.ns["fit_run"](self.cfg, pd.DataFrame(), self.weights, torch.device("cpu"),
                                           Path("synthetic_failure"), 5, None)
                self.assertEqual(records[-1]["status"], "FAILED")
                self.assertEqual(records[-1]["stop_reason"], reason)
                self.assertEqual(records[-1]["epochs_completed"], 0)
                self.assertIsNone(records[-1]["best_val_miou"])

    def test_pruning_records_completed_epoch_before_raising(self):
        class TrialPruned(Exception):
            pass
        trial = types.SimpleNamespace(report=unittest.mock.Mock(), should_prune=lambda: True, set_user_attr=unittest.mock.Mock())
        loader = DataLoader(TensorDataset(self.images, self.targets), batch_size=2)
        records = []
        replacements = {
            "optuna": types.SimpleNamespace(TrialPruned=TrialPruned),
            "make_loaders": lambda *args: {"train": loader, "validation": loader},
            "write_row": lambda path, row: records.append((path.name, dict(row))),
        }
        with patch.dict(self.ns, replacements), patch.object(Path, "mkdir"), \
             patch.object(pd.DataFrame, "to_csv"), patch.object(torch, "save"):
            with self.assertRaises(TrialPruned):
                self.ns["fit_run"](self.cfg, pd.DataFrame(), self.weights, torch.device("cpu"),
                                   Path("synthetic_pruning"), 5, None, trial)
        self.assertEqual(records[0][0], "history.csv")
        self.assertEqual(records[-1][1]["status"], "PRUNED")
        self.assertEqual(records[-1][1]["stop_reason"], "median_pruning")
        self.assertEqual(records[-1][1]["epochs_completed"], 3)
        self.assertEqual(trial.report.call_count, 3)
        self.assertEqual(trial.report.call_args.args[1], 2)

    def test_short_benchmark_limits_batches(self):
        model, optimizer, scaler = self.ns["new_components"](self.cfg, torch.device("cpu"))
        loader = DataLoader(TensorDataset(self.images.repeat(4, 1, 1, 1), self.targets.repeat(4, 1, 1)), batch_size=2)
        result = self.ns["run_epoch"](model, loader, self.weights, self.cfg, torch.device("cpu"),
                                      optimizer=optimizer, scaler=scaler, max_batches=2)
        self.assertEqual(result["batches"], 2)
        self.assertEqual(result["confusion"].sum().item(), 2 * (self.targets != 255).sum().item())

    def test_nonfinite_loss_stops_before_update(self):
        model, optimizer, scaler = self.ns["new_components"](self.cfg, torch.device("cpu"))
        loader = DataLoader(TensorDataset(self.images * float("nan"), self.targets), batch_size=2)
        before = model.output.weight.detach().clone()
        with self.assertRaises(FloatingPointError):
            self.ns["train_one_epoch"](model, loader, self.weights, optimizer, scaler, self.cfg, torch.device("cpu"))
        torch.testing.assert_close(before, model.output.weight)

    def test_scaler_can_skip_an_overflow_then_recover(self):
        class Scaler:
            def __init__(self, always_skip=False):
                self.value, self.calls, self.always_skip = 1024, 0, always_skip
            def is_enabled(self):
                return True
            def scale(self, loss):
                return loss
            def get_scale(self):
                return self.value
            def step(self, optimizer):
                self.calls += 1
                self.skip = self.always_skip or self.calls == 1
                if not self.skip:
                    optimizer.step()
            def update(self):
                if self.skip:
                    self.value /= 2

        model, optimizer, _ = self.ns["new_components"](self.cfg, torch.device("cpu"))
        loader = DataLoader(TensorDataset(self.images.repeat(2, 1, 1, 1), self.targets.repeat(2, 1, 1)), batch_size=2)
        result = self.ns["run_epoch"](model, loader, self.weights, self.cfg, torch.device("cpu"),
                                      optimizer, Scaler())
        self.assertEqual(result["updates"], 1)
        self.assertEqual(result["skipped_updates"], 1)
        with self.assertRaisesRegex(FloatingPointError, "No successful optimizer updates"):
            self.ns["run_epoch"](model, loader, self.weights, self.cfg, torch.device("cpu"),
                                 optimizer, Scaler(always_skip=True))
        warmup = self.ns["run_epoch"](model, loader, self.weights, self.cfg, torch.device("cpu"),
                                      optimizer, Scaler(always_skip=True), max_batches=1)
        self.assertEqual(warmup["updates"], 0)  # The next benchmark batch can use the lower scale.

    def test_search_proposal_blocks_without_approval_and_clears_old_selection(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = next("".join(c["source"]) for c in notebook["cells"]
                      if c["cell_type"] == "code" and "".join(c["source"]).startswith("if RUN_SEARCH:"))
        namespace = dict(self.ns, RUN_SEARCH=True, APPROVED_TRIALS=16, optuna=object(),
                         benchmark_ready=True, deadline=self.ns["time"].monotonic() + 7000,
                         epoch_seconds=100, validation_seconds=10, selected={"old": True},
                         final_result={"status": "COMPLETE"})
        with self.assertRaisesRegex(RuntimeError, "approval"):
            exec(source, namespace)
        self.assertIsNone(namespace["selected"])
        self.assertIsNone(namespace["final_result"])

    def test_search_rerun_preserves_existing_results_and_selection(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = next("".join(c["source"]) for c in notebook["cells"]
                      if c["cell_type"] == "code" and "".join(c["source"]).startswith("if RUN_SEARCH:"))
        for csv_exists, trial_folders in [(True, []), (False, [Path("existing_run/trial_00")])]:
            with self.subTest(csv_exists=csv_exists):
                previous_study = object()
                selected, final_result = {"old": True}, {"status": "COMPLETE"}
                create_study = unittest.mock.Mock(side_effect=AssertionError("Must not create a new study"))
                fake_optuna = types.SimpleNamespace(
                    create_study=create_study,
                    samplers=types.SimpleNamespace(TPESampler=lambda **kwargs: None),
                    pruners=types.SimpleNamespace(MedianPruner=lambda **kwargs: None))
                namespace = dict(self.ns, RUN_SEARCH=True, APPROVED_TRIALS=16, optuna=fake_optuna,
                                 benchmark_ready=True, deadline=self.ns["time"].monotonic() + 7000,
                                 epoch_seconds=1, validation_seconds=1, run_dir=Path("existing_run"),
                                 study=previous_study, selected=selected, final_result=final_result)
                with patch.object(Path, "exists", return_value=csv_exists), \
                     patch.object(Path, "glob", return_value=iter(trial_folders)), \
                     patch.object(pd.DataFrame, "to_csv") as csv_write, \
                     patch.object(torch, "save") as checkpoint_write, \
                     patch.object(Path, "mkdir") as mkdir:
                    with self.assertRaisesRegex(RuntimeError, "already contains a search"):
                        exec(source, namespace)
                create_study.assert_not_called()
                csv_write.assert_not_called()
                checkpoint_write.assert_not_called()
                mkdir.assert_not_called()
                self.assertIs(namespace["study"], previous_study)
                self.assertIs(namespace["selected"], selected)
                self.assertIs(namespace["final_result"], final_result)

    def test_failed_benchmark_cannot_reuse_old_timings(self):
        notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        source = next("".join(c["source"]) for c in notebook["cells"]
                      if c["cell_type"] == "code" and "timings = []" in "".join(c["source"]))
        namespace = dict(self.ns, RUN_BENCHMARK=True, RUN_PREPARATION=True,
                         optuna=types.SimpleNamespace(__version__="mock"),
                         benchmark_ready=True, epoch_seconds=1, validation_seconds=1,
                         class_counts=torch.ones(8), class_weights=self.weights,
                         new_components=unittest.mock.Mock(side_effect=RuntimeError("synthetic benchmark failure")))
        with patch.object(Path, "mkdir"), patch.object(pd.DataFrame, "to_csv"), \
             patch.object(torch.cuda, "is_available", return_value=True), \
             patch.object(torch.cuda, "get_device_name", return_value="mock"), \
             patch.object(torch.cuda, "empty_cache"):
            with self.assertRaisesRegex(RuntimeError, "synthetic benchmark failure"):
                exec(source, namespace)
        self.assertFalse(namespace["benchmark_ready"])
        self.assertIsNone(namespace["epoch_seconds"])
        self.assertIsNone(namespace["validation_seconds"])


if __name__ == "__main__":
    unittest.main()
