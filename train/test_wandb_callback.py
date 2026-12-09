"""Regression checks for end-of-training W&B curves, without GPU or W&B access.

Run after setup: python train/test_wandb_callback.py
The functions under test are extracted from the actual vendored source so
the test runs with NumPy alone, without importing training or cloud services.
"""
import ast
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def load_functions(path, names, namespace):
    source = ast.parse(path.read_text(encoding="utf-8"))
    functions = [node for node in source.body if isinstance(node, ast.FunctionDef) and node.name in names]
    assert {node.name for node in functions} == set(names)
    exec(compile(ast.Module(body=functions, type_ignores=[]), str(path), "exec"), namespace)


class WandbCurveTests(unittest.TestCase):
    def setUp(self):
        self.run = SimpleNamespace(id="test", log=Mock(), log_artifact=Mock(), finish=Mock())
        self.artifact = SimpleNamespace(add_file=Mock())
        self.wb = SimpleNamespace(run=self.run, Artifact=Mock(return_value=self.artifact), log=Mock(),
                                  Table=Mock(), plot=SimpleNamespace(line=Mock()))
        self.logger = SimpleNamespace(warning=Mock())
        self.table = Mock(side_effect=lambda x, y, classes, *args: {"x": x, "y": y, "classes": classes})
        self.namespace = {"wb": self.wb, "LOGGER": self.logger, "_custom_table": self.table, "_log_plots": Mock()}
        load_functions(ROOT/"vendor/ultralytics/ultralytics/utils/callbacks/wb.py",
                       ["_plot_curve", "on_train_end"], self.namespace)

    def test_actual_plot_disabled_metrics_allow_checkpoint_logging_and_finish(self):
        metrics_namespace = {"np": np, "Path": Path}
        load_functions(ROOT/"vendor/ultralytics/ultralytics/utils/metrics.py",
                       ["smooth", "compute_ap", "ap_per_class"], metrics_namespace)
        results = metrics_namespace["ap_per_class"](
            np.ones((2, 10), dtype=bool), np.array([0.9, 0.8]),
            np.array([0, 1]), np.array([0, 1]), plot=False, names={0: "blue", 1: "yellow"},
        )
        x, pr = results[10], results[11]
        self.assertEqual(pr.size, 0)  # Reproduce the real plots=False input, not a synthetic shape.
        curves = [[x, pr, "Recall", "Precision"],
                  [x, results[9], "Confidence", "F1"],
                  [x, results[7], "Confidence", "Precision"],
                  [x, results[8], "Confidence", "Recall"]]
        metrics = SimpleNamespace(names={0: "blue", 1: "yellow"},
                                  curves=["PR", "F1", "P", "R"], curves_results=curves)
        best = Mock()
        best.exists.return_value = True
        trainer = SimpleNamespace(epoch=499, best=best, plots={}, validator=SimpleNamespace(plots={}, metrics=metrics))
        self.namespace["on_train_end"](trainer)
        self.artifact.add_file.assert_called_once_with(best)
        self.run.log_artifact.assert_called_once_with(self.artifact, aliases=["best"])
        self.logger.warning.assert_called_once()
        self.assertEqual(self.wb.log.call_count, 3)  # Other available curves still upload.
        self.run.finish.assert_called_once()

    def test_valid_curves_keep_mean_and_per_class_interpolation(self):
        x = np.array([0.0, 0.5, 1.0])
        y = np.array([[0.1, 0.5, 0.9], [0.3, 0.7, 1.0]])
        self.namespace["_plot_curve"](x, y, names=["blue", "yellow"], num_x=3)
        values = self.table.call_args.args
        np.testing.assert_allclose(values[0], [0, 0.5, 1]*3)
        np.testing.assert_allclose(values[1], [0.2, 0.6, 0.95, 0.1, 0.5, 0.9, 0.3, 0.7, 1.0])
        self.assertEqual(values[2], ["mean"]*3+["blue"]*3+["yellow"]*3)
        self.logger.warning.assert_not_called()

    def test_empty_x_skips_without_indexing(self):
        self.namespace["_plot_curve"](np.array([]), np.ones((2, 3)), names=["blue", "yellow"])
        self.logger.warning.assert_called_once()
        self.wb.log.assert_not_called()


if __name__ == "__main__":
    unittest.main()
