"""Offline regression checks: python train/test_roboflow_checks.py (PyYAML, Pillow)."""

import json
import tempfile
import unittest
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import yaml
from PIL import Image

import test_roboflow as runner


class RoboflowTestingChecks(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name).resolve()
        self.source = self.root / "source"
        # Deliberately reverse the source IDs and include the notebook's excluded class.
        self.names = {0: "blue_cone", 1: "yellow_cone"}
        self.config = {"names": self.names, "exclude_image_classes": ["unknown_cone"],
                       "letterbox_size": 64, "reference_images_per_split": {"train": 6, "val": 2, "test": 2}}
        self.counts = self.config["reference_images_per_split"]
        self.source.mkdir()
        self.data = self.source / "data.yaml"
        self.data.write_text(yaml.safe_dump({"train": "../train/images", "val": "../valid/images",
                                           "names": ["yellow_cone", "unknown_cone", "blue_cone"]}), encoding="utf-8")
        for index in range(6):
            self.add_image("train" if index < 4 else "valid", f"image{index}", (index * 30, 20, 40))

    def add_image(self, split, name, color, label="2 0.5 0.5 0.5 0.5\n"):
        image = self.source / split / "images" / f"{name}.png"
        image.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", (40, 20), color).save(image)
        annotation = self.source / split / "labels" / f"{name}.txt"
        annotation.parent.mkdir(parents=True, exist_ok=True)
        annotation.write_text(label, encoding="utf-8")
        return image

    def prepare(self, name, seed=42, reference=None):
        return runner.prepare_test_set(self.data, self.root / name, self.config, self.counts, seed,
                                       ["train", "val", "test"], reference)

    def test_defaults_match_actual_7000_image_reference(self):
        config = runner.read_yaml(runner.ROOT / "train/cfg/test_roboflow.yaml")
        counts = runner.reference_counts(config)
        self.assertEqual(counts["test"], 678)
        self.assertEqual(sum(counts.values()), 7000)

    def test_sampling_is_reproducible_and_source_is_unchanged(self):
        before = {p.relative_to(self.source): runner.digest(p) for p in self.source.rglob("*") if p.is_file()}
        first, second = self.prepare("first"), self.prepare("second")
        selections = [json.loads((p.parent / "selection.json").read_text()) for p in (first, second)]
        self.assertEqual(selections[0]["images"], selections[1]["images"])
        self.assertEqual(selections[0]["selected_images"], 2)
        self.assertEqual(selections[0]["eligible_images"], 6)
        after = {p.relative_to(self.source): runner.digest(p) for p in self.source.rglob("*") if p.is_file()}
        self.assertEqual(before, after)
        self.assertEqual(len(runner.split_images(first, ["test"])[0]), 2)
        self.assertEqual(runner.read_yaml(first)["path"], ".")
        for annotation in (first.parent / "test/labels").glob("*.txt"):
            self.assertEqual(annotation.read_text().split()[0], "0")

    def test_letterbox_coordinates_and_padding(self):
        image, boxes = runner.letterbox(Image.new("RGB", (40, 20), (255, 0, 0)), [(0, .5, .5, .5, .5)], 64)
        self.assertEqual(image.size, (64, 64))
        self.assertEqual(image.getpixel((0, 0)), (114, 114, 114))
        self.assertEqual(image.getpixel((32, 32)), (255, 0, 0))
        self.assertEqual(boxes, [(0, .5, .5, .5, .25)])

    def test_dedup_excluded_class_and_reference_overlap(self):
        self.add_image("train", "image0.rf.otherexport", (220, 20, 40))
        self.add_image("train", "same_bytes", (30, 20, 40))
        self.add_image("train", "unknown", (240, 20, 40), "1 0.5 0.5 0.5 0.5\n")
        reference = self.root / "reference.json"
        reference.write_text(json.dumps({"images": ["train\\images\\image0.rf.original.png"]}))
        prepared = self.prepare("dedup", reference=reference)
        selection = json.loads((prepared.parent / "selection.json").read_text())
        self.assertEqual(selection["rejected"], {"reference_overlap": 2, "duplicate": 1, "excluded_class": 1})
        self.assertEqual(selection["eligible_images"], 5)

    def test_shortage_does_not_silently_reduce_test_count(self):
        self.counts["test"] = 7
        with self.assertRaisesRegex(ValueError, "Need 7 eligible new images, found 6"):
            self.prepare("short")
        self.assertFalse((self.root / "short/test").exists())

    def test_image_lists_resolve_paths_and_nested_labels(self):
        image = self.add_image("train", "nested/cone", (210, 20, 40))
        image_list = self.source / "images.txt"
        image_list.write_text(f"\n./train/images/nested/cone.png\n{image}\n", encoding="utf-8")
        data = self.source / "listed.yaml"
        data.write_text(yaml.safe_dump({"test": ["images.txt"], "names": self.names}))
        images, _ = runner.split_images(data, ["test"])
        self.assertEqual(images, [image])
        self.assertEqual(runner.label_path(image), self.source / "train/labels/nested/cone.txt")

    def test_annotations_require_finite_valid_detection_boxes(self):
        image = self.source / "train/images/image0.png"
        label = runner.label_path(image)
        source_names = {0: "yellow_cone", 1: "unknown_cone", 2: "blue_cone"}
        for text in ("2 nan .5 .5 .5", "2 .5 inf .5 .5", "2 .5 .5 .5 -inf", "inf .5 .5 .5 .5",
                     "2 .5 .5 -.1 .5", "9 .5 .5 .5 .5", "2 .5 .5 .5 .5 .2", "2 .5 .5"):
            label.write_text(text)
            with self.assertRaises(ValueError):
                runner.read_boxes(image, source_names, self.names, ["unknown_cone"])
        label.write_text("")
        self.assertEqual(runner.read_boxes(image, source_names, self.names, []), [])
        label.unlink()
        with self.assertRaises(FileNotFoundError):
            runner.read_boxes(image, source_names, self.names, [])

    def test_prepared_folder_can_move_to_another_pod(self):
        first = self.prepare("first")
        moved = self.root / "moved"
        first.parent.rename(moved)
        images, _ = runner.split_images(moved / "data.yaml", ["test"])
        self.assertTrue(all(p.is_relative_to(moved) for p in images))

    def test_prepare_only_entry_point_and_reuse(self):
        config = self.root / "config.yaml"
        config.write_text(yaml.safe_dump(self.config))
        output = self.root / "cli"
        runner.main(["--data", str(self.data), "--config", str(config), "--prepare-only", "--output", str(output)])
        self.assertEqual(len(runner.split_images(output / "evaluation.yaml", ["test"])[0]), 2)
        checkpoint = self.root / "weights.pt"
        checkpoint.write_bytes(b"placeholder")
        with patch.object(runner, "evaluate") as evaluate:
            runner.main(["--prepared-data", str(output / "data.yaml"), "--config", str(config),
                         "--weights", str(checkpoint), "--output", str(self.root / "reuse")])
        self.assertEqual(evaluate.call_count, 1)
        self.assertEqual(evaluate.call_args.args[-1], self.names)

    def test_evaluation_uses_test_split_for_all_checkpoints_and_saves_metrics(self):
        prepared = self.prepare("prepared")
        output = self.root / "evaluation"
        output.mkdir()
        framework = ModuleType("ultralytics")
        framework.__file__ = str(runner.ROOT / "vendor/ultralytics/ultralytics/__init__.py")
        calls = []
        names = self.names
        observed_images = 2

        class FakeModel:
            def __init__(self, path, task):
                self.names = names

            def add_callback(self, event, callback):
                self.callback = callback

            def val(self, **options):
                calls.append(options)
                self.callback(SimpleNamespace(seen=observed_images))
                save_dir = Path(options["project"]) / options["name"]
                save_dir.mkdir()
                return SimpleNamespace(results_dict={"metrics/mAP50(B)": .4}, speed={"inference": 2.0},
                                       ap_class_index=[0], class_result=lambda _: (.5, .6, .4, .3), save_dir=save_dir)

        framework.YOLO = FakeModel
        framework.settings = {}
        torch = ModuleType("torch")
        torch.cuda = SimpleNamespace(is_available=lambda: False)
        args = SimpleNamespace(device="cpu", imgsz=960, batch=16, workers=0, half=False)
        with patch.dict("sys.modules", {"ultralytics": framework, "torch": torch}), patch.object(runner.sys, "path", list(runner.sys.path)):
            runner.evaluate([Path("M0/weights/best.pt"), Path("M5/weights/best.pt")], prepared, output, args, self.names)
        self.assertEqual(len(calls), 2)
        self.assertTrue(all(c["split"] == "test" and c["conf"] == .001 for c in calls))
        self.assertEqual(calls[0]["data"], calls[1]["data"])
        self.assertEqual(len(list(output.glob("*/metrics.json"))), 2)
        self.assertEqual(len((output / "comparison.csv").read_text().splitlines()), 3)
        observed_images = 1
        with patch.dict("sys.modules", {"ultralytics": framework, "torch": torch}), patch.object(runner.sys, "path", list(runner.sys.path)):
            with self.assertRaisesRegex(RuntimeError, "Only evaluated 1/2"):
                runner.evaluate([Path("M0/weights/best.pt")], prepared, output, args, self.names)


if __name__ == "__main__":
    unittest.main()
