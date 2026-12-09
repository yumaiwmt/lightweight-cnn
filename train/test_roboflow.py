"""Prepare a random held-out Roboflow test set and evaluate trained YOLO checkpoints."""

import argparse
import csv
import gc
import hashlib
import json
import os
import random
import sys
from collections import Counter
from datetime import datetime
from getpass import getpass
from pathlib import Path

import yaml
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def local_path(value, base=ROOT):
    return (base / Path(value).expanduser()).resolve()


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def class_names(value):
    pairs = enumerate(value) if isinstance(value, list) else value.items()
    return {int(key): str(name) for key, name in pairs}


def reference_counts(config, manifest_path=None):
    return (json.loads(manifest_path.read_text(encoding="utf-8"))["images_per_split"]
            if manifest_path else config["reference_images_per_split"])


def split_images(data_path, requested):
    """Read YOLO directory/list splits, including relocated Roboflow exports."""
    data = read_yaml(data_path)
    root = local_path(data.get("path") or ".", data_path.parent)
    if not root.is_dir():
        root = data_path.parent
    images = set()
    for split in requested:
        values = data.get(split, []) or []
        for value in values if isinstance(values, list) else [values]:
            folder = local_path(value, root)
            if not folder.exists() and value.startswith("../"):
                folder = local_path(value[3:], root)
            if folder.is_dir():
                images.update(p.resolve() for p in folder.rglob("*") if p.suffix.lower() in IMAGE_SUFFIXES)
            elif folder.is_file() and folder.suffix.lower() == ".txt":
                # Ultralytics resolves ./ entries against the image-list file.
                images.update(local_path(line.strip(), folder.parent if line.startswith("./") else root)
                              for line in folder.read_text(encoding="utf-8").splitlines() if line.strip())
            else:
                raise FileNotFoundError(f"Missing {split} image directory/list: {folder}")
    if not images:
        raise ValueError(f"No images in requested splits {requested}: {data_path}")
    return sorted(images, key=lambda path: path.as_posix()), data


def image_identity(path):
    # Roboflow can change its .rf.<hash> suffix on another export of the same image.
    name = str(path).replace("\\", "/").rsplit("/", 1)[-1].split(".rf.")[0]
    return Path(name).stem if Path(name).suffix.lower() in IMAGE_SUFFIXES else name


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def label_path(image):
    root, relative = image.as_posix().rsplit("/images/", 1)
    return Path(root, "labels", relative).with_suffix(".txt")


def read_boxes(image, source_names, target_names, excluded_classes):
    """Remap by class name; discard entire images containing excluded classes."""
    label = label_path(image)
    target_ids = {name: key for key, name in target_names.items()}
    boxes = []
    for number, line in enumerate(label.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            class_id, x, y, width, height = map(float, line.split())
            if not (class_id.is_integer() and int(class_id) in source_names
                    and 0 <= x <= 1 and 0 <= y <= 1 and 0 < width <= 1 and 0 < height <= 1):
                raise ValueError("invalid class ID or normalized box coordinates")
            boxes.append((source_names[int(class_id)], x, y, width, height))
        except ValueError as error:
            raise ValueError(f"{label}:{number}: {error}") from error
    if any(name in excluded_classes for name, *_ in boxes):
        return None
    return [(target_ids[name], *box) for name, *box in boxes]


def letterbox(image, boxes, size):
    """Match the notebook's bilinear resize, 114 padding, and rounded dimensions."""
    width, height = image.size
    scale = min(size / width, size / height)
    resized_width, resized_height = [max(1, min(size, round(n * scale))) for n in (width, height)]
    left, top = (size - resized_width) // 2, (size - resized_height) // 2
    padded = Image.new("RGB", (size, size), (114, 114, 114))
    padded.paste(image.resize((resized_width, resized_height), Image.Resampling.BILINEAR), (left, top))
    adjusted = [(c, (x * resized_width + left) / size, (y * resized_height + top) / size,
                 w * resized_width / size, h * resized_height / size) for c, x, y, w, h in boxes]
    return padded, adjusted


def prepare_test_set(data_path, output, config, counts, seed, source_splits, reference=None, exclude_data=()):
    candidates, source = split_images(data_path, source_splits)
    source_names, names = class_names(source["names"]), class_names(config["names"])
    excluded_classes = set(config.get("exclude_image_classes", []))
    if extra := set(source_names.values()) - set(names.values()) - excluded_classes:
        raise ValueError(f"Unmapped source classes: {sorted(extra)}")
    known_names, known_hashes = set(), set()
    if reference:
        known_names.update(image_identity(p) for p in json.loads(reference.read_text(encoding="utf-8"))["images"])
    for excluded_yaml in exclude_data:
        old_images, _ = split_images(excluded_yaml, ("train", "val", "test"))
        known_names.update(image_identity(p) for p in old_images)
        known_hashes.update(digest(p) for p in old_images)

    eligible, seen = [], set()
    rejected = Counter()
    for image in candidates:
        identity, image_hash = image_identity(image), digest(image)
        if identity in known_names or image_hash in known_hashes:
            rejected["reference_overlap"] += 1
            continue
        boxes = read_boxes(image, source_names, names, excluded_classes)
        if boxes is None:
            rejected["excluded_class"] += 1
            continue
        keys = {("name", identity), ("hash", image_hash)}
        if keys & seen:
            rejected["duplicate"] += 1
            continue
        with Image.open(image) as opened:
            opened.verify()
        seen.update(keys)
        eligible.append((image, image_hash, boxes))
    target = counts["test"]
    if len(eligible) < target:
        raise ValueError(f"Need {target} eligible new images, found {len(eligible)} (rejected: {dict(rejected)}).")
    images, labels = output / "test/images", output / "test/labels"
    for folder in (images, labels):
        folder.mkdir(parents=True, exist_ok=False)
    manifest_images = []
    for index, (image, image_hash, boxes) in enumerate(random.Random(seed).sample(eligible, target)):
        name = f"{index:06d}"
        with Image.open(image) as opened:
            prepared, adjusted = letterbox(opened.convert("RGB"), boxes, config["letterbox_size"])
            prepared.save(images / f"{name}.jpg", quality=95)
        (labels / f"{name}.txt").write_text(
            "".join(f"{c} {x:.9f} {y:.9f} {w:.9f} {h:.9f}\n" for c, x, y, w, h in adjusted), encoding="utf-8",
        )
        manifest_images.append({"source": str(image), "sha256": image_hash, "test_image": f"test/images/{name}.jpg"})
        if (index + 1) % 100 == 0:
            print(f"Prepared {index + 1}/{target} test images", flush=True)
    # The pinned Ultralytics requires train/val keys even for split='test'. No training is run.
    data = {"path": ".", **dict.fromkeys(("train", "val", "test"), "test/images"),
            "nc": len(names), "names": names}
    data_yaml = output / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    write_json(output / "selection.json", {
        "seed": seed, "reference_images_per_split": counts, "reference_total": sum(counts.values()),
        "selected_images": target, "source_yaml": str(data_path), "source_splits": source_splits,
        "candidate_images": len(candidates), "eligible_images": len(eligible), "rejected": dict(rejected),
        "preprocessing": config, "images": manifest_images,
    })
    return data_yaml


def download_dataset(args):
    from roboflow import Roboflow

    destination = local_path(args.download_dir or f"data/roboflow/{args.workspace}/{args.project}-v{args.version}")
    if destination.exists():
        raise FileExistsError(f"Download directory already exists: {destination}. Use --data with its data.yaml to reuse it.")
    key = os.environ.get("ROBOFLOW_API_KEY") or (getpass("Roboflow API key: ") if sys.stdin.isatty() else None)
    if not key:
        raise ValueError("Set ROBOFLOW_API_KEY for noninteractive downloads.")
    version = Roboflow(api_key=key).workspace(args.workspace).project(args.project).version(args.version)
    dataset = version.download("yolov8", location=str(destination))
    return Path(dataset.location).resolve() / "data.yaml"


def evaluate(weights, data_path, output, args, expected_names):
    source = ROOT / "vendor/ultralytics"
    os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
    sys.path.insert(0, str(source))
    import torch
    import ultralytics
    from ultralytics import YOLO, settings

    if not Path(ultralytics.__file__).resolve().is_relative_to(source):
        raise RuntimeError("Evaluation must use this repository's custom Ultralytics checkout.")
    settings.update({key: False for key in (
        "wandb", "tensorboard", "mlflow", "clearml", "comet", "dvc", "neptune", "raytune", "hub",
    )})
    expected_images = len(split_images(data_path, ("test",))[0])

    def check_coverage(validator):
        if validator.seen != expected_images:
            raise RuntimeError(f"Only evaluated {validator.seen}/{expected_images} test images.")

    for index, checkpoint in enumerate(weights):
        model = YOLO(str(checkpoint), task="detect")
        if class_names(model.names) != expected_names:
            raise ValueError(f"Checkpoint class names/order differ from evaluation classes: {checkpoint}: {model.names}")
        model.add_callback("on_val_end", check_coverage)
        metrics = model.val(
            data=str(data_path), split="test", imgsz=args.imgsz, batch=args.batch, device=args.device,
            workers=args.workers, conf=0.001, iou=0.7, half=args.half, augment=False,
            rect=False, cache=False, plots=True, project=str(output), name=f"{index:02d}_{checkpoint.parent.parent.name}",
        )
        row = {"checkpoint": str(checkpoint), "images": expected_images,
               **{key: float(value) for key, value in metrics.results_dict.items()},
               **{f"{key}_ms_per_image": float(value) for key, value in metrics.speed.items()}}
        # Save each completed checkpoint immediately in case a later evaluation fails.
        with (output / "comparison.csv").open("a", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            if index == 0:
                writer.writeheader()
            writer.writerow(row)
        write_json(Path(metrics.save_dir) / "metrics.json", {**row, "per_class": [
            {"class_id": int(c), "name": expected_names[int(c)],
             **dict(zip(("precision", "recall", "mAP50", "mAP50-95"), map(float, metrics.class_result(i))))}
            for i, c in enumerate(metrics.ap_class_index)
        ]})
        print(f"Completed {checkpoint}: {metrics.results_dict}", flush=True)
        del model, metrics
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="train/cfg/test_roboflow.yaml")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--data", help="Existing new-data YOLO data.yaml (paths relative to repo root)")
    source.add_argument("--workspace", help="Roboflow workspace slug, with --project and --version")
    source.add_argument("--prepared-data", help="Reuse data.yaml from an earlier --prepare-only run")
    parser.add_argument("--project", help="Roboflow project slug")
    parser.add_argument("--version", type=int)
    parser.add_argument("--download-dir")
    parser.add_argument("--weights", nargs="+", help="One or more trained .pt checkpoints; all use the same sample")
    parser.add_argument("--reference-manifest", help="Original random_subset_manifest.json; supplies counts and excludes original filenames")
    parser.add_argument("--exclude-data", nargs="*", default=[], help="Original dataset YAMLs to exclude by filename and SHA-256")
    parser.add_argument("--source-splits", nargs="+", choices=("train", "val", "test"), default=["train", "val", "test"])
    for flag, default in (("seed", 42), ("imgsz", 960), ("batch", 16), ("workers", 4)):
        parser.add_argument(f"--{flag}", type=int, default=default)
    parser.add_argument("--device", default="0")
    parser.add_argument("--half", action="store_true", help="Enable FP16 evaluation on a compatible GPU")
    parser.add_argument("--prepare-only", action="store_true", help="Sample and preprocess without loading models or a GPU")
    parser.add_argument("--output", help="New output directory; defaults to runs/testing/<timestamp>")
    args = parser.parse_args(argv)
    if args.workspace and (not args.project or not args.version or args.version <= 0):
        parser.error("--workspace requires --project and a positive --version.")
    if not args.workspace and any((args.project, args.version, args.download_dir)):
        parser.error("--project, --version, and --download-dir require --workspace.")
    if not args.prepare_only and not args.weights:
        parser.error("Provide --weights, or use --prepare-only.")
    if args.prepared_data and args.prepare_only:
        parser.error("--prepared-data requires evaluation with --weights.")
    if args.half and args.device == "cpu":
        parser.error("--half requires a GPU.")
    config = read_yaml(local_path(args.config))
    reference = local_path(args.reference_manifest) if args.reference_manifest else None
    counts = reference_counts(config, reference)
    weights = [local_path(p) for p in args.weights or []]
    for checkpoint in weights:
        if checkpoint.suffix != ".pt" or not checkpoint.is_file():
            parser.error(f"Expected an existing trained .pt checkpoint: {checkpoint}")
    print(f"Reference splits: {counts} ({sum(counts.values())} total); testing {counts['test']} new images; seed={args.seed}", flush=True)
    output = local_path(args.output or f"runs/testing/{datetime.now():%Y%m%d_%H%M%S_%f}")
    output.mkdir(parents=True, exist_ok=False)
    if args.prepared_data:
        data_path = local_path(args.prepared_data)
        images, data = split_images(data_path, ("test",))
        if len(images) != counts["test"] or class_names(data["names"]) != class_names(config["names"]):
            raise ValueError("Prepared test set does not match the reference test count and class names.")
    else:
        data_path = local_path(args.data) if args.data else download_dataset(args)
        data_path = prepare_test_set(data_path, output, config, counts, args.seed, args.source_splits,
                                     reference, [local_path(p) for p in args.exclude_data])
    # Use an absolute dataset root at runtime so moving a prepared folder between Pods works.
    runtime_data = read_yaml(data_path)
    runtime_data["path"] = str(local_path(runtime_data.get("path") or ".", data_path.parent))
    runtime_yaml = output / "evaluation.yaml"
    runtime_yaml.write_text(yaml.safe_dump(runtime_data, sort_keys=False), encoding="utf-8")
    write_json(output / "evaluation_config.json", {**vars(args), "reference_images_per_split": counts, "data": str(data_path)})
    if not args.prepare_only:
        evaluate(weights, runtime_yaml, output, args, class_names(config["names"]))
    print(f"Test data: {data_path}\nOutputs: {output}", flush=True)


if __name__ == "__main__":
    main()
