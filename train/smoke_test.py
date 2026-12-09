"""Train, validate, and reload each architecture on a few real dataset images."""

import argparse
import gc
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
sys.path.insert(0, str(ROOT / "vendor/ultralytics"))

import torch
import yaml
from ultralytics import YOLO, settings
from ultralytics.data.utils import img2label_paths, verify_image_label
from train_yolo_variants import prepare_dataset, resolve_path


def check_samples(images, dataset, split):
    """Report rejected image/label pairs before the loader's empty-cache error."""
    image_paths = [str(path.resolve()) for path in images]
    errors = []
    for image, label in zip(image_paths, img2label_paths(image_paths)):
        result = verify_image_label((image, label, f"{split}: ", False, len(dataset["names"]), 0, 0))
        if result[0] is None:
            errors.append(result[-1] or f"{split}: rejected image {image} (label: {label})")
        elif result[-1]:
            print(result[-1], flush=True)
    if errors:
        raise ValueError(
            "Smoke-test image/label verification failed:\n" + "\n".join(errors)
            + "\nFix these image/label pairs in the uploaded dataset before retrying. "
            "Missing or empty label files are allowed for background images."
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu", help="cpu or a GPU index, such as 0")
    parser.add_argument("--imgsz", type=int, default=128)
    parser.add_argument("--config", default="train/cfg/v3.yaml", help="Training config containing the dataset path")
    parser.add_argument("--data", help="Override the dataset YAML")
    parser.add_argument("--models", nargs="+", help="Model YAML paths; defaults to every YAML in models/")
    args = parser.parse_args()
    torch.set_num_threads(2)
    settings.update({key: False for key in (
        "wandb", "tensorboard", "mlflow", "clearml", "comet", "dvc", "neptune", "raytune", "hub"
    )})

    config = yaml.safe_load(resolve_path(args.config).read_text(encoding="utf-8"))
    dataset_yaml = resolve_path(args.data or config["data"])
    dataset = prepare_dataset(dataset_yaml)
    architectures = [resolve_path(path) for path in args.models] if args.models else sorted((ROOT / "models").glob("*.yaml"))
    output = ROOT / "runs" / f"smoke_{datetime.now():%Y%m%d_%H%M%S_%f}"
    output.mkdir(parents=True)

    # Small manifests leave the full dataset and its source YAML untouched.
    for split, count in (("train", 4), ("val", 2)):
        folder = Path(dataset[split])
        images = sorted(path for path in folder.iterdir() if path.suffix.lower() in {".jpg", ".jpeg", ".png"})[:count]
        if len(images) < count:
            raise FileNotFoundError(f"Need at least {count} images in {folder}")
        check_samples(images, dataset, split)
        manifest = output / f"{split}.txt"
        manifest.write_text("\n".join(str(path.resolve()) for path in images) + "\n", encoding="utf-8")
        dataset[split] = manifest.name
    dataset["path"] = str(output)
    dataset.pop("test", None)
    data = output / "data.yaml"
    data.write_text(yaml.safe_dump(dataset), encoding="utf-8")

    for architecture in architectures:
        print(f"Checking {architecture.name}", flush=True)
        model = YOLO(str(architecture), task="detect")
        model.train(
            data=str(data), epochs=1, imgsz=args.imgsz, batch=2, device=args.device,
            workers=0, amp=False, cache=False, pretrained=False, plots=False,
            project=str(output), name=architecture.stem.replace(" ", "_"),
        )
        checkpoint = str(model.trainer.best)
        del model
        gc.collect()
        reloaded = YOLO(checkpoint, task="detect")
        metrics = reloaded.val(
            data=str(data), imgsz=args.imgsz, batch=2, device=args.device,
            workers=0, plots=False, project=str(Path(checkpoint).parent.parent), name="reload_validation",
        )
        print(f"PASS: {architecture.name}; reloaded checkpoint validated (mAP50={metrics.box.map50:.4f})", flush=True)
        del reloaded, metrics
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    print(f"All models passed. Outputs: {output}")


if __name__ == "__main__":
    main()
