"""Train and evaluate a YOLO model using a local dataset and YAML configuration."""

import argparse
import ctypes
import os
import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter

import yaml

ROOT = Path(__file__).resolve().parent.parent
EXPORT_KEYS = ("format", "half", "int8", "nms", "dynamic", "simplify", "opset", "workspace", "keras", "optimize")


def resolve_path(value, base=ROOT):
    return (base / Path(value).expanduser()).resolve()


def read_yaml(path):
    with path.open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


def prepare_dataset(path):
    dataset = read_yaml(path)
    root = resolve_path(dataset.get("path") or ".", path.parent)
    if not root.is_dir():
        root = path.parent
    dataset["path"] = str(root)
    for split in ("train", "val", "test"):
        values = dataset.get(split)
        if not values:
            if split != "test":
                raise ValueError(f"Missing '{split}' in {path}")
            continue
        resolved = []
        for value in values if isinstance(values, list) else [values]:
            candidate = resolve_path(value, root)
            # Roboflow exports may use ../train/images for a local train/images folder.
            if not candidate.exists() and value.startswith("../"):
                candidate = resolve_path(value[3:], root)
            if split != "test" and not candidate.exists():
                raise FileNotFoundError(f"Missing local {split} data: {candidate}")
            resolved.append(str(candidate))
        dataset[split] = resolved if isinstance(values, list) else resolved[0]
    return dataset


class YoloTrainer:
    def __init__(self, model_path, config, use_wandb=False):
        # Load the cluster C++ runtime inside Python without affecting child commands.
        if cpp_library := os.environ.get("YOLO_CPP_LIBRARY"):
            ctypes.CDLL(cpp_library, mode=ctypes.RTLD_GLOBAL)
        os.environ.setdefault("YOLO_CONFIG_DIR", str(ROOT / ".cache/ultralytics"))
        source = (ROOT / "vendor/ultralytics").resolve()
        if not (source / "ultralytics/__init__.py").is_file():
            raise RuntimeError(
                f"Custom Ultralytics checkout is missing at {source}. "
                f"Run setup from this repository: python {ROOT / 'train/setup_ultralytics.py'}"
            )
        sys.path.insert(0, str(source))
        try:
            import ultralytics
            from ultralytics import YOLO, settings
        except ImportError as error:
            raise RuntimeError("Install the training dependencies first; see train/README.md.") from error
        imported_source = Path(ultralytics.__file__).resolve()
        if not imported_source.is_relative_to(source):
            raise RuntimeError(
                f"Imported Ultralytics from {imported_source}; expected it inside {source}. "
                "Use the Python environment where this repository's custom checkout is installed."
            )
        settings.update({"wandb": use_wandb})

        self.config = config.copy()
        self.config.pop("model", None)
        self.export_args = {key: self.config.pop(key) for key in EXPORT_KEYS if key in self.config}
        self.export_args.setdefault("format", "engine")
        dataset = prepare_dataset(resolve_path(self.config["data"]))
        self.model = YOLO(str(model_path), task="detect")
        if model_path.suffix in {".yaml", ".yml"} and isinstance(self.config.get("pretrained"), str):
            weights = resolve_path(self.config["pretrained"])
            self.model.load(str(weights))
            self.config["pretrained"] = str(weights)

        project = resolve_path(self.config.get("project") or "runs")
        prefix = self.config.get("name") or model_path.stem.replace(" ", "_")
        name = f"{prefix}_{datetime.now():%Y%m%d_%H%M%S_%f}"
        self.output = project / name
        self.output.mkdir(parents=True, exist_ok=False)
        data_path = self.output / "data.yaml"
        data_path.write_text(yaml.safe_dump(dataset, sort_keys=False), encoding="utf-8")
        self.config.update(data=str(data_path), project=str(project), name=name, exist_ok=True)
        (self.output / "config.yaml").write_text(
            yaml.safe_dump({**self.config, **self.export_args, "model": str(model_path)}, sort_keys=False),
            encoding="utf-8",
        )
        self.inference_args = {key: self.config[key] for key in ("imgsz", "device") if key in self.config}
        self.validation_args = {
            **self.inference_args, "data": str(data_path), "workers": self.config.get("workers", 0),
            "project": str(self.output), "batch": 1,
        }
        print(f"Model: {model_path.name}\nOutputs: {self.output}", flush=True)

    def train(self):
        start = perf_counter()
        self.model.train(**self.config)
        print(f"Training completed in {(perf_counter() - start) / 60:.1f} minutes.")

    def tune(self):
        options = {**self.config, "project": str(self.output), "name": "trial", "exist_ok": False}
        self.model.tune(iterations=10, **options)

    def validate(self):
        self.model.val(**self.validation_args, name="validation")

    def export(self):
        from ultralytics import YOLO

        path = self.model.export(
            **self.export_args, **self.inference_args, data=self.config["data"], batch=1,
        )
        self.model = YOLO(str(path), task="detect")
        print(f"Exported model: {path}")

    def predict(self, image):
        self.model.predict(
            source=str(resolve_path(image)), **self.inference_args,
            conf=self.config.get("conf", 0.4), save=True, project=str(self.output), name="predictions",
        )

    def benchmark(self):
        metrics = self.model.val(**self.validation_args, name="benchmark", rect=False, plots=False)
        latency = metrics.speed["inference"]
        fps = 1000 / latency if latency else float("inf")
        print(f"mAP50: {metrics.box.map50:.4f}; mAP50-95: {metrics.box.map:.4f}")
        print(f"Inference: {latency:.2f} ms/image ({fps:.1f} FPS)")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="train/cfg/v3.yaml", help="Training YAML, relative to the repo root")
    parser.add_argument("--model", help="Override the YAML architecture or .pt checkpoint in the config")
    parser.add_argument("--data", help="Override the local dataset YAML in the config")
    parser.add_argument("--no-train", action="store_true", help="Use a .pt checkpoint without training")
    parser.add_argument("--validate", action="store_true", help="Run separate validation")
    parser.add_argument("--export", action="store_true", help="Export using the YAML's format (default: engine)")
    parser.add_argument("--predict", action="store_true", help="Save predictions for --image")
    parser.add_argument("--image", help="Local image path for prediction")
    parser.add_argument("--benchmark", action="store_true", help="Export and measure validation accuracy and latency")
    parser.add_argument("--tune", action="store_true", help="Run 10 trials with the built-in Ultralytics tuner")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B training logs")
    args = parser.parse_args()
    if args.predict and (not args.image or not resolve_path(args.image).is_file()):
        parser.error("--predict requires --image pointing to a local image.")
    if args.tune and any((args.no_train, args.validate, args.export, args.predict, args.benchmark, args.wandb)):
        parser.error("Run --tune separately from the other action flags and --wandb.")
    if args.no_train and not any((args.validate, args.export, args.predict, args.benchmark)):
        parser.error("Choose --validate, --export, --predict, or --benchmark with --no-train.")
    return parser, args


def main():
    parser, args = parse_args()
    config = read_yaml(resolve_path(args.config))
    if args.data:
        config["data"] = args.data
    model_path = args.model or config.get("model")
    if not model_path or not config.get("data"):
        parser.error("Set 'model' and 'data' in the YAML, or select a model with --model.")
    model_path = resolve_path(model_path)
    if not model_path.is_file() or model_path.suffix not in {".yaml", ".yml", ".pt"}:
        parser.error(f"Expected a local model YAML or .pt checkpoint: {model_path}")
    if args.no_train and model_path.suffix != ".pt":
        parser.error("--no-train requires a trained .pt checkpoint through --model or the YAML.")
    if config.get("resume"):
        parser.error("This script starts new runs; set resume: false in the YAML.")

    trainer = YoloTrainer(model_path, config, use_wandb=args.wandb)
    if args.wandb:
        import wandb

        wandb.init(
            project=os.getenv("WANDB_PROJECT", "yolo8n-training"), entity=os.getenv("WANDB_ENTITY"),
            name=trainer.output.name, dir=str(trainer.output), config=config,
        )
    try:
        if args.tune:
            trainer.tune()
            return
        if not args.no_train:
            trainer.train()
        if args.validate:
            trainer.validate()
        if args.export or args.benchmark:
            trainer.export()
        if args.benchmark:
            trainer.benchmark()
        if args.predict:
            trainer.predict(args.image)
    finally:
        if args.wandb:
            wandb.finish()


if __name__ == "__main__":
    main()
