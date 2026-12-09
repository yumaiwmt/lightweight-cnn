"""Train M5 and M6 sequentially, each in a fresh process on the same GPU."""

import argparse
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS = {
    "M5": "models/M5_Ghost_Slimneck.yaml",
    "M6": "models/M6_Ghost_C3k2.yaml",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", choices=MODELS, default=list(MODELS))
    parser.add_argument("--config", default="train/cfg/runpod_m5_m6.yaml")
    parser.add_argument("--data", help="Override the dataset YAML; paths are relative to the repository root")
    parser.add_argument("--validate", action="store_true", help="Also validate the best checkpoint after training")
    parser.add_argument("--wandb", action="store_true", help="Enable W&B logging (authenticate first)")
    parser.add_argument("--dry-run", action="store_true", help="Print commands without loading models or training")
    args = parser.parse_args()

    for name in dict.fromkeys(args.models):
        command = [
            sys.executable, "-u", str(ROOT / "train/train_yolo_variants.py"),
            "--config", args.config, "--model", MODELS[name],
        ]
        if args.data:
            command.extend(["--data", args.data])
        if args.validate:
            command.append("--validate")
        if args.wandb:
            command.append("--wandb")
        print(f"\n{name}: {shlex.join(command)}", flush=True)
        if not args.dry_run:
            # Stop on failure; process exit releases GPU memory before the next model.
            subprocess.run(command, cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
