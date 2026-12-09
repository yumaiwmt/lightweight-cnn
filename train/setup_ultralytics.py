"""Prepare the pinned Ultralytics checkout and this project's custom layers."""

import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = ROOT / "vendor/ultralytics"
COMMIT = "6e43d1e1e5db72afbf686dee6745669bcb124b0a"  # Ultralytics v8.3.0
PATCHES = (
    ROOT / "train/ultralytics.patch",
    ROOT / "train/ultralytics_combinations.patch",
    ROOT / "train/ultralytics_wandb.patch",
)


def git(*args, **kwargs):
    return subprocess.run(["git", "-C", str(SOURCE), *args], **kwargs)


def main():
    if not SOURCE.exists():
        SOURCE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "--branch", "v8.3.0",
             "https://github.com/ultralytics/ultralytics.git", str(SOURCE)],
            check=True,
        )

    actual = git("rev-parse", "HEAD", capture_output=True, text=True, check=True).stdout.strip()
    if actual != COMMIT:
        raise RuntimeError(f"Expected Ultralytics commit {COMMIT}, found {actual} in {SOURCE}")

    # Check in reverse order: the combinations patch builds on the original patch.
    applied = {
        patch: git("apply", "--reverse", "--check", str(patch), capture_output=True).returncode == 0
        for patch in reversed(PATCHES)
    }
    # The supplemental patch changes context used by the original reverse check.
    # Its presence implies that the original patch was already applied.
    if applied[ROOT / "train/ultralytics_combinations.patch"]:
        applied[PATCHES[0]] = True
    for patch in PATCHES:
        if not applied[patch]:
            git("apply", "--check", str(patch), check=True)
            git("apply", str(patch), check=True)

    modules = SOURCE / "ultralytics/nn/modules"
    for path in (ROOT / "train/custom_modules").glob("*.py"):
        shutil.copyfile(path, modules / path.name)
    print(f"Prepared Ultralytics v8.3.0 with custom layers in {SOURCE}")


if __name__ == "__main__":
    main()
