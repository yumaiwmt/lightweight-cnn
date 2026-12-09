#!/bin/bash

#SBATCH --job-name=yuma-yolo-training
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=0-06:00:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --mail-user=yuma.iwamoto1@gmail.com
#SBATCH --mail-type=END,FAIL

set -euo pipefail

# A CVMFS C++ preload can prevent host commands such as /usr/bin/env from starting.
unset LD_PRELOAD

module load StdEnv/2023
module load gcc/12.3
module load python/3.11.5
module load cuda/12.2

WORK_DIR="$HOME/scratch/utfr_deep_repo"
TRAIN_DIR="$HOME/scratch/utfr_dv/train"
MODEL="$TRAIN_DIR/../models/M0_yolov8_baseline.yaml"
CONFIG="$TRAIN_DIR/cfg/v3.yaml"
DATA="$WORK_DIR/data_preprocessed/data.yaml"

cd "$WORK_DIR"
source .venvs/yolo/bin/activate

GCC_LIB="$(readlink -f "$(g++ -print-file-name=libstdc++.so.6)")"
export YOLO_CPP_LIBRARY="$GCC_LIB"
export YOLO_CONFIG_DIR="$WORK_DIR/.cache/ultralytics"
mkdir -p "$YOLO_CONFIG_DIR"

echo "C++ library: $YOLO_CPP_LIBRARY"
python -c "import ctypes, os; ctypes.CDLL(os.environ['YOLO_CPP_LIBRARY'], mode=ctypes.RTLD_GLOBAL); import cv2; print('OpenCV OK:', cv2.__version__)"
PYTHONPATH="$TRAIN_DIR/../vendor/ultralytics${PYTHONPATH:+:$PYTHONPATH}" \
    python -c "import ctypes, os; ctypes.CDLL(os.environ['YOLO_CPP_LIBRARY'], mode=ctypes.RTLD_GLOBAL); import ultralytics; print('YOLO location:', ultralytics.__file__)"

export WANDB_ENTITY="utfr_dv"
export WANDB_PROJECT="yolo-dataset-comparison"
export WANDB_MODE=online

python -u "$TRAIN_DIR/train_yolo_variants.py" \
    --model "$MODEL" \
    --config "$CONFIG" \
    --data "$DATA" \
    --wandb \
    "$@"
