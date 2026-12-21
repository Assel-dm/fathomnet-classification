"""Portable FGVC 2025 campaign profiles from the archived run metadata."""
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROFILES = json.loads((ROOT / "experiments" / "profiles.json").read_text(encoding="utf-8"))
FATHOMNET_TRAINING_HIERARCHY = os.getenv("FGVC_TREE", "adapted")
if FATHOMNET_TRAINING_HIERARCHY not in PROFILES:
    raise ValueError("FGVC_TREE must be adapted or original")
p = PROFILES[FATHOMNET_TRAINING_HIERARCHY]
DATASET = "fathomnet"
DATASET_ROOT = Path(os.getenv("FGVC_DATASET_ROOT") or Path.home() / "datasets" / "fathomnet" / "classification_fgvc2025_v1").expanduser()
OUTPUT_ROOT = Path(os.getenv("FGVC_OUTPUT_ROOT") or Path.home() / "results" / "fgvc_replay").expanduser()
FATHOMNET_TAXONOMY_ORIGINAL = ROOT / "metadata" / "taxonomy_fathomnet2025.json"
FATHOMNET_TAXONOMY_ADAPTED = ROOT / "metadata" / "new_taxonomy_fathomnet2025_classification.json"
EXPERIMENT_NAME = p["name"]
MODEL_KEY = p["model"]["key"]
PRETRAINED = p["pretrained"]
IMAGE_SIZE = p["model"]["image_size"][0]
HEAD_DROPOUT = p["model"]["head_dropout"]
FREEZE_BATCH_NORM = p["model"]["freeze_bn"]
AUGMENTATION = p["augmentation"]
METHOD = "mbm"
HXE_NORMALIZE_WEIGHTS = False
SEEDS = [42]
STAGES = ["full"]
DEVICE = os.getenv("FGVC_DEVICE", "auto")
BATCH_SIZE = p["batch_size"]
NUM_WORKERS = int(os.getenv("FGVC_WORKERS", p["num_workers"]))
STAGE_SETTINGS = {"full": p["training"]}
# Exclude incomplete runs by default. Allow an exact directory name for a replay.
selection = os.getenv("FGVC_RUN", "complete")
chosen = [r for r in p["experiments"] if (
    (selection == "complete" and r["completed"]) or
    (selection == "benchmark" and r["benchmark"]) or
    selection == r["run"].split("/")[1]
)]
if not chosen:
    raise ValueError("Unknown FGVC_RUN for this tree. Choose complete, benchmark, or an exact run name.")
EXPERIMENTS = [(r["variant"], r["parameter"]) for r in chosen]
MODE = os.getenv("FGVC_MODE", "train")
if MODE not in ("train", "evaluate", "plots"):
    raise ValueError("FGVC_MODE must be train, evaluate or plots")
RUN_TRAINING = MODE == "train"
RESUME_TRAINING = True
EVALUATE_VALIDATION = MODE != "plots"
EVALUATE_TEST = False
SAVE_PROBABILITIES = False
MAKE_PLOTS = MODE != "evaluate"
PREVIEW_AUGMENTATIONS = MODE == "train"

if __name__ == "__main__":
    print("Campaign", EXPERIMENT_NAME)
    print("Dataset", DATASET_ROOT)
    print("Output", OUTPUT_ROOT / EXPERIMENT_NAME)
    print("Mode", MODE)
    for record in chosen:
        print(record["run"], record["benchmark"] or "-", "complete" if record["completed"] else "incomplete")
