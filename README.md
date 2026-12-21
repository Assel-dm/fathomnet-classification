# FathomNet FGVC 2025 · Hierarchical classification

ConvNeXt-Tiny classifies annotated regions of interest into 79 FathomNet categories. This repository archives two training campaigns with the original and adapted taxonomies. A single seed (42) was used. Categories can correspond to different taxonomic ranks.

| Training tree | Completed runs | Incomplete | Benchmark checkpoints |
|---|---:|---:|---:|
| Adapted | 15 | 0 | 4 |
| Original | 3 | 1 | 3 |

The **19 checkpoints** include one incomplete original-tree HXE run with α = 0.2. It is stored separately without a validation score. The adapted-tree HXE run with the same α is a different, completed experiment.

## Results and assets

- [Validation results, run identifiers and checkpoint hashes](archive/runs.csv)
- [Offline comparison table](archive/index.html) · Download the HTML and open it locally.
- [Release inventory](archive/assets.csv) · [SHA-256 checksums](archive/SHA256SUMS) · [Coverage of reports and data manifests](archive/coverage.md)
- [Repository releases](https://github.com/Assel-dm/fathomnet-classification/releases) · Expected tag `fgvc-classification-2026-v1`

The tables use a semicolon delimiter. The release archives are separate from Git and become available when the release is published. Extract the selected ZIP files into the same empty directory to rebuild the campaign structure. Each weights archive stores the best checkpoint at the training run's original relative path. The results archives contain the available configuration files, reports, plots, training histories, predictions and metrics. The incomplete archive is optional. Resume checkpoints, private runtime files and original image folders are excluded.

## Installation and verification

Run the following commands from the repository root with Python 3.10 or later. Select a compatible PyTorch and torchvision build for your hardware. Historical versions are recorded in [the profiles](experiments/profiles.json). The requirements file does not lock the entire environment.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirement.txt
python config.py
python -m unittest -v test_fgvc_archive
```

The test uses the bundled class map and both taxonomies. It needs no GPU or image downloads. Running config.py only displays the selected runs.

## Dataset

The saved split contains 17,095 training, 3,241 validation and 3,334 test crops. The archive comparison uses **validation only**. A prepared dataset needs metadata/classes.json, metadata/crops.csv and the referenced crop files. The repository metadata directory contains a reference class map, the recorded preparation settings and both taxonomies.

```bash
export FGVC_DATASET_ROOT="$HOME/datasets/fathomnet/classification_fgvc2025_v1"
export FGVC_OUTPUT_ROOT="$HOME/results/fgvc_replay"
```

To reconstruct crops from the original labelled annotations and images, supply the existing split manifest. See archive/coverage.md for availability. A newly generated split does not establish equivalence to the archived results.

```bash
python scripts/prepare_fathomnet_classification.py \
  --coco /path/to/dataset_train.json \
  --split-manifest /path/to/split_manifest.json \
  --images-dir /path/to/images \
  --output "$FGVC_DATASET_ROOT"
```

## Training and evaluation

The general training settings were full fine-tuning, batch size 32, learning rate 1e-5, up to 80 epochs, early stopping patience 8 and AutoAugment. The archived runs cover cross-entropy, hierarchical cross-entropy (HXE) and soft labels. Choose a tree with FGVC_TREE. The default is adapted. FGVC_RUN selects complete, benchmark, or one exact run folder name from the table. The default is complete. FGVC_WORKERS and FGVC_DEVICE override loader and device settings.

```bash
# Train only the adapted-tree 50% soft-label run in a new output directory
FGVC_TREE=adapted FGVC_RUN=soft_4p849_seed42 python main.py

# Inspect the three original-tree benchmark runs
FGVC_TREE=original FGVC_RUN=benchmark python config.py
```

For validation from saved weights, extract the weight archives into a **fresh working directory**, keeping the campaign folders intact. Use a copy of the checkpoints and a new evaluation directory so that the original outputs remain untouched. Extracting the historical campaign.json into that directory may trigger the existing environment consistency guard. Use trusted checkpoints only.

```bash
FGVC_OUTPUT_ROOT="$HOME/results/fgvc_eval" FGVC_MODE=evaluate FGVC_TREE=original FGVC_RUN=benchmark python main.py
```

To rebuild plots, use FGVC_MODE=plots on a working copy of a results directory. Plots use all available runs in the selected campaign. The inherited CALMIP and iNaturalist helpers are historical utilities. Use config.py and main.py for FGVC.

## Seven configurations shared with the benchmark

| ID | Loss | Tree | β | Target mean probability on the true class |
|---|---|---|---:|---:|
| CE | Cross-entropy | Stored with adapted runs | — | — |
| O20 | Soft labels | Original | 4.982 | 20% |
| O50 | Soft labels | Original | 8.257 | 50% |
| O70 | Soft labels | Original | 11.2 | 70% |
| A20 | Soft labels | Adapted | 3.213 | 20% |
| A50 | Soft labels | Adapted | 4.849 | 50% |
| A70 | Soft labels | Adapted | 5.957 | 70% |

The training tree determines the normalized distances for soft labels. Evaluation retains both edge-count distance matrices. AHD@1 is reported separately for each tree. Compare runs using the same evaluation tree and split. Top-1 and macro F1 use a 0 to 1 scale in the CSV. Blank values indicate unavailable metrics. These values come from saved evaluations and are not recomputed during archiving.

This is the classification archive. The cross-model benchmark also includes YOLO and SAM3. The classification source snapshot is based on commit 3e11a3d138ea30a7c3d17aa7ede7c8db14ba5a56 and the two Sureli training copies.
