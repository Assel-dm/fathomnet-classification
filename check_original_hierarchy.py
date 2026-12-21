"""CPU-only check of the selected original FGVC hierarchy and MBM losses.

Run from the root of the isolated classification checkout:
    python check_original_hierarchy.py
"""

import numpy as np
import torch

import config as cfg

from datasets.fathomnet import load_fathomnet
from methods.mbm import (
    beta_for_target_mass,
    soft_label_statistics,
    build_loss,
)


if cfg.DATASET != "fathomnet" or cfg.METHOD != "mbm":
    raise SystemExit(
        "Expected DATASET='fathomnet' and METHOD='mbm'."
    )

if getattr(
    cfg,
    "FATHOMNET_TRAINING_HIERARCHY",
    "adapted",
) != "original":
    raise SystemExit(
        "Set FATHOMNET_TRAINING_HIERARCHY='original' in config.py."
    )


data = load_fathomnet(
    cfg.DATASET_ROOT,
    taxonomy_adapted=cfg.FATHOMNET_TAXONOMY_ADAPTED,
    taxonomy_original=cfg.FATHOMNET_TAXONOMY_ORIGINAL,
    training_hierarchy="original",
)

assert (
    data["fathomnet_taxonomy_fingerprints"]["training_hierarchy"]
    == "original"
)

distances = data["distance_matrix"]

np.testing.assert_array_equal(
    data["normalized_distances"],
    (
        distances.astype(np.float32)
        / max(1, int(distances.max()))
    ),
)


experiments = []

for target in (0.20, 0.50, 0.70, 0.90):
    beta = beta_for_target_mass(
        data["normalized_distances"],
        target,
    )

    statistics = soft_label_statistics(
        data["normalized_distances"],
        beta,
    )

    if abs(
        statistics["true_class_mass"] - target
    ) > 0.001:
        raise RuntimeError(
            f"Beta calibration failed for {target}: "
            f"{statistics}"
        )

    print(
        f"Target={target:.0%} "
        f"beta={beta:.3f} "
        f"mean={statistics['true_class_mass']:.4%}"
    )

    experiments.append(("soft", beta))


calibrated = [
    parameter
    for _, parameter in experiments
]

for variant, parameter in cfg.EXPERIMENTS:
    if variant == "soft" and not any(
        abs(parameter - beta) < 0.0006
        for beta in calibrated
    ):
        raise SystemExit(
            f"Soft beta={parameter} is not one of the "
            "calibrated original-tree values. "
            f"Update config.py using {experiments}."
        )


torch.manual_seed(42)

n_classes = len(data["species"])

targets = torch.arange(
    n_classes,
    dtype=torch.long,
)

logits = torch.randn(
    n_classes,
    n_classes,
    requires_grad=True,
)

ce = torch.nn.functional.cross_entropy(
    logits,
    targets,
)

# Check the unnormalised identity HXE(alpha=0) = CE.
hxe_zero = build_loss(
    "hxe",
    0.0,
    data,
    False,
)(logits, targets)

torch.testing.assert_close(
    hxe_zero,
    ce,
)


for variant, parameter in cfg.EXPERIMENTS:
    logits.grad = None

    criterion = build_loss(
        variant,
        parameter,
        data,
        getattr(
            cfg,
            "HXE_NORMALIZE_WEIGHTS",
            False,
        ),
    )

    loss = criterion(
        logits,
        targets,
    )

    assert torch.isfinite(loss), (
        variant,
        parameter,
        loss,
    )

    loss.backward()

    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()

    print(
        f"CPU loss/backward OK: "
        f"{variant} {parameter}, "
        f"loss={loss.item():.6f}"
    )


print("Soft selection:", experiments)

print(
    "Original-tree check PASSED. "
    "No training was launched."
)
