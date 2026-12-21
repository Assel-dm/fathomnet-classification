"""Load prepared FGVC 2025 crops and their taxonomies."""

import csv
import hashlib
import json
from pathlib import Path, PurePosixPath

import numpy as np
import pandas as pd


SPLIT_KEYS = {
    "train": "train",
    "val": "validation",
    "test": "test",
}


def load_fathomnet(
    root,
    taxonomy_adapted=None,
    taxonomy_original=None,
    training_hierarchy="adapted",
):
    """Return class metadata and (image_path, class_id) samples per split."""
    if training_hierarchy not in {"adapted", "original"}:
        raise ValueError(
            "training_hierarchy must be adapted or original."
        )

    if training_hierarchy == "original" and (
        taxonomy_adapted is None or taxonomy_original is None
    ):
        raise ValueError(
            "Supply both FGVC taxonomy files for original training."
        )

    root = Path(root).expanduser().resolve()
    metadata = root / "metadata"

    with (metadata / "classes.json").open(
        encoding="utf-8-sig"
    ) as handle:
        classes = sorted(
            json.load(handle),
            key=lambda row: row["class_id"],
        )

    if not classes or [
        row["class_id"] for row in classes
    ] != list(range(len(classes))):
        raise ValueError(
            "classes.json must contain contiguous class IDs starting at 0."
        )

    class_names = [row["name"] for row in classes]

    if len(set(class_names)) != len(class_names):
        raise ValueError(
            "classes.json contains duplicate class names."
        )

    samples = {
        key: []
        for key in SPLIT_KEYS.values()
    }

    seen_annotations = set()
    source_splits = {}
    manifest = metadata / "crops.csv"

    with manifest.open(
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        reader = csv.DictReader(handle)

        required = {
            "path",
            "split",
            "class_id",
            "category_id",
            "image_id",
            "annotation_id",
        }

        missing = required - set(reader.fieldnames or ())

        if missing:
            raise ValueError(
                f"{manifest}: missing columns {sorted(missing)}."
            )

        for row in reader:
            location = f"{manifest}:{reader.line_num}"
            split = row["split"]

            if split not in SPLIT_KEYS:
                raise ValueError(
                    f"{location}: unknown split {split!r}."
                )

            class_id = int(row["class_id"])

            if not 0 <= class_id < len(classes):
                raise ValueError(
                    f"{location}: unknown class_id {class_id}."
                )

            label = classes[class_id]

            if int(row["category_id"]) != label["source_category_id"]:
                raise ValueError(
                    f"{location}: class_id and COCO category_id disagree."
                )

            image_id = int(row["image_id"])
            annotation_id = int(row["annotation_id"])

            if source_splits.setdefault(image_id, split) != split:
                raise ValueError(
                    f"{location}: source image {image_id} crosses splits."
                )

            if annotation_id in seen_annotations:
                raise ValueError(
                    f"{location}: duplicate annotation {annotation_id}."
                )

            seen_annotations.add(annotation_id)

            relative = PurePosixPath(row["path"])

            expected_parts = (
                split,
                label["directory"],
                f"{image_id}_{annotation_id}.png",
            )

            if relative.parts != expected_parts or ".." in relative.parts:
                raise ValueError(
                    f"{location}: unexpected crop path {row['path']!r}."
                )

            path = root.joinpath(*relative.parts)

            if not path.is_file():
                raise FileNotFoundError(path)

            samples[SPLIT_KEYS[split]].append(
                (path, class_id)
            )

    for split, entries in samples.items():
        if not entries:
            raise ValueError(
                f"{manifest}: no crops in {split}."
            )

    data = {
        "name": "fathomnet",
        "root": root,
        "samples": samples,
        "class_names": class_names,
        # Legacy key used to determine the classifier output size.
        "species": class_names,
        "taxonomy": pd.DataFrame(
            {
                "species": class_names,
                "taxon": class_names,
                "source_category_id": [
                    row["source_category_id"]
                    for row in classes
                ],
            }
        ),
    }

    if taxonomy_adapted is not None or taxonomy_original is not None:
        if taxonomy_adapted is None or taxonomy_original is None:
            raise ValueError(
                "Supply both FGVC taxonomy files."
            )

        data.update(
            build_fathomnet_hierarchies(
                classes,
                taxonomy_adapted,
                taxonomy_original,
                training_hierarchy=training_hierarchy,
            )
        )

    return data


def _read_fgvc_taxonomy(path, crop_classes):
    """Return the tree and ordered root-to-class paths."""
    path = Path(path).expanduser()
    raw = path.read_bytes()
    tree = json.loads(raw.decode("utf-8-sig"))

    entries = sorted(
        tree["classes"],
        key=lambda entry: entry["class_id"],
    )

    keys = (
        "class_id",
        "name",
        "source_category_id",
    )

    expected = [
        tuple(entry[key] for key in keys)
        for entry in crop_classes
    ]

    actual = [
        tuple(entry[key] for key in keys)
        for entry in entries
    ]

    if actual != expected:
        raise ValueError(
            f"{path}: class IDs, names or source category IDs "
            "differ from classes.json."
        )

    nodes = {
        node["id"]: node
        for node in tree["nodes"]
    }

    paths = []

    for entry in entries:
        lineage = []
        seen = set()
        node_id = entry["node_id"]

        while node_id is not None:
            if node_id not in nodes or node_id in seen:
                raise ValueError(
                    f"{path}: invalid parent chain for {entry['name']}."
                )

            seen.add(node_id)
            node = nodes[node_id]
            lineage.append(node)
            node_id = node["parent"]

        if not lineage:
            raise ValueError(
                f"{path}: empty lineage for {entry['name']}."
            )

        paths.append(lineage[::-1])

    if len({
        lineage[0]["id"]
        for lineage in paths
    }) != 1:
        raise ValueError(
            f"{path}: class lineages do not share a root."
        )

    fingerprint = hashlib.sha256(raw).hexdigest()

    return tree, entries, paths, fingerprint


def _edge_distances(paths):
    """Count edges between every pair of classes in crop class order."""
    ids = [
        tuple(node["id"] for node in lineage)
        for lineage in paths
    ]

    matrix = np.zeros(
        (len(ids), len(ids)),
        dtype=np.int32,
    )

    for i, left in enumerate(ids):
        for j, right in enumerate(ids[:i]):
            shared = 0

            for a, b in zip(left, right):
                if a != b:
                    break
                shared += 1

            distance = len(left) + len(right) - 2 * shared

            matrix[i, j] = distance
            matrix[j, i] = distance

    return matrix


def _one_hot_groups(groups):
    """Build one row per class and one column per ancestor."""
    codes, ancestors = pd.factorize(
        np.asarray(groups, dtype=object),
        sort=False,
    )

    return np.eye(
        len(ancestors),
        dtype=np.float32,
    )[codes]


def _original_hxe_mappings(entries, paths):
    """Partition outputs at each original edge depth for variable-depth HXE.

    A label attached to an internal taxon represents the direct annotation at
    that taxon. Its descendants remain different output labels.

    Beyond a class's taxon depth, a private class token represents that direct
    annotation. Repeating this singleton at later depths introduces only zero
    conditional-loss terms.

    These computational partitions do not modify biological distances.
    """
    max_depth = max(
        len(lineage) - 1
        for lineage in paths
    )

    mappings = {}

    # HXE already starts with the fine-class partition at the deepest depth.
    # Supply only the coarser partitions.
    for depth in range(1, max_depth):
        groups = [
            (
                f"node:{lineage[depth]['id']}"
                if depth < len(lineage)
                else f"class:{entry['class_id']}"
            )
            for entry, lineage in zip(entries, paths)
        ]

        mappings[f"depth_{depth}"] = _one_hot_groups(groups)

    return mappings

def build_fathomnet_hierarchies(
    crop_classes,
    taxonomy_adapted,
    taxonomy_original,
    training_hierarchy="adapted",
):
    """Select an MBM training hierarchy and expose both evaluation distances."""
    if training_hierarchy not in {"adapted", "original"}:
        raise ValueError(
            "training_hierarchy must be adapted or original."
        )

    (
        adapted,
        adapted_classes,
        adapted_paths,
        adapted_sha,
    ) = _read_fgvc_taxonomy(
        taxonomy_adapted,
        crop_classes,
    )

    (
        original,
        original_classes,
        original_paths,
        original_sha,
    ) = _read_fgvc_taxonomy(
        taxonomy_original,
        crop_classes,
    )

    if "training_tree" in original or "training_tree" not in adapted:
        raise ValueError(
            "FGVC requires an original taxonomy "
            "and an adapted training taxonomy."
        )

    levels = adapted["training_tree"]["levels"]

    if (
        not levels
        or len(set(levels)) != len(levels)
        or levels[-1] != "species"
    ):
        raise ValueError(
            "Expected unique training levels ending in species."
        )

    leaf_ids = [
        entry["node_id"]
        for entry in adapted_classes
    ]

    parent_ids = {
        node["parent"]
        for node in adapted["nodes"]
    }

    if (
        len(set(leaf_ids)) != len(leaf_ids)
        or any(node in parent_ids for node in leaf_ids)
    ):
        raise ValueError(
            "Each FGVC output label must have its own terminal leaf."
        )

    for new, old, new_path, old_path in zip(
        adapted_classes,
        original_classes,
        adapted_paths,
        original_paths,
    ):
        if [
            node["training_level"]
            for node in new_path
        ] != levels:
            raise ValueError(
                f"Adapted levels are misaligned for {new['name']}."
            )

        original_ids_in_adapted = [
            node["id"]
            for node in new_path
            if node["kind"] == "taxon"
        ]

        original_ids = [
            node["id"]
            for node in old_path
        ]

        if (
            new["original_node_id"] != old["node_id"]
            or original_ids_in_adapted != original_ids
        ):
            raise ValueError(
                f"Original lineage differs for {new['name']}."
            )

    # Default: preserve the existing adapted-tree training representation.
    ranks = [
        rank
        for rank in levels
        if rank != "root"
    ]

    mappings = {
        rank: _one_hot_groups(
            [
                lineage[levels.index(rank)]["id"]
                for lineage in adapted_paths
            ]
        )
        for rank in ranks[:-1]
    }

    adapted_distances = _edge_distances(adapted_paths)
    original_distances = _edge_distances(original_paths)

    training_distances = adapted_distances

    fingerprints = {
        "adapted_sha256": adapted_sha,
        "original_sha256": original_sha,
    }

    if training_hierarchy == "original":
        mappings = _original_hxe_mappings(
            original_classes,
            original_paths,
        )

        ranks = [*mappings, "species"]
        training_distances = original_distances

        # Added only in original mode to preserve existing adapted signatures.
        fingerprints["training_hierarchy"] = "original"

    evaluation_mappings = {}
    rank_known = {}

    for rank in (
        "kingdom",
        "phylum",
        "class",
        "order",
        "family",
        "genus",
    ):
        ancestors = [
            next(
                (
                    node["id"]
                    for node in reversed(lineage)
                    if node["rank"] == rank
                ),
                "",
            )
            for lineage in original_paths
        ]

        known = np.asarray([
            bool(node_id)
            for node_id in ancestors
        ])

        if known.any():
            # Unknown ranks receive a separate prediction bucket.
            evaluation_mappings[rank] = _one_hot_groups(ancestors)
            rank_known[rank] = known

    return {
        "ranks": ranks,
        "mappings": mappings,
        "normalized_distances": (
            training_distances.astype(np.float32)
            / max(1, int(training_distances.max()))
        ),
        "distance_matrix": original_distances,
        "distance_matrix_adapted": adapted_distances,
        "evaluation_mappings": evaluation_mappings,
        "evaluation_rank_known": rank_known,
        "fathomnet_original_taxonomy": original,
        "fathomnet_taxonomy_fingerprints": fingerprints,
    }
