"""Offline test of the two training trees and seven reference configurations."""
import hashlib
import json
from pathlib import Path
import unittest

import numpy as np
from datasets.fathomnet import build_fathomnet_hierarchies

ROOT = Path(__file__).resolve().parent


class TestArchive(unittest.TestCase):
    def test_profiles(self):
        meta = ROOT / "metadata"
        profiles = json.loads((ROOT / "experiments/profiles.json").read_bytes())
        labels = sorted(json.loads((meta / "classes.json").read_bytes()), key=lambda c: c["class_id"])
        self.assertEqual(len(labels), 79)
        original = meta / "taxonomy_fathomnet2025.json"
        adapted = meta / "new_taxonomy_fathomnet2025_classification.json"
        ids = set()
        for tree in ("adapted", "original"):
            profile = profiles[tree]
            runs = profile["experiments"]
            self.assertEqual(sum(r["completed"] for r in runs), 15 if tree == "adapted" else 3)
            for path, key in [(original, "original_sha256"), (adapted, "adapted_sha256")]:
                self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),
                                 profile["fathomnet_taxonomies"][key])
            data = build_fathomnet_hierarchies(labels, adapted, original, training_hierarchy=tree)
            distances = data["normalized_distances"]
            self.assertEqual(distances.shape, (79, 79))
            for r in runs:
                if not r["benchmark"]:
                    continue
                ids.add(r["benchmark"])
                if r["variant"] == "soft":
                    target = int(r["benchmark"][1:]) / 100
                    weights = np.exp(-r["parameter"] * distances)
                    actual = (1 / weights.sum(axis=1)).mean()
                    self.assertAlmostEqual(float(actual), target, delta=0.001)
        self.assertEqual(ids, {"CE", "O20", "O50", "O70", "A20", "A50", "A70"})


if __name__ == "__main__":
    unittest.main()
