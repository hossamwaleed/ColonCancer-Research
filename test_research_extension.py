"""Isolated synthetic-only checks. Never imports/loads either foundation model."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

from prefeature import core as c, pipeline as p
from prefeature.chaoyang import annotations, audit
from prefeature.features import (atomic_array, checked_array, check_partitions,
                                 checkpoint_contract, default_experiment, fuse, phase32)
from prefeature.experiments import bootstrap, grouped_cv_indices, metrics, standardize
from prefeature.loaders import prepare_four_class_views
from test_prefeature import specs


class ResearchExtensionTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    def dataset(self):
        root = self.root/"Chaoyang"
        for part in ("train", "test"):
            (root/part).mkdir(parents=True)
            rng = np.random.default_rng(3 if part == "train" else 8)
            Image.fromarray(rng.integers(20, 240, (32, 32, 3), dtype=np.uint8)).save(root/part/"normal.png")
            c.save(root/(part+".json"), [{"name": part+"/normal.png", "label": 0, "reviewer_label": 0}])
        (root/"README.md").write_text("Synthetic test fixture: no real patient data", encoding="utf-8")
        return root

    def records(self):
        return [{"source_image_id": f"{s}_{label}", "source_dataset": "synthetic", "split": s,
                 "class_id": str(label), "sha256": c.digest([s, label]),
                 "candidate_grouping_identifier": f"group_{s}_{label}", "verified_patient_id": f"patient_{s}_{label}"}
                for s in ("train", "validation", "test") for label in range(2)]

    def test_strict_annotation_schema_and_paths(self):
        root = self.dataset()
        records, provenance = annotations(root)
        self.assertEqual(len(records), 2)
        self.assertEqual(len(provenance), 3)
        for entry in ({"name": "train/normal.png", "label": True},
                      {"name": "../normal.png", "label": 0},
                      {"name": "test/normal.png", "label": 0}):
            c.save(root/"train.json", [entry])
            with self.assertRaises(ValueError):
                annotations(root)

    def test_audit_keeps_original_partition_and_unknown_patients(self):
        root = self.dataset()
        cfg = p.default_config(str(self.root), "synthetic")
        cfg["chaoyang_root"] = str(root)
        before = {str(f): c.sha(f) for f in root.rglob("*") if f.is_file()}
        with patch.object(p, "inputs", return_value=([], {}, {}, {})):
            result = audit(cfg)
        summary = c.load(result/"audit_summary.json")
        self.assertEqual(summary["normal_images"], 2)
        self.assertIsNone(summary["true_independent_case_count"])
        self.assertTrue(all(r["split"] == "" for r in c.rows(result/"normal_inventory.csv")))
        self.assertEqual(before, {str(f): c.sha(f) for f in root.rglob("*") if f.is_file()})
        c.verify(result)

    def test_audit_exact_duplicates_preserve_cross_label_evidence(self):
        root = self.dataset()
        (root/"test/normal.png").write_bytes((root/"train/normal.png").read_bytes())
        c.save(root/"test.json", [{"name": "test/normal.png", "label": 3}])
        cfg = p.default_config(str(self.root), "synthetic")
        cfg["chaoyang_root"] = str(root)
        with patch.object(p, "inputs", return_value=([], {}, {}, {})):
            result = audit(cfg)
        edges = c.rows(result/"overlap_edges.csv")
        self.assertEqual(edges[0]["kind"], "exact")
        all_records = c.rows(result/"combined_duplicate_registry.csv")
        self.assertEqual(len({r["candidate_grouping_identifier"] for r in all_records}), 1)
        self.assertEqual(len(c.rows(result/"normal_inventory.csv")), 1)

    def test_leakage_checks_hashes_and_groups(self):
        records = self.records()
        self.assertTrue(check_partitions(records, True)["patient_independence_supported"])
        for field in ("sha256", "candidate_grouping_identifier", "verified_patient_id"):
            broken = copy.deepcopy(records)
            broken[2][field] = broken[0][field]
            with self.assertRaisesRegex(ValueError, "contamination"):
                check_partitions(broken)
        records[0].pop("verified_patient_id")
        with self.assertRaisesRegex(ValueError, "Verified groups"):
            check_partitions(records, True)

    def test_fusion_and_nonfinite_rejection(self):
        g = np.array([[3., 4.], [0., 0.]], dtype=np.float32)
        l = np.ones((2, 3), dtype=np.float32)
        z = fuse(g, l, "normalized_concat")
        np.testing.assert_allclose(z[0, :2], [.6, .8])
        np.testing.assert_allclose(np.linalg.norm(z[:, 2:], axis=1), 1, atol=1e-6)
        self.assertTrue(np.isfinite(z).all())
        self.assertEqual(fuse(g, l, "concat").shape, (2, 5))
        with self.assertRaises(ValueError):
            fuse(g[:1], l, "concat")
        g[0, 0] = np.nan
        with self.assertRaises(ValueError):
            fuse(g, l, "global")

    def test_scaler_never_fits_heldout_values(self):
        x = np.array([[0., 2.], [2., 4.], [1000., -1000.]], dtype=np.float32)
        z, mean, std = standardize(x, np.array([0, 1]))
        np.testing.assert_array_equal(mean, [1., 3.])
        np.testing.assert_array_equal(std, [1., 1.])
        np.testing.assert_array_equal(z[-1], [999., -1003.])

    def test_feature_checkpoint_integrity(self):
        path = self.root/"feature.npy"
        expected = atomic_array(path, np.ones((2, 5)))
        self.assertEqual(checked_array(path, expected).dtype, np.float32)
        path.write_bytes(b"corrupt")
        with self.assertRaisesRegex(ValueError, "checksum"):
            checked_array(path, expected)

    def test_missing_gate_blocks_before_model_loading(self):
        cfg = default_experiment(str(self.root))
        cfg["run_id"] = "synthetic"
        with patch("prefeature.features.load_encoder") as loader:
            with self.assertRaisesRegex(ValueError, "Gate 1"):
                phase32(cfg)
            loader.assert_not_called()

    def test_checkpoint_revision_and_config_hash_checked_without_torch(self):
        folder = self.root/"weights"
        folder.mkdir()
        c.save(folder/"config.json", {"synthetic": True})
        (folder/"model.safetensors").write_bytes(b"synthetic placeholder never loaded")
        spec = specs()["uni2_h"]
        spec["official_config_sha256"] = c.sha(folder/"config.json")
        record = {"repo_id": spec["repo_id"], "revision": spec["revision"],
                  "files": {name: c.sha(folder/name) for name in ("config.json", "model.safetensors")}}
        c.save(folder/"snapshot.json", record)
        cfg = {"checkpoints": {"uni2_h": {"directory": str(folder), "snapshot_sha256": c.sha(folder/"snapshot.json")}}}
        checkpoint_contract("uni2_h", spec, cfg)
        spec["revision"] = "b"*40
        with self.assertRaisesRegex(ValueError, "revision"):
            checkpoint_contract("uni2_h", spec, cfg)

    def test_four_class_views_reuse_native_patch_geometry(self):
        root = self.root/"prep"
        source = self.root/"source.png"
        Image.new("RGB", (512, 512), (150, 80, 130)).save(source)
        (root/"phase28").mkdir(parents=True)
        record = {"source_image_id": "synthetic", "source_dataset": "synthetic", "four_class_id": "3",
                  "split": "test", "sha256": c.sha(source), "width": "512", "height": "512"}
        c.table(root/"phase28/four_class_split_manifest.csv", [record])
        c.seal(root/"phase28")
        (root/"phase24_four_class_apply").mkdir()
        c.table(root/"phase24_four_class_apply/processed_source_manifest.csv", [{"source_image_id": "synthetic",
                "processed_path": str(source), "processed_sha256": c.sha(source), "method": "none"}])
        c.seal(root/"phase24_four_class_apply")
        with patch("prefeature.core.guard", return_value={"experimental_design": "four_class_global_local", "full_four_class_preprocessing": True}):
            output = prepare_four_class_views(root, root/"four_class_views", specs(), "four_class_global_local")
        self.assertEqual(len(c.rows(output/"local_view_manifest.csv")), 9)
        g = c.rows(output/"global_view_manifest.csv")[0]
        with Image.open(g["path"]) as im:
            self.assertEqual(im.size, (224, 224))
        self.assertEqual(c.sha(source), record["sha256"])

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn unavailable")
    def test_metrics_missing_class_auc_and_bootstrap_block(self):
        y = np.array([0, 1, 0, 1])
        probability = np.array([[.8, .2], [.2, .8], [.7, .3], [.1, .9]])
        m = metrics(y, probability, [0, 1])
        self.assertEqual(m["macro_f1"], 1.)
        self.assertEqual(m["roc_auc_macro_ovr"], 1.)
        self.assertIsNone(metrics(y[:1], probability[:1], [0, 1])["roc_auc_macro_ovr"])
        self.assertEqual(bootstrap(y, probability, [{"candidate_grouping_identifier": str(i)} for i in range(4)], [0, 1], 30, 1)["status"], "blocked")

    @unittest.skipUnless(importlib.util.find_spec("sklearn"), "scikit-learn unavailable")
    def test_cv_refuses_test_and_insufficient_verified_groups(self):
        records = self.records()
        with self.assertRaisesRegex(ValueError, "training partition"):
            grouped_cv_indices(records, 5, 1)
        train = [r for r in records if r["split"] == "train"]
        with self.assertRaisesRegex(ValueError, "Too few"):
            grouped_cv_indices(train, 5, 1)


if __name__ == "__main__":
    unittest.main()
