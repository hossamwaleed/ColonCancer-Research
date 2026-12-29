"""Synthetic-only coverage for preparation algorithms, all phase entry points and approval stops."""
import copy
import hashlib
import json
import tempfile
import unittest
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image

from prefeature import core as c, pipeline as p
from prefeature.descriptors import lab, from_lab, od, structure_metrics, summary
from prefeature.design import grouped_registry, source_probe, split_groups
from prefeature.loaders import BagDataset, PatchDataset, OPS, collate, d4_box, d4_image, tensor
from prefeature.stain import concentrations, fit_reference, stain_matrix, transform


def stained(seed, size=(240, 230)):
    rng = np.random.default_rng(seed)
    matrix = np.array([[.65, .70, .29], [.07, .99, .11]])
    cs = rng.gamma(1.5, .3, (size[1]*size[0], 2))
    a = np.round(255*np.exp(-(cs @ matrix))).astype(np.uint8).reshape((size[1], size[0], 3))
    a[:4] = 255
    return Image.fromarray(a)


def specs():
    return {slug: {"repo_id": repo, "revision": "a"*40,
                   "official_config_sha256": "e"*64,
                   "preprocessing_spec_sha256": "f"*64,
                   "resolved_config": {"input_size": [3, 224, 224], "interpolation": "bicubic",
                                       "crop_pct": .9, "mean": [.5]*3, "std": [.25]*3}}
            for slug, repo in p.legacy.MODELS.items()}


class Fixture(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()


class AlgorithmTests(Fixture):
    def test_lab_roundtrip_known_white_black(self):
        a = np.array([[[0, 0, 0], [255, 255, 255], [230, 120, 170]]], np.uint8)
        l = lab(a)
        np.testing.assert_allclose(l[0, 0], 0, atol=.001)
        np.testing.assert_allclose(l[0, 1], [100, 0, 0], atol=.001)
        self.assertLessEqual(np.abs(from_lab(l).astype(int)-a).max(), 1)

    def test_nnls_boundary_and_two_stains(self):
        matrix = np.array([[1., .1, .2], [.1, 1., .3]])
        actual = np.array([[.2, .8], [0., .5], [.6, 0.]])
        np.testing.assert_allclose(concentrations(actual @ matrix, matrix), actual, atol=1e-10)
        self.assertTrue((concentrations(np.array([[0., 1., 0.]]), matrix) >= 0).all())

    def test_training_only_reference_and_no_degenerate_fallback(self):
        rgb = stained(1)
        row = {"source_image_id": "a", "sha256": "f"*64, "split": "validation"}
        for method in ("none", "reinhard", "macenko", "vahadane"):
            with self.assertRaisesRegex(ValueError, "TRAINING"):
                fit_reference(rgb, row, method)
        with self.assertRaisesRegex(ValueError, "Insufficient"):
            fit_reference(Image.new("RGB", (224, 224), "white"), {**row, "split": "train"}, "macenko")

    def test_methods_preserve_geometry_background_and_baseline(self):
        rgb = stained(2)
        for method in ("none", "reinhard", "macenko"):
            params = fit_reference(rgb, {"source_image_id": "a", "sha256": "b", "split": "train"}, method)
            out = transform(rgb, params)
            self.assertEqual(out.size, rgb.size)
            self.assertEqual(np.asarray(out)[:4].tobytes(), np.asarray(rgb)[:4].tobytes())
            if method == "none":
                self.assertEqual(out.tobytes(), rgb.tobytes())

    def test_descriptors_structure_and_determinism(self):
        im = stained(3)
        self.assertEqual(summary(im), summary(im))
        self.assertAlmostEqual(structure_metrics(im, im)["block8_ssim_supporting"], 1.)
        self.assertAlmostEqual(structure_metrics(im, im)["tissue_mask_disagreement"], 0.)
        self.assertTrue(np.isfinite(od(im)).all())
        self.assertIn("H_concentration_p95_estimate", summary(im))

    def test_d4_coordinates_match_native_pixels_all_operations(self):
        im = Image.fromarray(np.arange(8*10*3, dtype=np.uint8).reshape(8, 10, 3))
        box = [2, 1, 7, 5]
        for op in OPS:
            newbox, size = d4_box(box, im.size, op)
            whole = d4_image(im, op)
            self.assertEqual(whole.size, tuple(size))
            self.assertEqual(whole.crop(newbox).tobytes(), d4_image(im.crop(box), op).tobytes())

    def test_tensor_exact_once_and_no_hidden_crop(self):
        rgb = Image.new("RGB", (224, 224), (255, 0, 128))
        value = tensor(rgb, specs()["uni2_h"])
        self.assertEqual(value.shape, (3, 224, 224))
        self.assertEqual(value.dtype, np.float32)
        np.testing.assert_allclose(value[:, 0, 0], [2., -2., (128/255-.5)/.25], atol=1e-6)
        with self.assertRaisesRegex(ValueError, "exactly once"):
            tensor(value, specs()["uni2_h"])
        with self.assertRaises(ValueError):
            tensor(Image.new("RGB", (230, 224)), specs()["uni2_h"])

    def test_collate_variable_bags_and_memory_stop(self):
        a = {"global": np.zeros((3, 224, 224), np.float32), "locals": np.ones((1, 3, 224, 224), np.float32),
             "class_id": 1, "source_image_id": "s", "local_ids": ["l"], "boxes": [[0, 0, 224, 224]]}
        b = {**a, "locals": np.ones((3, 3, 224, 224), np.float32)}
        result = collate([a, b])
        self.assertEqual(result["local_mask"].tolist(), [[True, False, False], [True, True, True]])
        self.assertEqual(float(result["locals"][0, 1:].sum()), 0.)
        with self.assertRaisesRegex(ValueError, "RAM"):
            collate([a, b], max_bytes=1)


class ProvenanceTests(Fixture):
    def test_stage_resume_and_modified_cache_or_config(self):
        s = c.Stage(self.root, "phase", {"v": 1}, {})
        self.assertEqual(s.cached("k", lambda: {"x": 42}), {"x": 42})
        self.assertEqual(s.cached("k", lambda: self.fail("recomputed cached work")), {"x": 42})
        with self.assertRaisesRegex(ValueError, "configuration"):
            c.Stage(self.root, "phase", {"v": 2}, {})
        path = next((s.path/"cache").glob("*.json"))
        value = c.load(path)
        value["payload"]["x"] = 100
        c.save(path, value)
        with self.assertRaisesRegex(ValueError, "changed"):
            s.cached("k", lambda: {})

    def test_no_approval_no_execution_and_evidence_tamper(self):
        for gate in (1, 2, 3):
            with self.assertRaisesRegex(ValueError, "approval is missing"):
                c.guard(self.root, gate)
        for name in c.GATES[1]:
            directory = self.root/name
            directory.mkdir()
            c.save(directory/"data.json", {"a": 1})
            if name == "phase24_screen":
                c.save(directory/"normalization_parameters.json", {"none": {"method": "none"}})
            c.seal(directory)
        decision = {"normalization_method": "none", "global_geometry": "full_field_square_pad_no_crop",
                    "model_input_geometry": "precomputed_224_no_second_crop", "rationale": "synthetic review"}
        with self.assertRaisesRegex(ValueError, "confirmation"):
            c.approve(self.root, 1, "Tester", decision, "yes")
        c.approve(self.root, 1, "Tester", decision, "I APPROVE GATE 1")
        self.assertEqual(c.guard(self.root, 1), decision)
        c.save(self.root/"phase23/data.json", {"a": 2})
        with self.assertRaisesRegex(ValueError, "changed"):
            c.guard(self.root, 1)

    def test_safe_paths_and_output_overlap(self):
        for value in ("../x", "/absolute", "C:/x", "a\\b"):
            with self.assertRaises(ValueError):
                c.safe(self.root, value)
        cfg = p.default_config(str(self.root), "run")
        cfg["output_root"] = cfg["dataset_root"]
        with self.assertRaisesRegex(ValueError, "overlaps"):
            p.run_root(cfg)

    def test_excel_is_ooxml_and_formula_text(self):
        path = self.root/"report.xlsx"
        c.workbook(path, {"QC": [{"id": "=HYPERLINK(1)", "value": 2}]})
        with zipfile.ZipFile(path) as z:
            xml = z.read("xl/worksheets/sheet1.xml").decode()
            self.assertIn('t="inlineStr"', xml)
            self.assertNotIn("<f>", xml)

    def test_bundled_audit_restore_is_exact_idempotent_and_never_overwrites(self):
        source = self.root/"bundle"
        source.mkdir()
        c.save(source/"audit_summary.json", {"audit_status": "complete"})
        c.save(source/"output_hashes.json", {"audit_summary.json": c.sha(source/"audit_summary.json")})
        c.save(source/"AUDIT_COMPLETE.json", {"output_hashes_sha256": c.sha(source/"output_hashes.json")})
        dest = self.root/"Drive/NORM_Audit"
        self.assertEqual(p.restore_norm_audit(dest, source), dest)
        p.restore_norm_audit(dest, source)
        c.save(dest/"audit_summary.json", {})
        with self.assertRaisesRegex(ValueError, "differs"):
            p.restore_norm_audit(dest, source)

    def test_phase21_missing_audit_has_recovery_instructions(self):
        with self.assertRaisesRegex(ValueError, "restore"):
            p.legacy.inspect_inputs(self.root, self.root/"not_there")

    def test_missing_audit_never_rebuilds_without_explicit_confirmation(self):
        cfg = p.default_config(str(self.root), "recovery_synthetic")
        with patch("audit_crc_val_norm.run_audit") as audit:
            with self.assertRaisesRegex(ValueError, "no automatic rerun"):
                p.recover_norm_audit(cfg)
            audit.assert_not_called()
            new = self.root/"audit_NEW_TIMESTAMP"
            new.mkdir()
            c.save(new/"AUDIT_COMPLETE.json", {"synthetic_marker": True})
            audit.return_value = new
            result = p.recover_norm_audit(cfg, rebuild=True, confirmation="REBUILD MISSING NORM AUDIT")
            self.assertEqual(result, new)
            self.assertEqual(cfg["norm_audit_root"], str(new))
            audit.assert_called_once()


class GroupingTests(Fixture):
    def test_transitive_groups_and_scoped_identifiers(self):
        data = [
            {"source_image_id": "a", "source_dataset": "A", "sha256": "x", "verified_patient_id": "p"},
            {"source_image_id": "b", "source_dataset": "B", "sha256": "x", "verified_patient_id": "q"},
            {"source_image_id": "c", "source_dataset": "B", "sha256": "y", "verified_patient_id": "q"},
            {"source_image_id": "d", "source_dataset": "B", "sha256": "z", "verified_patient_id": "p"}]
        result = grouped_registry(data)
        self.assertEqual(len({r["candidate_grouping_identifier"] for r in result[:3]}), 1)
        self.assertNotEqual(result[0]["candidate_grouping_identifier"], result[3]["candidate_grouping_identifier"])

    def test_split_group_preservation_all_classes_and_no_unverified_random_split(self):
        data = []
        for label in ("Normal", "Grade 1", "Grade 2", "Grade 3"):
            for group in range(12):
                for tile in range(2):
                    data.append({"source_image_id": f"{label}-{group}-{tile}", "source_dataset": "A", "sha256": f"{label}-{group}-{tile}",
                        "eligibility_status": "eligible", "proposed_unified_class_label": label,
                        "verified_patient_id": f"{label}-{group}", "candidate_grouping_identifier": f"{label}-{group}"})
        out = split_groups(data)
        self.assertEqual(out, split_groups(data))
        assignments = defaultdict(set)
        for r in out:
            assignments[r["candidate_grouping_identifier"]].add(r["split"])
        self.assertTrue(all(len(v) == 1 for v in assignments.values()))
        self.assertEqual(len(Counter((r["split"], r["proposed_unified_class_label"]) for r in out)), 12)
        for r in data:
            r["verified_patient_id"] = ""
        with self.assertRaisesRegex(ValueError, "no random"):
            split_groups(data)

    def test_impossible_group_split_blocks(self):
        data = [{"source_image_id": str(i), "source_dataset": "A", "sha256": str(i), "eligibility_status": "eligible",
                 "proposed_unified_class_label": label, "verified_patient_id": "same", "candidate_grouping_identifier": "same"}
                for i, label in enumerate(("Normal", "Grade 1", "Grade 2", "Grade 3"))]
        with self.assertRaisesRegex(ValueError, "Insufficient groups"):
            split_groups(data)

    def test_probe_blocks_unverified_and_reports_verified_holdouts(self):
        blocked, _ = source_probe([{"group_evidence": "precautionary_only"}], ["x"])
        self.assertEqual(blocked["status"], "blocked")
        data = [{"source_image_id": str(i), "source_dataset": "A" if i < 12 else "B",
                 "candidate_grouping_identifier": str(i//2), "group_evidence": "verified_patient",
                 "x": (0 if i < 12 else 10)+i*.001} for i in range(24)]
        result, preds = source_probe(data, ["x"], repeats=12)
        self.assertEqual(result["balanced_accuracy"], 1.)
        self.assertEqual(result["confusion_matrix"][0][1], 0)
        self.assertTrue(preds)


def research_fixture(root):
    cfg = p.default_config(str(root), "synthetic_run")
    cfg.update(dataset_root=str(root/"Dataset"), norm_root=str(root/"NORM"), patch_root=str(root/"P17"),
               norm_audit_root=str(root/"NORM_Audit"), output_root=str(root/"new_results"),
               expected_sources={"train": 3, "validation": 3, "test": 3}, expected_locals={"train": 12, "validation": 12, "test": 12},
               screen_methods=["none", "reinhard", "macenko"], screen_per_class_magnification=1,
               preview_external_count=2, loader_samples_per_split=1, augmentation_ops=["identity", "r90"])
    reg, bags, index = [], defaultdict(list), {}
    for n, split in enumerate(("train", "validation", "test")):
        for label in range(3):
            rel = f"G{label}/4x/{split}.png"
            path = c.safe(cfg["dataset_root"], rel)
            path.parent.mkdir(parents=True, exist_ok=True)
            rgb = stained(n*3+label)
            rgb.save(path)
            record = {"relative_path": rel, "source_image_id": f"s-{n}-{label}", "source_dataset": "CRC-HGD-v1",
                "class_label": f"Grade {label+1}", "grade_label": f"Grade {label+1}", "class_folder": f"G{label}",
                "class_id": str(label), "split": split, "sha256": c.sha(path), "width": str(rgb.width), "height": str(rgb.height),
                "size_bytes": str(path.stat().st_size), "original_path": str(path), "magnification": "4x",
                "physical_mpp": "unknown", "physical_scale_verified": False, "phase21_status": "eligible_fixed_split_grade"}
            reg.append(record)
            for y in p.legacy.starts(rgb.height):
                for x in p.legacy.starts(rgb.width):
                    box = [x, y, min(x+224, rgb.width), min(y+224, rgb.height)]
                    identity = c.digest([record["source_image_id"], box])
                    rp = f"patches/{split}/{identity}.png"
                    dest = c.safe(cfg["patch_root"], rp)
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    tile = rgb.crop(box)
                    tile.save(dest)
                    row = {**record, "patch_id": identity, "patch_relative_path": rp, "patch_file_sha256": c.sha(dest),
                        "patch_rgb_sha256": hashlib.sha256(tile.tobytes()).hexdigest(), "padding_ltrb": "[0, 0, 0, 0]",
                        "edge_anchored_x": str(x != 0), "edge_anchored_y": str(y != 0),
                        "overlap_previous_x_pixels": "0", "overlap_previous_y_pixels": "0",
                        **dict(zip(("x0", "y0", "x1", "y1"), map(str, box)))}
                    bags[rel].append(row)
                    index[rp] = c.sha(dest)
    c.save(Path(cfg["patch_root"])/"output_hashes.json", index)
    for i in range(4):
        ext = i >= 2
        rel = f"N{i}.png"
        dest = c.safe(cfg["norm_root"] if ext else cfg["dataset_root"], rel)
        dest.parent.mkdir(exist_ok=True, parents=True)
        rgb = stained(40+i, (224, 224) if ext else (240, 230))
        rgb.save(dest)
        reg.append({"relative_path": rel, "source_image_id": "n"+str(i), "source_dataset": "CRC-VAL-HE-7K" if ext else "CRC-HGD-v1",
            "class_label": "Normal", "class_folder": "NORM" if ext else "Normal_Colon", "split": "", "sha256": c.sha(dest),
            "width": str(rgb.width), "height": str(rgb.height), "original_path": str(dest),
            "record_role": "conditional_external_candidate_registry_only" if ext else "Normal_provenance_review_only",
            "phase21_status": "blocked", "magnification": "unknown", "physical_mpp": "unknown"})
    folder = Path(cfg["norm_audit_root"])
    folder.mkdir()
    for name in ("exact_within", "near_within", "related_within", "exact_cross", "near_cross", "related_cross"):
        c.table(folder/(name+".csv"), [], ["left_key", "right_key"])
    return cfg, reg, bags


class PipelineTests(Fixture):
    def test_explicitly_approved_phase28_creates_separate_grouped_manifest(self):
        cfg = p.default_config(str(self.root), "approved_synthetic_split")
        root = p.run_root(cfg)
        (root/"phase26").mkdir()
        c.save(root/"phase26/diagnostic.json", {"synthetic_only": True})
        c.seal(root/"phase26")
        (root/"phase27").mkdir()
        candidates = []
        for label in ("Normal", "Grade 1", "Grade 2", "Grade 3"):
            for n in range(12):
                sid = f"{label}-{n}"
                candidates.append({"source_image_id": sid, "source_dataset": "synthetic", "sha256": c.digest(sid),
                    "proposed_unified_class_label": label, "eligibility_status": "eligible", "verified_patient_id": sid,
                    "candidate_grouping_identifier": sid, "group_evidence": "verified_patient", "width": 224, "height": 224,
                    "original_file_path": "synthetic_placeholder_never_opened_by_split_stage"})
        c.table(root/"phase27/candidate_four_class_registry.csv", candidates)
        c.table(root/"phase27/experimental_design_decisions.csv", [{"design": "four_class_patch", "decision": "CONDITIONAL GO", "source_independent_generalization_supported": False}])
        c.seal(root/"phase27")
        (root/"phase22").mkdir()
        for name in ("global_view_manifest.csv", "local_view_manifest.csv"):
            c.table(root/"phase22"/name, [])
        c.approve(root, 2, "Synthetic tester", {"experimental_design": "four_class_patch", "create_four_class_split": True,
                  "label_review": "approved", "acknowledged_limitations": "synthetic test only"}, "I APPROVE GATE 2")
        with patch.object(p, "inputs", return_value=([], {}, specs(), {})), patch.object(p, "_gate1", return_value={"normalization_method": "none"}):
            output = p.phase28(cfg)
        split = c.rows(output/"four_class_split_manifest.csv")
        self.assertEqual(len(split), 48)
        self.assertEqual(len(Counter((r["split"], r["four_class_id"]) for r in split)), 12)
        self.assertEqual(len(c.rows(output/"four_class_virtual_patch_manifest.csv")), 48)
        self.assertFalse(list(output.rglob("*.png")))

    def test_all_independent_phases_real_synthetic_files_and_gates(self):
        cfg, reg, bags = research_fixture(self.root)
        before = {r["original_path"]: c.sha(r["original_path"]) for r in reg}
        def fake_inputs(config, need_norm=False):
            return copy.deepcopy(reg if need_norm else [r for r in reg if r.get("split")]), bags, specs(), {}
        with patch.object(p, "inputs", side_effect=fake_inputs):
            for name in ("22", "23", "24_screen", "25"):
                result = p.run_phase(name, cfg)
                self.assertTrue((result/"COMPLETE.json").exists(), name)
            root = p.run_root(cfg)
            for name in ("24_apply", "26", "27", "29", "30", "31"):
                with self.assertRaisesRegex(ValueError, "Gate 1"):
                    p.run_phase(name, cfg)
            decision = {"normalization_method": "none", "global_geometry": "full_field_square_pad_no_crop",
                "model_input_geometry": "precomputed_224_no_second_crop", "rationale": "Synthetic fixtures only",
                "morphology_review": "approved"}
            c.approve(root, 1, "Synthetic tester", decision, "I APPROVE GATE 1")
            for name in ("24_apply", "26", "27"):
                p.run_phase(name, cfg)
            with self.assertRaisesRegex(ValueError, "Gate 2"):
                p.phase28(cfg)
            with self.assertRaisesRegex(ValueError, "NO-GO"):
                c.approve(root, 2, "Tester", {"experimental_design": "four_class_patch", "create_four_class_split": True}, "I APPROVE GATE 2")
            c.approve(root, 2, "Synthetic tester", {"primary_track": "three_grade_global_local", "create_four_class_split": False}, "I APPROVE GATE 2")
            with self.assertRaisesRegex(ValueError, "does not authorize"):
                p.phase28(cfg)
            for name in ("29", "30", "31"):
                p.run_phase(name, cfg)
            readiness = c.rows(root/"phase31/track_readiness.csv")
            self.assertEqual(readiness[0]["readiness"], "READY_PENDING_GATE3")
            self.assertTrue(all(r["readiness"] == "BLOCKED" for r in readiness[1:]))
            c.approve(root, 3, "Synthetic tester", {"tracks": ["three_grade_global_local"]}, "I APPROVE GATE 3")
            self.assertEqual(c.guard(root, 3)["tracks"], ["three_grade_global_local"])
            # Completed phase is reused, not rewritten or duplicated.
            prior_sha = c.sha(root/"phase22/COMPLETE.json")
            p.phase22(cfg)
            self.assertEqual(c.sha(root/"phase22/COMPLETE.json"), prior_sha)
        self.assertTrue(all(c.sha(path) == h for path, h in before.items()))

    def test_virtual_patch_dataset_holds_out_identity_and_label_mapping(self):
        path = self.root/"source.png"
        stained(22).save(path)
        row = {"original_file_path": str(path), "sha256": c.sha(path), "source_image_id": "id", "split": "test",
               "four_class_id": "3", "virtual_patch_id": "v", "x0": 0, "y0": 0, "x1": 224, "y1": 224}
        dataset = PatchDataset([row], specs()["virchow2"], augmentation=["r90"], binary=True)
        self.assertEqual(dataset[0]["augmentation_op"], "identity")
        self.assertEqual(dataset[0]["class_id"], 0)
        self.assertEqual(dataset[0]["image"].shape, (3, 224, 224))


if __name__ == "__main__":
    unittest.main()
