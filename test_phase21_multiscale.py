"""Synthetic-only Phase 21 tests: field retention, pairing, leakage and stops."""
import copy
import io
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase21_multiscale as p
import phase17_patches as old


def save_fixture(path, size, color):
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.new("RGB", size, color)
    # Distinct native corners make source/coordinate mistakes observable.
    image.putpixel((0, 0), (210, 0, 0))
    image.putpixel((size[0]-1, size[1]-1), (0, 0, 220))
    image.save(path)
    return image


def fixture(root):
    dataset, pg = root/"Dataset", root/"Phase17"
    fixed, patches, original_pixels = [], [], {}
    for index, (split, size) in enumerate(zip(("train", "validation", "test"), ((800, 800), (1280, 960), (224, 224)))):
        relative = f"Grade{index+1}/4x/source.png"
        path = dataset/relative
        rgb = save_fixture(path, size, (30+index*40, 90, 160))
        original_pixels[relative] = rgb.tobytes()
        row = {"relative_path": relative, "class_folder": f"Grade{index+1}", "grade_label": f"Grade {index+1}",
               "class_id": str(index), "magnification": "4x", "split": split, "sha256": p.sha_file(path),
               "width": str(size[0]), "height": str(size[1]), "size_bytes": str(path.stat().st_size),
               "mtime_ns": str(path.stat().st_mtime_ns), "mode": "RGB", "leakage_group_id": f"g{index}"}
        fixed.append(row)
        for patch_index, box in enumerate(old.boxes(*size)):
            identity = old.patch_id(row, box)
            relative_patch = f"patches/{split}/{identity}.png"
            dest = pg/relative_patch
            dest.parent.mkdir(parents=True, exist_ok=True)
            image = old.make_patch(rgb, box)
            image.save(dest)
            xs, ys = p.starts(size[0]), p.starts(size[1])
            ix, iy = xs.index(box[0]), ys.index(box[1])
            patches.append({**row, "patch_id": identity, "patch_index": str(patch_index),
                "patch_relative_path": relative_patch, "x0": str(box[0]), "y0": str(box[1]),
                "x1": str(box[2]), "y1": str(box[3]), "patch_file_sha256": p.sha_file(dest),
                "patch_rgb_sha256": p.sha_bytes(image.tobytes()),
                "padding_ltrb": json.dumps([0, 0, 224-(box[2]-box[0]), 224-(box[3]-box[1])]),
                "edge_anchored_x": str(box[0] % 224 != 0), "edge_anchored_y": str(box[1] % 224 != 0),
                "overlap_previous_x_pixels": str(max(0, xs[ix-1]+224-box[0]) if ix else 0),
                "overlap_previous_y_pixels": str(max(0, ys[iy-1]+224-box[1]) if iy else 0)})
    normal_path = dataset/"Normal_Colon/4x/01_Normal_4x_1.png"
    save_fixture(normal_path, (800, 800), (140, 110, 90))
    excluded = [{"relative_path": "Normal_Colon/4x/01_Normal_4x_1.png", "class_folder": "Normal_Colon",
                 "sha256": p.sha_file(normal_path), "width": "800", "height": "800", "magnification": "4x"}]
    reference = [dict(excluded[0])]
    external = [{"relative_path": f"NORM-{i:04d}.tif", "sha256": p.sha_bytes(str(i).encode()),
                 "width": "224", "height": "224", "class_folder": "NORM",
                 "automated_disposition": "technical_candidate_pending_histological_review" if i < 740 else "hold_or_candidate_exclusion",
                 "quality_flags": "" if i < 740 else "low_sharpness_proxy_review"}
                for i in range(741)]
    registry = p.record_registry(fixed, excluded, external, reference)
    specs = {slug: {"resolved_config": {"input_size": [3, 224, 224], "interpolation": "bicubic", "crop_pct": 1.0},
                    "preprocessing_spec_sha256": "f"*64} for slug in p.MODELS}
    audit = root/"NORM_audit"
    audit.mkdir()
    Image.new("RGB", (224, 224), "white").save(audit/"visual_quality_review.png")
    paths = {"dataset": dataset, "patches": pg, "norm_audit": audit}
    return fixed, patches, registry, specs, paths, original_pixels


class GeometryAndPolicyTests(unittest.TestCase):
    def test_global_retains_full_nonsquare_field_without_stretch(self):
        rgb = Image.new("RGB", (1280, 960), (10, 120, 30))
        image, geometry = p.full_field_global(rgb, 224, "bicubic")
        self.assertEqual(image.size, (224, 224))
        self.assertEqual(json.loads(geometry["source_extent_xyxy_native"]), [0, 0, 1280, 960])
        self.assertEqual(json.loads(geometry["padding_ltrb_native"]), [0, 160, 0, 160])
        self.assertEqual(image.getpixel((100, 0)), (255, 255, 255))
        self.assertEqual(image.getpixel((100, 100)), (10, 120, 30))
        self.assertEqual(geometry["resize_scale"], 224/1280)
        self.assertFalse(geometry["cropping_applied"])

    def test_small_source_is_padded_not_enlarged(self):
        rgb = Image.new("RGB", (100, 80), (20, 40, 60))
        result, geometry = p.full_field_global(rgb, 224, "bicubic")
        self.assertEqual(geometry["resize_scale"], 1.0)
        self.assertEqual(result.crop((62, 72, 162, 152)).tobytes(), rgb.tobytes())
        self.assertFalse(geometry["artificial_enlargement"])

    def test_rgb_policy_rejects_transparency_and_does_not_transpose(self):
        buffer = io.BytesIO()
        Image.new("RGBA", (10, 20), (10, 20, 30, 80)).save(buffer, format="PNG")
        with self.assertRaisesRegex(ValueError, "Unapproved color"):
            p.rgb_decode(buffer.getvalue())
        buffer = io.BytesIO()
        Image.new("L", (10, 20), 77).save(buffer, format="PNG")
        image, metadata = p.rgb_decode(buffer.getvalue())
        self.assertEqual(image.getpixel((0, 0)), (77, 77, 77))
        self.assertEqual(image.size, (10, 20))
        self.assertFalse(metadata["exif_transpose_applied"])

    def test_source_namespaces_and_real_execution_guard(self):
        self.assertNotEqual(p.source_id("A", "a.png", "x"), p.source_id("B", "a.png", "x"))
        with self.assertRaises((RuntimeError, ValueError)):
            p.colab_only(Path.cwd())
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaises(ValueError):
                p.child(temp, "../source.png")


class ViewIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.fixed, self.patches, self.registry, self.specs, self.paths, self.original_pixels = fixture(self.root)
        self.patch_sources = patch.object(p, "EXPECTED_SOURCES", {"train": 1, "validation": 1, "test": 1})
        self.patch_locals = patch.object(p, "EXPECTED_LOCALS", {"train": 16, "validation": 30, "test": 1})
        self.patch_sources.start()
        self.patch_locals.start()
        self.by_source = p.validate_patch_alignment(self.fixed, self.patches, old.POLICY)
        self.hashes = {r["patch_relative_path"]: r["patch_file_sha256"] for r in self.patches}

    def tearDown(self):
        self.patch_sources.stop()
        self.patch_locals.stop()
        self.tmp.cleanup()

    def test_all_local_windows_reused_with_source_and_split_alignment(self):
        run = self.root/"new_run"
        run.mkdir()
        snapshots = {path: p.sha_file(path) for path in self.paths["patches"].rglob("*.png")}
        gs, ls, pairs, qc, errors, _ = p.generate_assigned_views(
            run, self.paths, self.specs, self.registry, self.by_source, self.hashes)
        self.assertFalse(errors)
        self.assertEqual((len(gs), len(ls), len(pairs)), (3, 47, 47))
        p.verify_pairs(self.registry, gs, ls, pairs)
        wrong_pair = copy.deepcopy(pairs)
        wrong_pair[0]["source_image_id"] = gs[1]["source_image_id"]
        with self.assertRaisesRegex(ValueError, "Pair crosses"):
            p.verify_pairs(self.registry, gs, ls, wrong_pair)
        self.assertEqual(len(list(run.rglob("*.png"))), 3)  # No regenerated local copies.
        self.assertTrue(all(r["native_pixels_exact"] for r in ls))
        self.assertTrue(all(not r["true_optical_resolution_gain"] for r in ls))
        self.assertEqual(len([r for r in self.registry if r["split"] == ""]), 742)
        for path, expected in snapshots.items():
            self.assertEqual(p.sha_file(path), expected)

    def test_tampered_split_or_duplicate_windows_are_rejected(self):
        changed = copy.deepcopy(self.patches)
        changed[0]["split"] = "test"
        with self.assertRaises(ValueError):
            p.validate_patch_alignment(self.fixed, changed, old.POLICY)
        duplicated = self.patches+[self.patches[0]]
        with self.assertRaises(ValueError):
            p.validate_patch_alignment(self.fixed, duplicated, old.POLICY)

    def test_local_pixels_cannot_come_from_another_original(self):
        record = self.patches[0]
        path = self.paths["patches"]/record["patch_relative_path"]
        wrong = Image.new("RGB", (800, 800), "red")
        with self.assertRaisesRegex(ValueError, "Native local pixels"):
            p.verify_local_bytes(path.read_bytes(), record, wrong)

    def test_unassigned_normal_is_never_silently_allocated(self):
        normal = [r for r in self.registry if r["class_label"] == "Normal"]
        self.assertEqual(len(normal), 742)
        self.assertTrue(all(r["split"] == "" for r in normal))
        self.assertEqual(sum(r["phase21_status"] == "retained_existing_quality_review_hold" for r in normal), 1)
        self.assertTrue(all(r["phase21_status"] != "eligible_fixed_split_grade" for r in normal))

    def test_end_to_end_reports_block_completion_and_never_load_encoders(self):
        context = (self.paths, {}, self.specs, self.registry, self.by_source, self.hashes)
        with patch.object(p, "colab_only"), patch.object(p, "inspect_inputs", return_value=context):
            run = p.run_phase21(self.root, self.paths["norm_audit"])
        status = p.read_json(run/"execution_status.json")
        self.assertEqual(status["global_views_generated"], 3)
        self.assertEqual(status["local_views_verified_reused"], 47)
        self.assertEqual(status["error_count"], 0)
        self.assertFalse(status["models_loaded"])
        self.assertFalse(status["features_extracted"])
        self.assertFalse((run/"COMPLETE.json").exists())
        self.assertFalse(status["four_class_dataset_validated"])
        self.assertTrue((run/"multiscale_visual_review/external_Normal_prior_audit_only.png").is_file())
        for name, digest in p.read_json(run/"output_hashes.json").items():
            self.assertEqual(p.sha_file(run/name), digest)

    def test_unapproved_stain_normalization_stops_before_writing(self):
        with patch.object(p, "colab_only"):
            with self.assertRaisesRegex(ValueError, "Stain normalization is not approved"):
                p.run_phase21(self.root, self.paths["norm_audit"], apply_stain_normalization=True)
        self.assertFalse((self.root/"Results").exists())

    def make_saved_context(self):
        results = self.root/"Results"
        split = results/"Dataset_Splits/run_4c32abb959757b67"
        prep = results/"Preprocessing/v1.1_20261223T155112310981Z"
        review = results/"Patch_Policy_Review/review_v1.0_20261223T175037484602Z"
        pg = results/"Patch_Generation/patches_v1.0_20261223T185220741645Z"
        for directory in (split, prep, review):
            directory.mkdir(parents=True)
        shutil.copytree(self.paths["patches"], pg)
        p.write_csv(split/"split_manifest.csv", self.fixed)
        for part in p.EXPECTED_SOURCES:
            p.write_csv(split/f"{part}_manifest.csv", [r for r in self.fixed if r["split"] == part])
        normal = next(r for r in self.registry if r["source_dataset"] == "CRC-HGD-v1" and r["class_label"] == "Normal")
        excluded = [{k: normal[k] for k in ("relative_path", "class_folder", "sha256", "width", "height", "magnification")}]
        p.write_csv(split/"excluded_images.csv", excluded)
        p.write_json(split/"split_config.json", {"seed": 2026})
        p.write_json(split/"COMPLETE.json", {"files_sha256": {f.name: p.sha_file(f) for f in split.iterdir()}})
        specs = copy.deepcopy(self.specs)
        for slug in p.MODELS:
            official = prep/f"{slug}_official_config.json"
            p.write_json(official, {"synthetic_fixture_only": True, "pretrained_cfg": specs[slug]["resolved_config"]})
            specs[slug].pop("preprocessing_spec_sha256")
            specs[slug].update(repo_id=p.MODELS[slug], revision="a"*40,
                               official_config_sha256=p.sha_file(official), canvas_pad_rgb=[255, 255, 255])
            specs[slug]["preprocessing_spec_sha256"] = p.sha_bytes(json.dumps(specs[slug], sort_keys=True).encode())
        pp_config = {"dataset_path": str(self.paths["dataset"]), "versions": {"Pillow": p.PIL.__version__},
                     "primary_class_definitions": {r["class_folder"]: {"grade_label": r["grade_label"],
                       "saved_class_id": r["class_id"]} for r in self.fixed}}
        p.write_json(prep/"preprocessing_config.json", pp_config)
        p.write_json(prep/"model_specs.json", specs)
        p.write_json(prep/"COMPLETE.json", {"files_sha256": {f.name: p.sha_file(f) for f in prep.iterdir()}})
        p.write_json(review/"integrity_report.json", {"computational_review_complete": True,
            "input_fingerprints_sha256": {str(d/"COMPLETE.json"): p.sha_file(d/"COMPLETE.json") for d in (split, prep)}})
        p.write_json(review/"output_hashes.json", {"integrity_report.json": p.sha_file(review/"integrity_report.json")})
        p.write_csv(pg/"patch_manifest.csv", self.patches)
        for slug in p.MODELS:
            folder = pg/"models"/slug
            folder.mkdir(parents=True)
            shutil.copyfile(pg/"patch_manifest.csv", folder/"patch_manifest.csv")
        p.write_json(pg/"qc_report.json", {"status": "complete"})
        p.write_json(pg/"approved_policy.json", {"approved_policy": old.POLICY})
        pg_hashes = {f.relative_to(pg).as_posix(): p.sha_file(f) for f in pg.rglob("*") if f.is_file()}
        p.write_json(pg/"output_hashes.json", pg_hashes)
        p.write_json(pg/"COMPLETE.json", {"phase": 17, "status": "complete",
                                          "output_hashes_sha256": p.sha_file(pg/"output_hashes.json")})
        audit = self.paths["norm_audit"]
        external = [r for r in self.registry if r["source_dataset"] == "CRC-VAL-HE-7K"]
        p.write_csv(audit/"norm_inventory.csv", external)
        p.write_csv(audit/"crc_hgd_reference_inventory.csv", excluded)
        p.write_csv(audit/"exclusions_and_review_holds.csv", [], ["relative_path", "reason"])
        p.write_json(audit/"audit_summary.json", {"audit_status": "complete"})
        p.write_json(audit/"visual_assessment.json", {"synthetic_fixture_only": True})
        p.write_json(audit/"output_hashes.json", {f.name: p.sha_file(f) for f in audit.iterdir()})
        p.write_json(audit/"AUDIT_COMPLETE.json", {"output_hashes_sha256": p.sha_file(audit/"output_hashes.json")})
        return prep

    def test_pinned_saved_context_loads_without_weights_or_newest_discovery(self):
        self.make_saved_context()
        paths, fingerprints, specs, registry, bags, hashes = p.inspect_inputs(self.root, self.paths["norm_audit"])
        self.assertEqual(paths["dataset"], self.paths["dataset"])
        self.assertEqual(len(bags), 3)
        self.assertEqual(len(registry), 745)
        self.assertTrue(fingerprints)
        self.assertEqual(specs["uni2_h"]["repo_id"], "MahmoodLab/UNI2-h")
        self.assertEqual(hashes[self.patches[0]["patch_relative_path"]], self.patches[0]["patch_file_sha256"])

    def test_changed_saved_model_config_blocks_before_generation(self):
        prep = self.make_saved_context()
        with (prep/"uni2_h_official_config.json").open("a", encoding="utf-8") as stream:
            stream.write(" ")
        with self.assertRaisesRegex(ValueError, "Prior artifact changed"):
            p.inspect_inputs(self.root, self.paths["norm_audit"])
        self.assertFalse((self.root/"Results/Phase21_Preprocessing_Multiscale").exists())


if __name__ == "__main__":
    unittest.main()
