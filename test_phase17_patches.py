"""Synthetic tests: geometry, pixel integrity, provenance and fail-closed completion."""
import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import phase17_patches as p
from PIL import Image


class GeometryTests(unittest.TestCase):
    def test_edge_anchoring_and_full_coverage(self):
        for length, expected in [(1, [0]), (223, [0]), (224, [0]), (225, [0, 1]),
                                 (448, [0, 224]), (449, [0, 224, 225]),
                                 (800, [0, 224, 448, 576])]:
            self.assertEqual(p.starts(length), expected)
            work, repeated = p.axis_qc(length, [(x, min(x+224, length)) for x in expected])
            self.assertEqual(repeated, work - length)
        self.assertEqual(len(p.boxes(800, 800)), 16)
        self.assertEqual(p.boxes(100, 225), [(0, 0, 100, 224), (0, 1, 100, 225)])
        with self.assertRaises(ValueError):
            p.axis_qc(800, [(0, 224), (448, 672), (576, 800)])

    def test_padding_and_pixel_order(self):
        image = Image.frombytes("RGB", (117, 93), bytes(range(256)) * 127 + bytes(range(131)))
        result = p.make_patch(image, (0, 0, 117, 93))
        self.assertEqual(result.crop((0, 0, 117, 93)).tobytes(), image.tobytes())
        self.assertEqual(result.getpixel((117, 0)), (255, 255, 255))
        self.assertEqual(result.getpixel((0, 93)), (255, 255, 255))
        self.assertEqual(result.getpixel((223, 223)), (255, 255, 255))

    def test_supported_color_conversions_and_alpha_rejection(self):
        import io
        for mode in ("RGB", "L", "RGBA", "P"):
            image = Image.new(mode, (12, 17), (10, 20, 30, 255) if mode == "RGBA"
                              else (10, 20, 30) if mode == "RGB" else 10)
            buf = io.BytesIO()
            image.save(buf, format="PNG")
            rgb, info = p.rgb_from_bytes(buf.getvalue())
            self.assertEqual(rgb.tobytes(), image.convert("RGB").tobytes())
            self.assertEqual(info["source_mode_actual"], mode)
        buf = io.BytesIO()
        Image.new("RGBA", (12, 17), (10, 20, 30, 100)).save(buf, format="PNG")
        with self.assertRaisesRegex(ValueError, "Unsupported color"):
            p.rgb_from_bytes(buf.getvalue())

    def test_safe_paths_and_model_independent_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            for relative in ("../x", "/x", "x/../y", "x\\y", "C:/x", "x//y"):
                with self.assertRaises(ValueError):
                    p.safe_child(directory, relative)
        row = {"relative_path": "grade/4x/a.png", "sha256": "a" * 64}
        self.assertEqual(p.patch_id(row, (0, 0, 224, 224)),
                         p.patch_id(dict(row, split="test"), (0, 0, 224, 224)))
        self.assertNotEqual(p.patch_id(row, (0, 0, 224, 224)),
                            p.patch_id(row, (1, 0, 225, 224)))


def fixture(root):
    dataset = root / "dataset"
    split = root / "Dataset_Splits" / "run_4c32abb959757b67"
    review = root / "review"
    split.mkdir(parents=True)
    review.mkdir()
    rows = []
    for part in ("train", "validation", "test"):
        for grade, shape in enumerate(((800, 800), (225, 100), (224, 224)), 1):
            relative = f"Grade_{grade}/4x/{part}.png"
            path = dataset / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            # Color varies over both axes; wrong crop offsets cannot pass silently.
            image = Image.new("RGB", shape)
            image.putdata([((x+grade) % 256, (y+grade) % 256, (x+y) % 256)
                           for y in range(shape[1]) for x in range(shape[0])])
            image.save(path)
            rows.append({"relative_path": relative, "sha256": p.digest_file(path),
                         "split": part, "class_folder": f"Grade_{grade}", "grade_label": f"Grade {grade}",
                         "class_id": str(grade-1), "magnification": "4x", "width": str(shape[0]),
                         "height": str(shape[1]), "mode": "RGB", "size_bytes": str(path.stat().st_size),
                         "mtime_ns": str(path.stat().st_mtime_ns),
                         "leakage_group_id": f"{grade}_{part}", "verified_patient_id": ""})
    # Source bytes must be distinct across fixed splits, even in synthetic tests.
    for row in rows:
        if row["split"] != "train":
            path = dataset / row["relative_path"]
            with Image.open(path) as image:
                image.load()
                image.putpixel((0, 0), (80 if row["split"] == "test" else 70, 1, 2))
                image.save(path)
            row.update(sha256=p.digest_file(path), size_bytes=str(path.stat().st_size),
                       mtime_ns=str(path.stat().st_mtime_ns))
    fields = list(rows[0])
    p.write_csv(split / "split_manifest.csv", rows, fields)
    for part in ("train", "validation", "test"):
        p.write_csv(split / f"{part}_manifest.csv", [r for r in rows if r["split"] == part], fields)
    p.write_csv(split / "excluded_images.csv", [], fields)
    p.write_json(split / "split_config.json", {"fixed": True})
    p.write_json(split / "COMPLETE.json", {"run_fingerprint": "4c32abb959757b67",
                 "files_sha256": {f.name: p.digest_file(f) for f in split.iterdir() if f.is_file()}})
    cost = [{**r, "native_patch_size": "224", "native_stride": "224", "policy": "keep_all",
             "selected_windows": len(p.boxes(int(r["width"]), int(r["height"])))}
            for r in rows if r["split"] == "train"]
    p.write_csv(review / "computational_cost_per_image.csv", cost, list(cost[0]))
    p.write_json(review / "integrity_report.json", {"computational_review_complete": True,
                 "input_fingerprints_sha256": {f.as_posix(): p.digest_file(f)
                    for f in (split / "COMPLETE.json", split / "train_manifest.csv")}})
    p.write_json(review / "output_hashes.json", {f.name: p.digest_file(f) for f in review.iterdir()})
    return dataset, split, review, root / "output"


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.args = fixture(self.root)
        self.count_patch = patch.object(p, "EXPECTED_COUNTS", {"train": 3, "validation": 3, "test": 3})
        self.train_patch = patch.object(p, "EXPECTED_TRAIN_PATCHES", 19)
        self.count_patch.start()
        self.train_patch.start()

    def tearDown(self):
        self.count_patch.stop()
        self.train_patch.stop()
        self.temp.cleanup()

    def test_end_to_end_generation_and_all_png_readback(self):
        run = p.run_phase17(*self.args)
        report = p.read_json(run / "qc_report.json")
        self.assertEqual(report["total_patches"], 57)
        self.assertEqual(report["patches_reopened_for_pixel_qc"], 57)
        self.assertEqual(report["padded_patches"], 6)
        self.assertTrue((run / "COMPLETE.json").is_file())
        self.assertTrue(report["shared_model_manifests_byte_identical"])
        self.assertFalse(report["feature_extraction"])
        self.assertFalse(report["encoder_weights_loaded"])
        for name, expected in p.read_json(run / "output_hashes.json").items():
            self.assertEqual(p.digest_file(run / name), expected)
        # Stored PNG mutation must be detected by exhaustive pixel/file QC.
        rows, _ = p.read_csv(run / "patch_manifest.csv")
        source_rows, _ = p.read_csv(self.args[1] / "split_manifest.csv")
        record = next(r for r in source_rows if r["relative_path"] == rows[0]["relative_path"])
        _, rgb, _, _ = p.verify_source(record, self.args[0])
        selected = [r for r in rows if r["relative_path"] == record["relative_path"]]
        path = run / selected[0]["patch_relative_path"]
        with Image.open(path) as image:
            image.load()
            image.putpixel((0, 0), (255, 0, 0))
            image.save(path)
        with self.assertRaisesRegex(ValueError, "hash differs"):
            p.qc_source(record, rgb, selected, run)

    def test_qc_failure_never_writes_completion(self):
        with patch.object(p, "qc_source", side_effect=ValueError("injected pixel failure")):
            with self.assertRaisesRegex(RuntimeError, "no COMPLETE"):
                p.run_phase17(*self.args)
        run = next(self.args[3].iterdir())
        self.assertFalse((run / "COMPLETE.json").exists())
        self.assertEqual(p.read_json(run / "qc_report.json")["status"], "failed")

    def test_saved_manifest_tampering_blocks_before_output(self):
        with (self.args[1] / "test_manifest.csv").open("a") as stream:
            stream.write("bad row\n")
        with self.assertRaisesRegex(ValueError, "changed saved artifact"):
            p.run_phase17(*self.args)
        self.assertFalse(self.args[3].exists())

    def test_output_inside_class_tree_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "image class tree"):
            p.preflight(*self.args[:3], self.args[0] / "Grade_1" / "output")


if __name__ == "__main__":
    unittest.main()
