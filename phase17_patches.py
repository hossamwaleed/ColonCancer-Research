"""Approved Phase 17: lossless native patches and exhaustive QC; CPU/Pillow only.

Run standalone with --dataset, --split, --review, --output-root, or execute the
embedded copy in notebook section 17. No encoder or learning packages are used.
"""
import argparse
import csv
import hashlib
import io
import json
import platform
import shutil
import time
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import PIL
from PIL import Image, ImageFile

ImageFile.LOAD_TRUNCATED_IMAGES = False
VERSION = "1.0"
EXPECTED_COUNTS = {"train": 1329, "validation": 285, "test": 285}
EXPECTED_TRAIN_PATCHES = 21278
POLICY = {
    "native_patch_size": [224, 224], "stride": [224, 224],
    "window_selection": "keep_all", "edge_handling": "anchor_last_full_window",
    "padding_rgb": [255, 255, 255], "padding_placement": "right_and_bottom_only",
    "padding_condition": "source_dimension_smaller_than_224_only",
    "coordinates": "original_decoded_pixel_frame; xyxy; exclusive_right_bottom",
    "shared_encoders": ["uni2_h", "virchow2"], "output_format": "lossless_RGB_PNG",
    "resize": False, "augmentation": False, "exif_transpose": False,
    "stain_normalization": False, "foreground_filtering": False,
}
APPROVAL = {
    "approved_by": "user", "approval_recorded_date": "2026-12-23",
    "approved_policy": POLICY,
    "instruction": "Proceed with Phase 17: actual patch generation and quality control only. "
                   "Preserve all original images, fixed split assignments, class labels, "
                   "and source provenance. Do not extract features, load encoder weights, "
                   "train classifiers, or start subsequent phases.",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest_file(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    # Exclusive creation: an existing artifact is never overwritten.
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = list(reader.fieldnames or [])
        return list(reader), fields


def write_csv(path, rows, fields):
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def safe_child(root, relative):
    require(bool(relative) and "\\" not in relative and ":" not in relative,
            f"Unsafe relative path: {relative!r}")
    posix = PurePosixPath(relative)
    require(not posix.is_absolute() and all(p not in {"", ".", ".."}
            for p in relative.split("/")), f"Unsafe relative path: {relative!r}")
    path = Path(root).joinpath(*posix.parts).resolve()
    require(Path(root).resolve() in path.parents, f"Path escapes root: {relative}")
    return path


def starts(length):
    require(length > 0, "Nonpositive source dimension")
    if length <= 224:
        return [0]
    values = list(range(0, length - 224 + 1, 224))
    if values[-1] != length - 224:
        values.append(length - 224)
    return values


def boxes(width, height):
    return [(x, y, min(x + 224, width), min(y + 224, height))
            for y in starts(height) for x in starts(width)]


def axis_qc(length, intervals):
    """Independent interval-union check; edge overlap is measured, not assumed."""
    intervals = sorted(set(intervals))
    cursor = 0
    work = 0
    for left, right in intervals:
        require(0 <= left < right <= length and left <= cursor,
                "Out-of-bounds window or gap in source coverage")
        require(right - left == min(224, length), "Unexpected valid window extent")
        cursor = max(cursor, right)
        work += right - left
    require(cursor == length, "Source border not covered")
    return work, work - length


def rgb_from_bytes(data):
    with Image.open(io.BytesIO(data)) as image:
        require(getattr(image, "n_frames", 1) == 1, "Multi-frame source unsupported")
        image.load()
        info = {"source_mode_actual": image.mode,
                "source_exif_orientation": str(image.getexif().get(274, "")),
                "source_icc_sha256": digest_bytes(image.info["icc_profile"])
                if image.info.get("icc_profile") else ""}
        if image.mode == "RGB":
            rgb, action = image.copy(), "RGB_unchanged"
        elif image.mode == "L":
            rgb, action = image.convert("RGB"), "grayscale_channel_replication"
        elif image.mode == "RGBA" and image.getchannel("A").getextrema() == (255, 255):
            rgb, action = image.convert("RGB"), "drop_fully_opaque_alpha_RGB_preserved"
        elif image.mode == "P" and "transparency" not in image.info:
            rgb, action = image.convert("RGB"), "opaque_palette_to_RGB"
        else:
            raise ValueError(f"Unsupported color/alpha source mode: {image.mode}")
        info["source_color_action"] = action
        return rgb, info


def make_patch(rgb, box):
    valid = rgb.crop(box)
    patch = Image.new("RGB", (224, 224), (255, 255, 255))
    patch.paste(valid, (0, 0))
    return patch


def patch_id(record, box):
    key = {"policy": POLICY, "source_path": record["relative_path"],
           "source_sha256": record["sha256"], "box": list(box)}
    return digest_bytes(json.dumps(key, sort_keys=True, separators=(",", ":")).encode())


def verify_source(record, dataset):
    path = safe_child(dataset, record["relative_path"])
    before = path.stat()
    data = path.read_bytes()
    after = path.stat()
    require(digest_bytes(data) == record["sha256"], f"Source hash changed: {path}")
    require(len(data) == int(record["size_bytes"]), f"Source size changed: {path}")
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            f"Source changed during read: {path}")
    rgb, info = rgb_from_bytes(data)
    require(rgb.size == (int(record["width"]), int(record["height"])),
            f"Saved source dimensions differ: {path}")
    require(info["source_mode_actual"] == record["mode"], f"Saved source mode differs: {path}")
    # Saved mtime remains in the manifest. Local-copy mtime is recorded separately;
    # byte identity is mandatory even when relocation changed filesystem metadata.
    return path, rgb, info, (after.st_size, after.st_mtime_ns)


def preflight(dataset, split, review, output_root):
    dataset, split, review, output_root = [Path(p).resolve()
                                         for p in (dataset, split, review, output_root)]
    for source in (split, review):
        require(source.is_dir(), f"Missing saved artifact directory: {source}")
    require(dataset.is_dir(), f"Missing source dataset: {dataset}")
    for protected in (split, review):
        require(output_root != protected and protected not in output_root.parents
                and output_root not in protected.parents, "Output overlaps protected artifacts")
    # The local repository may be inside the dataset's enclosing directory. Outputs
    # must still be outside every actual image class tree, checked below.
    require(output_root != dataset and output_root not in dataset.parents,
            "Output cannot equal or contain the dataset")
    inputs = {}

    def check(path, expected):
        require(bool(expected) and Path(path).is_file() and digest_file(path) == expected,
                f"Missing/changed saved artifact: {path}")
        inputs[str(Path(path).resolve())] = expected

    review_hashes = read_json(review / "output_hashes.json")
    inputs[str(review / "output_hashes.json")] = digest_file(review / "output_hashes.json")
    for name, expected in review_hashes.items():
        check(safe_child(review, name), expected)
    integrity = read_json(review / "integrity_report.json")
    require(integrity.get("computational_review_complete") is True
            and not integrity.get("measurement_errors") and not integrity.get("visual_errors")
            and not integrity.get("changed_inputs"), "Phase 16 review incomplete")
    # Old review's pending approval is historical; user's new approval is recorded
    # in this run, without modifying the original review.
    refs = integrity["input_fingerprints_sha256"]
    for name in ("COMPLETE.json", "train_manifest.csv"):
        candidates = [v for k, v in refs.items()
                      if k.endswith("/Dataset_Splits/" + split.name + "/" + name)]
        require(len(candidates) == 1, f"Review does not pin split artifact: {name}")
        check(split / name, candidates[0])
    completed = read_json(split / "COMPLETE.json")
    require(completed.get("run_fingerprint") == "4c32abb959757b67",
            "Unexpected fixed split run fingerprint")
    for name, expected in completed["files_sha256"].items():
        check(safe_child(split, name), expected)
    rows, fields = read_csv(split / "split_manifest.csv")
    required = {"relative_path", "sha256", "split", "class_folder", "class_id",
                "grade_label", "magnification", "size_bytes", "width", "height", "mode"}
    require(required <= set(fields), "Missing source provenance columns")
    by_path = {r["relative_path"]: r for r in rows}
    require(len(by_path) == len(rows) == sum(EXPECTED_COUNTS.values()),
            "Unexpected/duplicate fixed source membership")
    require(Counter(r["split"] for r in rows) == Counter(EXPECTED_COUNTS),
            "Fixed split counts changed")
    for partition, count in EXPECTED_COUNTS.items():
        part, part_fields = read_csv(split / f"{partition}_manifest.csv")
        require(set(part_fields) == set(fields) and len(part) == count
                and {r["relative_path"]: r for r in part}
                == {k: r for k, r in by_path.items() if r["split"] == partition},
                f"Fixed {partition} membership/provenance mismatch")
    excluded, _ = read_csv(split / "excluded_images.csv")
    require(not set(by_path).intersection(r["relative_path"] for r in excluded),
            "Excluded source appears in fixed split")
    definitions = set((r["class_folder"], r["grade_label"], r["class_id"]) for r in rows)
    require(len(definitions) == 3 and all(len({d[i] for d in definitions}) == 3
                                        for i in range(3)), "Saved class mapping inconsistent")
    for folder, _, _ in definitions:
        class_root = safe_child(dataset, folder)
        require(output_root != class_root and class_root not in output_root.parents
                and output_root not in class_root.parents, "Output overlaps image class tree")
    for field in ("sha256", "leakage_group_id", "verified_sample_id", "verified_patient_id"):
        memberships = defaultdict(set)
        for r in rows:
            if r.get(field):
                memberships[r[field]].add(r["split"])
        require(not any(len(v) > 1 for v in memberships.values()),
                f"Existing cross-split overlap in saved {field}")
    cost, _ = read_csv(review / "computational_cost_per_image.csv")
    cost = {r["relative_path"]: r for r in cost
            if r["native_patch_size"] == "224" and r["native_stride"] == "224"
            and r["policy"] == "keep_all"}
    train = {k: r for k, r in by_path.items() if r["split"] == "train"}
    require(set(cost) == set(train), "Phase 16 training membership differs")
    for relative, r in cost.items():
        require(all(r[k] == train[relative][k] for k in
                    ("sha256", "split", "class_folder", "class_id", "grade_label", "magnification")),
                f"Phase 16 provenance differs: {relative}")
    require(sum(int(r["selected_windows"]) for r in cost.values()) == EXPECTED_TRAIN_PATCHES,
            "Phase 16 training patch count differs")
    for r in rows:
        path = safe_child(dataset, r["relative_path"])
        require(path.is_file(), f"Missing source image: {path}")
        require(r["relative_path"].split("/")[0] == r["class_folder"],
                "Source path/class mismatch")
    return sorted(rows, key=lambda r: (r["split"], r["relative_path"])), fields, inputs, cost


PATCH_FIELDS = ["patch_id", "patch_relative_path", "patch_index", "x0", "y0", "x1", "y1",
                "valid_width", "valid_height", "padding_ltrb", "patch_file_sha256",
                "patch_rgb_sha256", "source_color_action", "source_mode_actual",
                "source_exif_orientation", "source_icc_sha256", "edge_anchored_x",
                "edge_anchored_y", "overlap_previous_x_pixels", "overlap_previous_y_pixels"]
SOURCE_QC_FIELDS = ["relative_path", "split", "grade_label", "magnification", "sha256",
                    "expected_patches", "generated_patches", "qc_readback_patches",
                    "frame_coverage", "reconstruction_exact", "valid_pixel_work",
                    "repeated_source_pixels", "padded_patches", "source_unchanged",
                    "actual_mtime_ns", "saved_mtime_ns", "mtime_matches_saved", "status"]


def qc_source(record, rgb, generated, run):
    """Reopen every PNG, verify hashes/pixels/white pad and reconstruct source."""
    width, height = rgb.size
    expected = boxes(width, height)
    require(len(generated) == len(expected), "Wrong patch count")
    observed = [(int(r["x0"]), int(r["y0"]), int(r["x1"]), int(r["y1"]))
                for r in generated]
    require(observed == expected and len(set(observed)) == len(expected),
            "Missing, repeated or reordered coordinates")
    xwork, _ = axis_qc(width, [(b[0], b[2]) for b in observed])
    ywork, _ = axis_qc(height, [(b[1], b[3]) for b in observed])
    reconstructed = Image.new("RGB", rgb.size)
    for r, box in zip(generated, observed):
        require(r["patch_id"] == patch_id(record, box), "Patch ID is not deterministic")
        require(all(r[k] == value for k, value in record.items()), "Source provenance changed")
        path = safe_child(run, r["patch_relative_path"])
        require(digest_file(path) == r["patch_file_sha256"], "PNG file hash differs")
        with Image.open(path) as saved:
            saved.load()
            require(saved.format == "PNG" and saved.mode == "RGB" and saved.size == (224, 224),
                    "Wrong saved patch format/mode/shape")
            require(digest_bytes(saved.tobytes()) == r["patch_rgb_sha256"], "RGB hash differs")
            valid_width, valid_height = box[2] - box[0], box[3] - box[1]
            require(saved.crop((0, 0, valid_width, valid_height)).tobytes()
                    == rgb.crop(box).tobytes(), "Patch source pixels changed")
            # Check padding independently of make_patch().
            if valid_width < 224:
                pad = saved.crop((valid_width, 0, 224, 224))
                require(pad.tobytes() == bytes([255]) * (pad.width * pad.height * 3),
                        "Nonwhite right padding")
            if valid_height < 224:
                pad = saved.crop((0, valid_height, valid_width, 224))
                require(pad.tobytes() == bytes([255]) * (pad.width * pad.height * 3),
                        "Nonwhite bottom padding")
            require(json.loads(r["padding_ltrb"]) == [0, 0, 224 - valid_width, 224 - valid_height],
                    "Padding metadata differs")
            reconstructed.paste(saved.crop((0, 0, valid_width, valid_height)), box[:2])
    require(reconstructed.tobytes() == rgb.tobytes(), "Source reconstruction differs")
    return xwork * ywork


def write_output_hash_index(run, rows):
    # Each PNG hash was computed on disk and independently checked during full
    # pixel readback. Reuse those verified values instead of a fourth PNG pass.
    output_hashes = {r["patch_relative_path"]: r["patch_file_sha256"] for r in rows}
    metadata = list(run.glob("*")) + list((run / "input_manifests").glob("*"))
    metadata += list((run / "models").rglob("*.csv"))
    for path in sorted(metadata):
        if path.is_file() and path.name not in {"output_hashes.json", "COMPLETE.json"}:
            output_hashes[path.relative_to(run).as_posix()] = digest_file(path)
    write_json(run / "output_hashes.json", output_hashes)


def run_phase17(dataset, split, review, output_root):
    started = time.perf_counter()
    dataset, split, review, output_root = map(Path, (dataset, split, review, output_root))
    records, fields, inputs, phase16 = preflight(dataset, split, review, output_root)
    require(not set(fields).intersection(PATCH_FIELDS), "Patch fields collide with saved source columns")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    run = output_root / f"patches_v{VERSION}_{timestamp}"
    run.mkdir(parents=True, exist_ok=False)
    (run / "input_manifests").mkdir()
    (run / "patches").mkdir()
    write_json(run / "approved_policy.json", APPROVAL)
    write_json(run / "run_configuration.json", {
        "version": VERSION, "dataset_root": str(dataset.resolve()),
        "fixed_split_run": str(split.resolve()), "phase16_review": str(review.resolve()),
        "policy": POLICY, "expected_source_counts": EXPECTED_COUNTS,
        "approved_training_patch_count": EXPECTED_TRAIN_PATCHES,
        "input_fingerprints_sha256": inputs,
        "software": {"python": platform.python_version(), "Pillow": PIL.__version__},
        "source_mtime_policy": "saved mtime preserved; relocated mtime recorded; hash identity mandatory",
        "shared_storage": "one physical PNG per patch; identical per-model manifests",
    })
    for name in ("split_manifest.csv", "train_manifest.csv", "validation_manifest.csv",
                 "test_manifest.csv", "excluded_images.csv", "split_config.json", "COMPLETE.json"):
        shutil.copyfile(split / name, run / "input_manifests" / name)
    all_rows, source_qc, errors, source_stats = [], [], [], {}
    print(f"Phase 17 output: {run}", flush=True)
    for index, record in enumerate(records, 1):
        generated = []
        try:
            path, rgb, color, stat = verify_source(record, dataset)
            source_stats[record["relative_path"]] = stat
            expected = boxes(*rgb.size)
            if record["split"] == "train":
                require(len(expected) == int(phase16[record["relative_path"]]["selected_windows"]),
                        "Native window count differs from completed Phase 16")
            for patch_index, box in enumerate(expected):
                identity = patch_id(record, box)
                relative = f"patches/{record['split']}/{identity}.png"
                destination = safe_child(run, relative)
                destination.parent.mkdir(parents=True, exist_ok=True)
                patch = make_patch(rgb, box)
                with destination.open("xb") as stream:
                    patch.save(stream, format="PNG", compress_level=3)
                xs, ys = starts(rgb.width), starts(rgb.height)
                ix, iy = xs.index(box[0]), ys.index(box[1])
                generated.append({**record, **color, "patch_id": identity,
                    "patch_relative_path": relative, "patch_index": patch_index,
                    "x0": box[0], "y0": box[1], "x1": box[2], "y1": box[3],
                    "valid_width": box[2] - box[0], "valid_height": box[3] - box[1],
                    "padding_ltrb": json.dumps([0, 0, 224 - (box[2]-box[0]), 224 - (box[3]-box[1])]),
                    "patch_file_sha256": digest_file(destination),
                    "patch_rgb_sha256": digest_bytes(patch.tobytes()),
                    "edge_anchored_x": rgb.width > 224 and box[0] == rgb.width - 224 and box[0] % 224 != 0,
                    "edge_anchored_y": rgb.height > 224 and box[1] == rgb.height - 224 and box[1] % 224 != 0,
                    "overlap_previous_x_pixels": max(0, xs[ix-1] + 224 - box[0]) if ix else 0,
                    "overlap_previous_y_pixels": max(0, ys[iy-1] + 224 - box[1]) if iy else 0})
            work = qc_source(record, rgb, generated, run)
            after = path.stat()
            require((after.st_size, after.st_mtime_ns) == stat, "Source metadata changed while generating")
            source_qc.append({
                **{k: record[k] for k in ("relative_path", "split", "grade_label", "magnification", "sha256")},
                "expected_patches": len(expected), "generated_patches": len(generated),
                "qc_readback_patches": len(generated), "frame_coverage": 1.0,
                "reconstruction_exact": True, "valid_pixel_work": work,
                "repeated_source_pixels": work - rgb.width * rgb.height,
                "padded_patches": sum(json.loads(r["padding_ltrb"]) != [0, 0, 0, 0] for r in generated),
                "source_unchanged": True, "actual_mtime_ns": stat[1],
                "saved_mtime_ns": record.get("mtime_ns", ""),
                "mtime_matches_saved": str(stat[1]) == record.get("mtime_ns", ""), "status": "passed"})
        except Exception as error:
            errors.append({"stage": "generation_or_pixel_qc", "relative_path": record["relative_path"],
                           "error": f"{type(error).__name__}: {error}"})
        all_rows.extend(generated)
        if index % 50 == 0 or index == len(records):
            print(f"{index}/{len(records)} sources; {len(all_rows)} patches; {len(errors)} errors", flush=True)
    return finalize(run, records, fields, inputs, all_rows, source_qc, errors,
                    source_stats, dataset, started)


def finalize(run, records, fields, inputs, all_rows, source_qc, errors, source_stats, dataset, started):
    def capture(stage, function):
        try:
            function()
        except Exception as error:
            errors.append({"stage": stage, "relative_path": "", "error": f"{type(error).__name__}: {error}"})

    manifest_fields = fields + PATCH_FIELDS
    write_csv(run / "patch_manifest.csv", all_rows, manifest_fields)
    # Verify serialized CSV contents, including every saved source column.
    serialized, serialized_fields = read_csv(run / "patch_manifest.csv")
    capture("manifest_roundtrip", lambda: require(serialized_fields == manifest_fields
        and serialized == [{k: str(r[k]) for k in manifest_fields} for r in all_rows],
        "Serialized master manifest differs"))
    source_map = {r["relative_path"]: r for r in records}
    for row in serialized:
        if any(row[k] != source_map[row["relative_path"]][k] for k in fields):
            errors.append({"stage": "serialized_provenance", "relative_path": row["relative_path"],
                           "error": "Serialized source provenance changed"})
            break
    for slug in POLICY["shared_encoders"]:
        folder = run / "models" / slug
        folder.mkdir(parents=True)
        shutil.copyfile(run / "patch_manifest.csv", folder / "patch_manifest.csv")
        for partition in EXPECTED_COUNTS:
            write_csv(folder / f"{partition}_manifest.csv",
                      [r for r in all_rows if r["split"] == partition], manifest_fields)
    model_equal = all(digest_file(run / "models" / "uni2_h" / name)
                      == digest_file(run / "models" / "virchow2" / name)
                      for name in ["patch_manifest.csv"] + [f"{s}_manifest.csv" for s in EXPECTED_COUNTS])
    capture("shared_encoder_manifests", lambda: require(model_equal, "Model manifests differ"))
    capture("master_model_manifest", lambda: require(
        digest_file(run / "patch_manifest.csv") == digest_file(run / "models" / "uni2_h" / "patch_manifest.csv"),
        "Master/model manifests differ"))
    capture("source_qc_count", lambda: require(len(source_qc) == len(records), "Not every source passed QC"))
    capture("patch_id_uniqueness", lambda: require(len({r["patch_id"] for r in all_rows}) == len(all_rows),
                                                  "Patch ID collision/duplication"))
    actual_files = {p.relative_to(run).as_posix() for p in (run / "patches").rglob("*.png")}
    capture("patch_inventory", lambda: require(actual_files == {r["patch_relative_path"] for r in all_rows},
                                               "Missing or unlisted PNG file"))
    counts = Counter(r["split"] for r in all_rows)
    capture("phase16_training_count", lambda: require(counts["train"] == EXPECTED_TRAIN_PATCHES,
                                                    "Training count differs from Phase 16"))
    # A second source-byte pass verifies originals after generation; it repeats no
    # completed analytical measurements. Files not referenced by fixed splits are untouched.
    for record in records:
        def unchanged():
            path = safe_child(dataset, record["relative_path"])
            current = path.stat()
            require(digest_file(path) == record["sha256"], "Original bytes changed after generation")
            require(source_stats.get(record["relative_path"]) == (current.st_size, current.st_mtime_ns),
                    "Original file metadata changed or source never passed generation")
        try:
            unchanged()
        except Exception as error:
            errors.append({"stage": "final_source_integrity", "relative_path": record["relative_path"],
                           "error": str(error)})
    for path, digest in inputs.items():
        capture("saved_input_integrity", lambda p=path, d=digest: require(digest_file(p) == d,
                                                                       f"Saved input changed: {p}"))
    for name in ("split_manifest.csv", "train_manifest.csv", "validation_manifest.csv",
                 "test_manifest.csv", "excluded_images.csv", "split_config.json", "COMPLETE.json"):
        source = Path(next(p for p in inputs if Path(p).name == name and "Dataset_Splits" in p))
        capture("snapshot_integrity", lambda n=name, p=source: require(
            digest_file(run / "input_manifests" / n) == digest_file(p), f"Snapshot differs: {n}"))
    # Identical pixel content can be background or overlap; report, never silently
    # drop patches or change fixed assignments. This does not establish patient independence.
    pixels = defaultdict(list)
    for r in all_rows:
        pixels[r["patch_rgb_sha256"]].append(r)
    duplicates = [{"patch_rgb_sha256": key, "patches": len(values),
                   "splits": ";".join(sorted({r["split"] for r in values})),
                   "distinct_sources": len({r["relative_path"] for r in values}),
                   "cross_split": len({r["split"] for r in values}) > 1}
                  for key, values in pixels.items() if len(values) > 1]
    write_csv(run / "duplicate_pixel_groups.csv", duplicates,
              ["patch_rgb_sha256", "patches", "splits", "distinct_sources", "cross_split"])
    write_csv(run / "source_qc.csv", source_qc, SOURCE_QC_FIELDS)
    strata = defaultdict(lambda: {"sources": set(), "patches": 0, "padded_patches": 0})
    for r in all_rows:
        item = strata[(r["split"], r["class_folder"], r["grade_label"], r["class_id"], r["magnification"])]
        item["sources"].add(r["relative_path"])
        item["patches"] += 1
        item["padded_patches"] += json.loads(r["padding_ltrb"]) != [0, 0, 0, 0]
    stratum_rows = [{**dict(zip(["split", "class_folder", "grade_label", "class_id", "magnification"], key)),
                     "source_images": len(value["sources"]), "patches": value["patches"],
                     "padded_patches": value["padded_patches"]} for key, value in sorted(strata.items())]
    write_csv(run / "split_class_magnification_summary.csv", stratum_rows,
              ["split", "class_folder", "grade_label", "class_id", "magnification",
               "source_images", "patches", "padded_patches"])
    write_csv(run / "errors.csv", errors, ["stage", "relative_path", "error"])
    report = {
        "status": "complete" if not errors else "failed", "version": VERSION,
        "policy_approved": True, "source_counts": dict(Counter(r["split"] for r in records)),
        "patch_counts": dict(counts), "unique_patch_ids": len({r["patch_id"] for r in all_rows}),
        "total_patches": len(all_rows), "source_qc_passed": len(source_qc),
        "patches_reopened_for_pixel_qc": sum(r["qc_readback_patches"] for r in source_qc),
        "padded_patches": sum(r["padded_patches"] for r in source_qc),
        "repeated_source_pixels_from_documented_overlap": sum(r["repeated_source_pixels"] for r in source_qc),
        "source_mtime_differences_from_saved_copy": sum(not r["mtime_matches_saved"] for r in source_qc),
        "shared_model_manifests_byte_identical": model_equal,
        "error_count": len(errors), "duplicate_pixel_groups": len(duplicates),
        "cross_split_duplicate_pixel_groups": sum(r["cross_split"] for r in duplicates),
        "patient_independence_established": False,
        "tissue_detector_used": False, "mask_analysis_repeated": False,
        "encoder_weights_loaded": False, "feature_extraction": False, "classification": False,
        "elapsed_seconds": time.perf_counter() - started,
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "software": {"python": platform.python_version(), "Pillow": PIL.__version__},
        "output_directory": str(run.resolve()),
    }
    write_json(run / "qc_report.json", report)
    markdown = f"""# Phase 17 generation and exhaustive QC

Status: **{report['status']}**. Errors: {len(errors)}.
Approved policy: native 224 x 224, stride 224, keep_all, edge anchoring.
Padding: white RGB (255,255,255), right/bottom only when a source dimension is below 224.

Fixed source counts: {report['source_counts']}.
Actual patch counts: {report['patch_counts']}; total {len(all_rows)}.
Source images passing pixel reconstruction and complete frame coverage: {len(source_qc)}/{len(records)}.
PNG files reopened and checked against source pixels: {report['patches_reopened_for_pixel_qc']}.
Padded patches: {report['padded_patches']}.
Shared UNI2-h/Virchow2 manifests byte identical: {model_equal}.

Every source column, including original class IDs, recorded magnification and split, is retained verbatim.
Patch IDs use the full SHA-256 of canonical approved geometry plus source path/hash and native coordinates.
One physical lossless PNG is shared by both encoders. Model manifests reference paths relative to this run root.
No resize, stain/color normalization, EXIF transpose, tissue rejection or augmentation is performed.
Permitted mode conversions are documented per patch; unsupported alpha/modes fail explicitly.
ICC profiles are recorded by hash without applying a color transform; source metadata is not copied to PNGs.
Original bytes and filesystem metadata are checked after generation; saved artifact hashes are rechecked.
Relocation-related saved-mtime differences: {report['source_mtime_differences_from_saved_copy']}.
Saved source mtime stays unchanged in manifests; actual local mtime is separately reported.

See source_qc.csv for counts, full-frame coverage, exact reconstruction, padding and repeated-pixel work.
See patch_manifest.csv for all source provenance, coordinates, edge overlap, file/RGB hashes and padding.
See split_class_magnification_summary.csv for complete output strata and errors.csv for all failures.
Duplicate RGB groups: {len(duplicates)}; cross-split groups: {report['cross_split_duplicate_pixel_groups']}.
These may reflect identical background/overlapping content; no patch or source is removed or reassigned.
Exact source hashes and saved leakage/patient/sample groups are checked for cross-split overlap.
No patient-independent claim or biological tissue detection validation is made.
Held-out images undergo only this already fixed geometry and technical QC, without policy tuning.

COMPLETE.json is written only after all checks pass. Failed runs remain separate and receive no completion marker.
No model weights, encoder inference, features, classifiers or subsequent phases are executed.
"""
    with (run / "qc_report.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(markdown)
    write_output_hash_index(run, all_rows)
    if errors:
        raise RuntimeError(f"Phase 17 failed with {len(errors)} errors. Inspect {run / 'errors.csv'}; no COMPLETE.json.")
    write_json(run / "COMPLETE.json", {"completed_utc": report["finished_utc"],
               "phase": 17, "status": "complete", "qc_report_sha256": digest_file(run / "qc_report.json"),
               "output_hashes_sha256": digest_file(run / "output_hashes.json"),
               "patch_counts": dict(counts), "policy_sha256": digest_file(run / "approved_policy.json")})
    print(json.dumps(report, indent=2), flush=True)
    print("STOP: Phase 17 complete. No subsequent phase was started.", flush=True)
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", type=Path, required=True)
    parser.add_argument("--review", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    run_phase17(args.dataset, args.split, args.review, args.output_root)
