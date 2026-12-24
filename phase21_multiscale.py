"""Phase 21: Colab-only full-field RGB global views and verified Phase 17 locals.

One global view is linked to the complete existing bag of local windows from
the SAME assigned original image. No encoder imports, weights, embeddings,
augmentation, learned preprocessing, new splits or clinical validation.
Unassigned Normal sources are recorded, not allocated or generated as views.
"""
import csv
import hashlib
import io
import json
import math
import platform
from collections import Counter, defaultdict
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path, PurePosixPath

import PIL
from PIL import Image, ImageDraw, ImageFile, features

VERSION = "1.0"
EXPECTED_SOURCES = {"train": 1329, "validation": 285, "test": 285}
EXPECTED_LOCALS = {"train": 21278, "validation": 4560, "test": 4560}
MODELS = {"uni2_h": "MahmoodLab/UNI2-h", "virchow2": "paige-ai/Virchow2"}
ImageFile.LOAD_TRUNCATED_IMAGES = False


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for part in iter(lambda: stream.read(1024*1024), b""):
            digest.update(part)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def canonical_hash(value):
    return sha_bytes(json.dumps(value, sort_keys=True, separators=(",", ":")).encode())


def child(root, relative):
    require(relative and ":" not in relative and "\\" not in relative
            and not PurePosixPath(relative).is_absolute()
            and all(p not in {"", ".", ".."} for p in relative.split("/")),
            f"Unsafe relative path: {relative!r}")
    path = Path(root).joinpath(*PurePosixPath(relative).parts).resolve()
    require(Path(root).resolve() in path.parents, "Path escapes declared root")
    return path


def colab_only(project):
    try:
        import google.colab  # noqa: F401
    except ImportError:
        raise RuntimeError("Phase 21 real-data generation is restricted to Colab; local tests use synthetic fixtures only.") from None
    mount = Path("/content/drive/MyDrive").resolve()
    require(mount.is_dir() and mount in Path(project).resolve().parents,
            "Mount Drive in section 1 and use the explicit project path on Drive.")


def source_id(dataset, relative, digest):
    return canonical_hash({"dataset": dataset, "relative_path": relative, "sha256": digest})


def rgb_decode(data):
    with Image.open(io.BytesIO(data)) as image:
        require(getattr(image, "n_frames", 1) == 1, "Multi-frame image requires a separate approved interpretation")
        image.load()
        mode = image.mode
        if mode == "RGB":
            rgb, action = image.copy(), "RGB_unchanged"
        elif mode == "L":
            rgb, action = image.convert("RGB"), "grayscale_channel_replication"
        elif mode == "RGBA" and image.getchannel("A").getextrema() == (255, 255):
            rgb, action = image.convert("RGB"), "drop_fully_opaque_alpha_RGB_preserved"
        elif mode == "P" and "transparency" not in image.info:
            rgb, action = image.convert("RGB"), "opaque_palette_to_RGB"
        else:
            raise ValueError(f"Unapproved color/alpha mode: {mode}; no implicit compositing")
        return rgb, {"decoded_mode": mode, "color_action": action,
                     "exif_orientation": str(image.getexif().get(274, "")),
                     "exif_transpose_applied": False,
                     "icc_profile_sha256": sha_bytes(image.info["icc_profile"])
                     if image.info.get("icc_profile") else ""}


def full_field_global(rgb, target, interpolation):
    """Explicit Phase 21 image geometry, not a hidden official center crop.

    Pad to a square BEFORE resizing. Never enlarge a small original. Output
    remains unnormalized RGB; a later encoder pipeline must review its saved
    official crop settings rather than silently crop this field again.
    """
    allowed = {"nearest": Image.Resampling.NEAREST, "bilinear": Image.Resampling.BILINEAR,
               "bicubic": Image.Resampling.BICUBIC, "lanczos": Image.Resampling.LANCZOS}
    require(interpolation in allowed and target > 0, "Unsupported saved interpolation/target")
    width, height = rgb.size
    side = max(width, height, target)
    left, top = (side-width)//2, (side-height)//2
    padding = [left, top, side-width-left, side-height-top]
    canvas = Image.new("RGB", (side, side), (255, 255, 255))
    canvas.paste(rgb, (left, top))
    result = canvas if side == target else canvas.resize((target, target), allowed[interpolation])
    return result, {"original_width": width, "original_height": height,
        "canvas_side_native_pixels": side, "padding_ltrb_native": json.dumps(padding),
        "source_extent_xyxy_native": json.dumps([0, 0, width, height]),
        "resize_scale": target/side, "artificial_enlargement": False,
        "full_field_geometrically_retained": True, "output_width": target, "output_height": target,
        "interpolation": interpolation, "cropping_applied": False,
        "all_microscopic_detail_preserved": "not_claimed_after_downsampling"}


def starts(length, size=224, stride=224):
    require(length > 0, "Invalid native dimension")
    if length <= size:
        return [0]
    values = list(range(0, length-size+1, stride))
    if values[-1] != length-size:
        values.append(length-size)
    return values


def validate_patch_alignment(fixed, patches, policy):
    refs = {r["relative_path"]: r for r in fixed}
    require(len(refs) == len(fixed), "Repeated fixed source paths")
    require(Counter(r["split"] for r in fixed) == Counter(EXPECTED_SOURCES), "Fixed source counts changed")
    require(Counter(r["split"] for r in patches) == Counter(EXPECTED_LOCALS), "Phase 17 patch counts changed")
    require(len({r["patch_id"] for r in patches}) == len(patches), "Repeated patch IDs")
    require(len({r["patch_relative_path"] for r in patches}) == len(patches), "Repeated patch paths")
    by_source = defaultdict(list)
    for row in patches:
        require(row["relative_path"] in refs, "Patch references an unknown original")
        ref = refs[row["relative_path"]]
        require(all(row[k] == value for k, value in ref.items()), "Patch/source provenance or split differs")
        box = [int(row[k]) for k in ("x0", "y0", "x1", "y1")]
        expected = canonical_hash({"policy": policy, "source_path": ref["relative_path"],
                                   "source_sha256": ref["sha256"], "box": box})
        # Phase 17 IDs use exactly this sorted canonical JSON serialization.
        require(row["patch_id"] == expected, "Patch ID differs from its source/coordinates/policy")
        require(row["patch_relative_path"] == f"patches/{ref['split']}/{row['patch_id']}.png",
                "Unexpected patch storage path")
        by_source[row["relative_path"]].append(row)
    for path, ref in refs.items():
        width, height = int(ref["width"]), int(ref["height"])
        expected_boxes = {(x, y, min(x+224, width), min(y+224, height))
                          for y in starts(height) for x in starts(width)}
        rows = by_source[path]
        observed = [tuple(int(r[k]) for k in ("x0", "y0", "x1", "y1")) for r in rows]
        require(len(observed) == len(set(observed)) and set(observed) == expected_boxes,
                "Local bag has missing/repeated/unsafe native windows")
        by_source[path] = sorted(rows, key=lambda r: int(r["patch_index"]))
    return by_source


def verify_local_bytes(data, record, rgb):
    require(sha_bytes(data) == record["patch_file_sha256"], "Existing Phase 17 PNG hash mismatch")
    box = tuple(int(record[k]) for k in ("x0", "y0", "x1", "y1"))
    with Image.open(io.BytesIO(data)) as local:
        local.load()
        require(local.format == "PNG" and local.mode == "RGB" and local.size == (224, 224),
                "Existing local view has unexpected shape/mode/format")
        expected = Image.new("RGB", (224, 224), (255, 255, 255))
        expected.paste(rgb.crop(box), (0, 0))
        require(local.tobytes() == expected.tobytes(), "Native local pixels/padding differ from the original")
        require(sha_bytes(local.tobytes()) == record["patch_rgb_sha256"], "Local RGB identity changed")
        padding = [0, 0, 224-(box[2]-box[0]), 224-(box[3]-box[1])]
        require(json.loads(record["padding_ltrb"]) == padding, "Local padding metadata mismatch")
        return {"native_pixels_exact": True, "output_width": 224, "output_height": 224,
                "source_xyxy_native": json.dumps(box), "padding_ltrb_native": json.dumps(padding),
                "native_digital_sample_only": True, "new_optical_resolution_claim": False,
                "uniform_pixels_review_flag": all(lo == hi for lo, hi in local.getextrema())}


def record_registry(fixed, excluded, external, reference):
    sources = []
    for row in fixed:
        sources.append({**row, "source_image_id": source_id("CRC-HGD-v1", row["relative_path"], row["sha256"]),
            "source_dataset": "CRC-HGD-v1", "class_label": row["grade_label"],
            "phase21_status": "eligible_fixed_split_grade", "record_role": "assigned_generation_scope",
            "physical_mpp": "unknown", "physical_scale_verified": False,
            "patient_independence_verified": False})
    references = {r["relative_path"]: r for r in reference}
    for row in excluded:
        require(row["class_folder"] in {"Normal_Colon", "Mixed_Normal_Tumoral_Colon"},
                "Unexpected previous excluded population; needs a separate eligibility review")
        ref = references.get(row["relative_path"])
        require(ref is not None and ref["sha256"] == row["sha256"], "Unassigned HGD provenance differs")
        normal = row["class_folder"] == "Normal_Colon"
        sources.append({**row, "split": "", "class_id": "", "class_label": "Normal" if normal else "Mixed",
            "source_dataset": "CRC-HGD-v1", "source_image_id": source_id("CRC-HGD-v1", row["relative_path"], row["sha256"]),
            "phase21_status": "blocked_no_approved_split_and_identity" if normal else "excluded_mixed_not_pure_Normal",
            "record_role": "Normal_provenance_review_only" if normal else "excluded_reference_only",
            "physical_mpp": "unknown", "physical_scale_verified": False, "patient_independence_verified": False})
    require(len(external) == 741, "External NORM audit population changed")
    clear = 0
    for row in external:
        clear_candidate = row["automated_disposition"] == "technical_candidate_pending_histological_review"
        clear += clear_candidate
        sources.append({**row, "source_dataset": "CRC-VAL-HE-7K", "split": "", "class_id": "",
            "class_label": "Normal", "magnification": "unknown_not_documented_per_image",
            "source_image_id": source_id("CRC-VAL-HE-7K", row["relative_path"], row["sha256"]),
            "phase21_status": "blocked_no_approved_split_and_no_larger_native_field" if clear_candidate
                              else "retained_existing_quality_review_hold",
            "record_role": "conditional_external_candidate_registry_only" if clear_candidate else "quality_hold_registry_only",
            "physical_mpp": "0.5_publisher_description_only", "physical_scale_verified": False,
            "patient_independence_verified": False, "genuine_global_local_scale_gain_supported": False})
    require(clear == 740, "External quality-review disposition changed")
    require(len({r["source_image_id"] for r in sources}) == len(sources), "Repeated source identifiers")
    return sources


def inspect_inputs(project, norm_audit):
    require((Path(norm_audit)/"AUDIT_COMPLETE.json").is_file(),
            "NORM audit is absent on Drive. Use the Phases 22-31 setup and 'Recover the missing NORM audit' cell "
            "to restore or reuse explicitly located verified reports, or explicitly rebuild the unavailable audit; "
            "set its actual resulting audit path before rerunning Phase 21; "
            "or run independent Phase 22 for the fixed three-grade scope. No newest-run fallback.")
    results = project / "Results"
    paths = {"split": results/"Dataset_Splits/run_4c32abb959757b67",
        "preprocess": results/"Preprocessing/v1.1_20261223T155112310981Z",
        "review": results/"Patch_Policy_Review/review_v1.0_20261223T175037484602Z",
        "patches": results/"Patch_Generation/patches_v1.0_20261223T185220741645Z",
        "norm_audit": Path(norm_audit)}
    fingerprints = {}
    def pin(path, expected=None):
        require(path.is_file(), f"Missing explicit prior artifact: {path}; no newest-run fallback")
        value = sha_file(path)
        require(expected is None or value == expected, f"Prior artifact changed: {path}")
        fingerprints[str(path)] = value
    review_hashes = read_json(paths["review"]/"output_hashes.json")
    pin(paths["review"]/"output_hashes.json")
    pin(paths["review"]/"integrity_report.json", review_hashes["integrity_report.json"])
    previous = read_json(paths["review"]/"integrity_report.json")
    require(previous["computational_review_complete"], "Phase 16 comparison/review is incomplete")
    for folder, name in (("split", "COMPLETE.json"), ("preprocess", "COMPLETE.json")):
        path = paths[folder]/name
        require(str(path) in previous["input_fingerprints_sha256"], "Saved run is not pinned by Phase 16")
        pin(path, previous["input_fingerprints_sha256"][str(path)])
    split_complete = read_json(paths["split"]/"COMPLETE.json")
    for name in ("split_manifest.csv", "train_manifest.csv", "validation_manifest.csv",
                 "test_manifest.csv", "excluded_images.csv", "split_config.json"):
        pin(paths["split"]/name, split_complete["files_sha256"][name])
    pp_complete = read_json(paths["preprocess"]/"COMPLETE.json")
    for name in ("preprocessing_config.json", "model_specs.json", "uni2_h_official_config.json", "virchow2_official_config.json"):
        pin(paths["preprocess"]/name, pp_complete["files_sha256"][name])
    pp_config = read_json(paths["preprocess"]/"preprocessing_config.json")
    specs = read_json(paths["preprocess"]/"model_specs.json")
    require(set(specs) == set(MODELS), "Unexpected saved model set")
    for slug, repo in MODELS.items():
        spec = specs[slug]
        require(spec["repo_id"] == repo and len(spec["revision"]) == 40, "Saved model identity/revision invalid")
        require(sha_file(paths["preprocess"]/f"{slug}_official_config.json") == spec["official_config_sha256"],
                "Saved official configuration fingerprint differs")
        body = dict(spec)
        expected = body.pop("preprocessing_spec_sha256")
        require(sha_bytes(json.dumps(body, sort_keys=True).encode()) == expected,
                "Saved preprocessing specification fingerprint differs")
        require(tuple(spec["resolved_config"]["input_size"]) == (3, 224, 224),
                "Current approved native local reuse requires documented 3x224x224 input; do not invent a resize")
        require(spec["canvas_pad_rgb"] == [255, 255, 255], "Saved padding policy differs")
    require(pp_config["versions"]["Pillow"] == PIL.__version__ == metadata.version("Pillow"),
            "Use the saved Pillow version, restart if packages changed, then run sections 1 and 21 only")
    pg = paths["patches"]
    pin(pg/"COMPLETE.json")
    pg_complete = read_json(pg/"COMPLETE.json")
    require(pg_complete["phase"] == 17 and pg_complete["status"] == "complete", "Phase 17 is incomplete")
    pin(pg/"output_hashes.json", pg_complete["output_hashes_sha256"])
    pg_hashes = read_json(pg/"output_hashes.json")
    for name in ("qc_report.json", "approved_policy.json", "patch_manifest.csv",
                 "models/uni2_h/patch_manifest.csv", "models/virchow2/patch_manifest.csv"):
        pin(pg/name, pg_hashes[name])
    require(fingerprints[str(pg/"patch_manifest.csv")] == fingerprints[str(pg/"models/uni2_h/patch_manifest.csv")]
            == fingerprints[str(pg/"models/virchow2/patch_manifest.csv")], "Phase 17 encoder manifests do not align")
    require(read_json(pg/"qc_report.json")["status"] == "complete", "Phase 17 QC did not pass")
    policy = read_json(pg/"approved_policy.json")["approved_policy"]
    require(policy["native_patch_size"] == policy["stride"] == [224, 224]
            and policy["window_selection"] == "keep_all"
            and policy["edge_handling"] == "anchor_last_full_window"
            and policy["padding_rgb"] == [255, 255, 255], "Approved local policy differs")
    audit = paths["norm_audit"]
    pin(audit/"AUDIT_COMPLETE.json")
    am = read_json(audit/"AUDIT_COMPLETE.json")
    pin(audit/"output_hashes.json", am["output_hashes_sha256"])
    ah = read_json(audit/"output_hashes.json")
    for name in ("audit_summary.json", "norm_inventory.csv", "crc_hgd_reference_inventory.csv",
                 "exclusions_and_review_holds.csv", "visual_assessment.json", "visual_quality_review.png"):
        pin(audit/name, ah[name])
    require(read_json(audit/"audit_summary.json")["audit_status"] == "complete", "NORM audit is incomplete")
    fixed, _ = read_csv(paths["split"]/"split_manifest.csv")
    require(set(r["class_folder"] for r in fixed) == set(pp_config["primary_class_definitions"]),
            "Saved class mapping population differs")
    for r in fixed:
        definition = pp_config["primary_class_definitions"][r["class_folder"]]
        require(r["grade_label"] == definition["grade_label"] and r["class_id"] == str(definition["saved_class_id"]),
                "Saved original grade label/ID differs")
    for split in EXPECTED_SOURCES:
        rows, _ = read_csv(paths["split"]/f"{split}_manifest.csv")
        require({r["relative_path"]: r for r in rows} == {r["relative_path"]: r for r in fixed if r["split"] == split},
                f"Preserved split membership differs: {split}")
    for field in ("sha256", "leakage_group_id", "verified_sample_id", "verified_patient_id"):
        memberships = defaultdict(set)
        for r in fixed:
            if r.get(field):
                memberships[r[field]].add(r["split"])
        require(not any(len(s) > 1 for s in memberships.values()), f"Existing cross-split {field} overlap")
    patch_rows, _ = read_csv(pg/"patch_manifest.csv")
    by_source = validate_patch_alignment(fixed, patch_rows, policy)
    external, _ = read_csv(audit/"norm_inventory.csv")
    reference, _ = read_csv(audit/"crc_hgd_reference_inventory.csv")
    excluded, _ = read_csv(paths["split"]/"excluded_images.csv")
    registry = record_registry(fixed, excluded, external, reference)
    paths["dataset"] = Path(pp_config["dataset_path"])
    require(paths["dataset"].is_dir(), "Original dataset from saved preprocessing is not mounted")
    return paths, fingerprints, specs, registry, by_source, pg_hashes


VIEW_FIELDS = ["source_image_id", "source_dataset", "relative_path", "source_sha256", "class_label", "class_id",
               "split", "magnification", "physical_mpp", "physical_scale_verified"]


def linkage(source):
    return {k: (source["sha256"] if k == "source_sha256" else source.get(k, "")) for k in VIEW_FIELDS}


def generate_assigned_views(run, paths, specs, registry, by_source, pg_hashes):
    """Synthetic tests call this core directly; production wrapper enforces Colab."""
    globals_out, locals_out, pairs_out, qc, errors = [], [], [], [], []
    source_stats = {}
    config = specs["uni2_h"]["resolved_config"]
    global_fingerprint = canonical_hash({"stage": "Phase21", "version": VERSION,
        "geometry": "white_square_canvas_then_full_field_resize_no_crop_no_upscale",
        "target": config["input_size"], "interpolation": config["interpolation"],
        "saved_spec_sha256": specs["uni2_h"]["preprocessing_spec_sha256"]})
    assigned = [r for r in registry if r["phase21_status"] == "eligible_fixed_split_grade"]
    for index, source in enumerate(assigned, 1):
        try:
            require(source["split"] in EXPECTED_SOURCES, "A view cannot be generated before a source has a fixed split")
            path = child(paths["dataset"], source["relative_path"])
            before = path.stat()
            data = path.read_bytes()
            require(sha_bytes(data) == source["sha256"] and len(data) == int(source["size_bytes"]),
                    "Original source hash/size differs")
            rgb, color = rgb_decode(data)
            require(rgb.size == (int(source["width"]), int(source["height"])), "Original decoded dimensions differ")
            source_stats[source["relative_path"]] = (before.st_size, before.st_mtime_ns)
            global_image, geometry = full_field_global(rgb, int(config["input_size"][-1]), config["interpolation"])
            global_id = canonical_hash({"source_image_id": source["source_image_id"], "geometry": global_fingerprint})
            relative = f"global_views/{source['split']}/{global_id}.png"
            destination = child(run, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            with destination.open("xb") as stream:
                global_image.save(stream, format="PNG", compress_level=3)
            saved_bytes = destination.read_bytes()
            with Image.open(io.BytesIO(saved_bytes)) as saved:
                saved.load()
                require(saved.format == "PNG" and saved.mode == "RGB" and saved.size == global_image.size,
                        "Global output shape/mode mismatch")
                require(saved.tobytes() == global_image.tobytes(), "Global lossless readback differs")
            repeated, _ = full_field_global(rgb, int(config["input_size"][-1]), config["interpolation"])
            require(repeated.tobytes() == global_image.tobytes(), "Global geometry not reproducible")
            global_row = {**linkage(source), **color, **geometry,
                "global_view_id": global_id, "global_view_path_relative_to_run": relative,
                "global_view_file_sha256": sha_bytes(saved_bytes),
                "global_view_rgb_sha256": sha_bytes(global_image.tobytes()),
                "uniform_pixels_review_flag": all(lo == hi for lo, hi in global_image.getextrema()),
                "global_geometry_fingerprint": global_fingerprint,
                "intended_encoder": "uni2_h", "image_normalization_applied": False,
                "official_tensor_transform_applied": False,
                "official_crop_pct_requires_future_field_review": float(config["crop_pct"]) != 1.0}
            source_locals, source_pairs = [], []
            for patch in by_source[source["relative_path"]]:
                local_path = child(paths["patches"], patch["patch_relative_path"])
                require(pg_hashes[patch["patch_relative_path"]] == patch["patch_file_sha256"],
                        "Local patch manifest/hash index differs")
                local_bytes = local_path.read_bytes()
                checks = verify_local_bytes(local_bytes, patch, rgb)
                local_row = {**linkage(source), **checks, "local_view_id": patch["patch_id"],
                    "local_view_path_absolute": str(local_path),
                    "local_view_path_relative_to_Phase17": patch["patch_relative_path"],
                    "local_view_file_sha256": patch["patch_file_sha256"],
                    "local_view_rgb_sha256": patch["patch_rgb_sha256"],
                    "x0": patch["x0"], "y0": patch["y0"], "x1": patch["x1"], "y1": patch["y1"],
                    "edge_anchored_x": patch["edge_anchored_x"], "edge_anchored_y": patch["edge_anchored_y"],
                    "overlap_previous_x_pixels": patch["overlap_previous_x_pixels"],
                    "overlap_previous_y_pixels": patch["overlap_previous_y_pixels"],
                    "local_storage_policy": "reuse_verified_immutable_Phase17_file; no_new_local_file",
                    "digital_sampling_gain_vs_global": geometry["canvas_side_native_pixels"]/geometry["output_width"],
                    "true_optical_resolution_gain": False, "genuine_physical_high_detail_verified": False,
                    "morphology_preservation_status": "native_RGB_pixels_exact; clinical_detail_adequacy_not_adjudicated",
                    "intended_encoder": "virchow2", "image_normalization_applied": False,
                    "official_tensor_transform_applied": False,
                    "official_crop_pct_requires_future_field_review": float(specs["virchow2"]["resolved_config"]["crop_pct"]) != 1.0}
                source_locals.append(local_row)
                source_pairs.append({**linkage(source),
                    "pair_id": canonical_hash({"global_view_id": global_id, "local_view_id": patch["patch_id"]}),
                    "global_view_id": global_id, "local_view_id": patch["patch_id"],
                    "global_view_path_relative_to_run": relative, "local_view_path_absolute": str(local_path),
                    "local_source_xyxy_native": checks["source_xyxy_native"],
                    "pairing_basis": "same_exact_original_path_SHA_and_split; never_cross_magnification_image_matching"})
            after = path.stat()
            require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
                    "Original metadata changed during generation")
            globals_out.append(global_row)
            locals_out.extend(source_locals)
            pairs_out.extend(source_pairs)
            qc.append({**linkage(source), "technical_qc": "passed", "global_views": 1,
                "local_views_verified_and_reused": len(source_locals), "paired_rows": len(source_pairs),
                "global_readback_exact": True, "global_replay_exact": True, "local_native_pixels_exact": True,
                "source_unchanged_during_read": True,
                    "review_flags": "unknown_MPP; no_optical_resolution_claim; clinical_detail_manual_review_pending"
                                + ("; ambiguous_magnification_retained" if source["magnification"] in {"ambiguous", "unknown"} else ""),
                "clinical_or_four_class_approval": False})
        except Exception as error:
            errors.append({"source_image_id": source["source_image_id"], "relative_path": source["relative_path"],
                           "error": f"{type(error).__name__}: {error}"})
        if index % 50 == 0 or index == len(assigned):
            print(f"Phase 21: {index}/{len(assigned)} assigned originals; {len(globals_out)} globals; "
                  f"{len(locals_out)} verified reused locals; {len(errors)} errors", flush=True)
    return globals_out, locals_out, pairs_out, qc, errors, source_stats


def verify_pairs(registry, globals_out, locals_out, pairs):
    sources = {r["source_image_id"]: r for r in registry}
    gs = {r["global_view_id"]: r for r in globals_out}
    ls = {r["local_view_id"]: r for r in locals_out}
    require(len(gs) == len(globals_out) and len(ls) == len(locals_out), "Duplicate generated/reused view identities")
    require(len({r["pair_id"] for r in pairs}) == len(pairs), "Duplicate paired rows")
    require(len(pairs) == len(locals_out), "Missing local-to-global pair")
    paired_locals = set()
    for pair in pairs:
        require(pair["global_view_id"] in gs and pair["local_view_id"] in ls, "Unresolved paired view")
        require(pair["source_image_id"] in sources, "Pair refers to an unknown original")
        original = sources[pair["source_image_id"]]
        require(original["phase21_status"] == "eligible_fixed_split_grade" and original["split"] in EXPECTED_SOURCES,
                "An unassigned/unapproved source received views")
        require(all(all(row[k] == value for k, value in linkage(original).items())
                    for row in (pair, gs[pair["global_view_id"]], ls[pair["local_view_id"]])),
                "Pair crosses source identity, original, class, magnification or split")
        paired_locals.add(pair["local_view_id"])
    require(paired_locals == set(ls), "Unpaired local views")
    require({r["source_image_id"] for r in globals_out} == {r["source_image_id"] for r in locals_out},
            "Global and local original-image populations differ")


def contact_sheets(run, paths, registry, globals_out, locals_out):
    directory = run/"multiscale_visual_review"
    directory.mkdir()
    gs = {r["source_image_id"]: r for r in globals_out}
    ls = defaultdict(list)
    for row in locals_out:
        ls[row["source_image_id"]].append(row)
    selected = {}
    for row in sorted(registry, key=lambda r: (r["source_dataset"], r["relative_path"])):
        if row["source_image_id"] in gs and row["split"] == "train":
            selected.setdefault((row["class_label"], row["magnification"]), row)
        elif row["source_dataset"] == "CRC-HGD-v1" and row["class_label"] == "Normal":
            selected.setdefault(("Normal_provenance_only", row["magnification"]), row)
    rows = list(selected.values())
    entries, errors = [], []
    for start in range(0, len(rows), 4):
        subset = rows[start:start+4]
        sheet = Image.new("RGB", (3*232, len(subset)*270), "white")
        draw = ImageDraw.Draw(sheet)
        for i, source in enumerate(subset):
            try:
                original_path = child(paths["dataset"], source["relative_path"])
                data = original_path.read_bytes()
                require(sha_bytes(data) == source["sha256"], "Visual original hash changed")
                original, _ = rgb_decode(data)
                original.thumbnail((224, 224))  # Display only, never a generated dataset view.
                y = i*270
                sheet.paste(original, (0, y+22))
                draw.text((0, y), "Original (display only)", fill="black")
                status = "blocked_unassigned_Normal; no_views_generated"
                if source["source_image_id"] in gs:
                    global_row = gs[source["source_image_id"]]
                    local_row = ls[source["source_image_id"]][len(ls[source["source_image_id"]])//2]
                    with Image.open(child(run, global_row["global_view_path_relative_to_run"])) as global_image:
                        global_image.load()
                        sheet.paste(global_image, (232, y+22))
                    with Image.open(local_row["local_view_path_absolute"]) as local_image:
                        local_image.load()
                        sheet.paste(local_image, (464, y+22))
                    draw.text((232, y), "Global full field", fill="black")
                    draw.text((464, y), "Existing native local", fill="black")
                    status = "technical_pair_review; no_clinical_approval"
                else:
                    draw.text((232, y+50), "Global BLOCKED: no split", fill="black")
                    draw.text((464, y+50), "Local BLOCKED: no split", fill="black")
                label = f"{source['class_label']} | {source['magnification']} | {source['split'] or 'UNASSIGNED'}"
                draw.text((0, y+248), label, fill="black")
                entries.append({"source_image_id": source["source_image_id"], "class_label": source["class_label"],
                    "magnification": source["magnification"], "source_dataset": source["source_dataset"],
                    "relative_path": source["relative_path"], "source_sha256": source["sha256"], "status": status,
                    "global_view_id": global_row["global_view_id"] if source["source_image_id"] in gs else "",
                    "local_view_id": local_row["local_view_id"] if source["source_image_id"] in gs else "",
                    "selected_local_source_xyxy_native": local_row["source_xyxy_native"] if source["source_image_id"] in gs else "",
                    "reviewer": "", "review_decision": ""})
            except Exception as error:
                errors.append({"source_image_id": source["source_image_id"], "relative_path": source["relative_path"],
                               "error": f"Visual review failure: {type(error).__name__}: {error}"})
        sheet.save(directory/f"original_global_local_{start//4+1:03d}.png")
    # External originals are not accessible via their archived local D: paths in Colab.
    # Reuse the verified prior display sheet instead of fabricating new unassigned views.
    audit_sheet = paths["norm_audit"]/"visual_quality_review.png"
    with (directory/"external_Normal_prior_audit_only.png").open("xb") as stream:
        stream.write(audit_sheet.read_bytes())
    write_csv(directory/"review_manifest.csv", entries)
    return entries, errors


def run_phase21(project, norm_audit, apply_stain_normalization=False):
    project, norm_audit = Path(project), Path(norm_audit)
    colab_only(project)
    require(not apply_stain_normalization,
            "Stain normalization is not approved: no training-only reference and original/normalized nuclear-detail QC exist")
    paths, fingerprints, specs, registry, by_source, pg_hashes = inspect_inputs(project, norm_audit)
    root = project/"Results/Phase21_Preprocessing_Multiscale"
    for protected in paths.values():
        require(root.resolve() != protected.resolve() and protected.resolve() not in root.resolve().parents
                and root.resolve() not in protected.resolve().parents, "Output overlaps a protected source artifact")
    run = root/("views_v"+VERSION+"_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    run.mkdir(parents=True, exist_ok=False)
    preprocessing = {"version": VERSION, "source_paths": {k: str(v) for k, v in paths.items()},
        "input_fingerprints_sha256": fingerprints, "saved_model_specifications": specs,
        "saved_normalization_mean_std_applied_to_RGB_files": False,
        "official_encoder_tensor_transform_applied": False,
        "geometry_is_Phase21_full_field_RGB_view_not_claimed_identical_to_saved_timm_eval": True,
        "downstream_requirement": "review exact saved per-model eval/crop/normalization; do not silently resize/crop these views again",
        "stain_normalization": {"applied": False, "status": "investigated_not_approved",
            "reference": None, "parameters": None, "reference_split": None,
            "original_vs_normalized_comparison": "not_executed; required_before_any_future_approval",
            "reason": "No approved training-only reference or validated nuclear/tissue-detail QC; source-bias removal not established"},
        "source_images_modified": False, "EXIF_transpose": False, "stain_or_color_transforms": False,
        "software": {"python": platform.python_version(), "Pillow": PIL.__version__,
                     "JPEG_codec": features.version_codec("jpg")}}
    preprocessing["configuration_fingerprint"] = canonical_hash(preprocessing)
    write_json(run/"preprocessing_config.json", preprocessing)
    multiscale = {"pairing": "one_global_to_complete_local_bag_from_the_same_original",
        "global": "full_available_field_white_square_canvas_then_saved_UNI2h_interpolation_to_saved_input_size; no_upscale_or_crop",
        "local": "all_approved_224_stride224_keep_all_Phase17_windows; verified_and_referenced_not_regenerated",
        "local_file_root": str(paths["patches"]), "new_local_files_written": False,
        "global_paths_relative_to": "this_Phase21_run", "local_paths_relative_to": "original_Phase17_run",
        "cross_magnification_image_pairing": False, "new_optical_resolution_claim": False,
        "physical_MPP_for_HGD": "unknown", "native_magnification_factor": "retained_metadata_for_future_stratified_analysis_only",
        "Normal_generation": "blocked_until_explicit_source_split_grouping_and_local_resolution_protocol_approval",
        "four_class_dataset_validated": False, "augmentation": False}
    multiscale["configuration_fingerprint"] = canonical_hash(multiscale)
    write_json(run/"multiscale_config.json", multiscale)
    write_csv(run/"source_image_manifest.csv", registry)
    globals_out, locals_out, pairs, qc, errors, stats = generate_assigned_views(run, paths, specs, registry, by_source, pg_hashes)
    try:
        verify_pairs(registry, globals_out, locals_out, pairs)
        require(Counter(r["split"] for r in globals_out) == Counter(EXPECTED_SOURCES), "Global population incomplete")
        require(Counter(r["split"] for r in locals_out) == Counter(EXPECTED_LOCALS), "Local population incomplete")
    except Exception as error:
        errors.append({"source_image_id": "", "relative_path": "", "error": f"Manifest QC: {error}"})
    _, visual_errors = contact_sheets(run, paths, registry, globals_out, locals_out)
    errors.extend(visual_errors)
    for path, expected in fingerprints.items():
        if sha_file(path) != expected:
            errors.append({"source_image_id": "", "relative_path": path, "error": "Prior artifact changed"})
    for source in registry:
        if source["phase21_status"] == "eligible_fixed_split_grade":
            path = child(paths["dataset"], source["relative_path"])
            now = path.stat()
            if sha_file(path) != source["sha256"] or stats.get(source["relative_path"]) != (now.st_size, now.st_mtime_ns):
                errors.append({"source_image_id": source["source_image_id"], "relative_path": source["relative_path"],
                               "error": "Original hash/metadata differs at final integrity check"})
    blocked = [r for r in registry if r["phase21_status"] != "eligible_fixed_split_grade"]
    for source in blocked:
        qc.append({**linkage(source), "technical_qc": "not_generated_due_to_scientific_or_split_block",
                   "global_views": 0, "local_views_verified_and_reused": 0, "paired_rows": 0,
                   "review_flags": source["phase21_status"], "clinical_or_four_class_approval": False})
    write_csv(run/"global_view_manifest.csv", globals_out, list(globals_out[0]) if globals_out else VIEW_FIELDS)
    write_csv(run/"local_view_manifest.csv", locals_out, list(locals_out[0]) if locals_out else VIEW_FIELDS)
    write_csv(run/"paired_view_manifest.csv", pairs, list(pairs[0]) if pairs else VIEW_FIELDS)
    write_csv(run/"preprocessing_qc_report.csv", qc)
    write_csv(run/"errors.csv", errors, ["source_image_id", "relative_path", "error"])
    grouped = defaultdict(list)
    for r in registry:
        grouped[(r["source_dataset"], r["class_label"], r.get("magnification", "unknown"), r.get("split", ""), r["phase21_status"])].append(r)
    global_counts = Counter(r["source_image_id"] for r in globals_out)
    local_counts = Counter(r["source_image_id"] for r in locals_out)
    summary = [{**dict(zip(["source_dataset", "class_label", "magnification", "split", "source_status"], key)),
                "source_image_records": len(rows), "global_views": sum(global_counts[r["source_image_id"]] for r in rows),
                "verified_reused_local_views": sum(local_counts[r["source_image_id"]] for r in rows),
                "physical_scale_or_patient_independence_verified": False}
               for key, rows in sorted(grouped.items())]
    write_csv(run/"source_magnification_summary.csv", summary)
    status = {"phase": 21, "version": VERSION,
        "status": "technical_failure" if errors else "assigned_grade_scope_complete_with_Normal_scientific_blocks",
        "global_views_generated": len(globals_out), "local_views_verified_reused": len(locals_out),
        "paired_rows": len(pairs), "new_local_crop_files_generated": 0,
        "global_counts_per_split": dict(Counter(r["split"] for r in globals_out)),
        "local_counts_per_split": dict(Counter(r["split"] for r in locals_out)),
        "registered_records": len(registry), "records_not_generated": len(blocked),
        "non_generation_reasons": dict(Counter(r["phase21_status"] for r in blocked)), "error_count": len(errors),
        "stain_normalization_applied": False, "harmonization_improvement_measured": False,
        "genuine_new_optical_resolution_or_registered_multimagnification_claim": False,
        "physical_detail_adequacy": "unverified; native_digital_local_pixels_preserved_only",
        "clinical_detail_review": "pending_researcher_review_of_contact_sheets",
        "four_class_dataset_validated": False, "Normal_split_approved": False,
        "models_loaded": False, "features_extracted": False, "augmentation": False,
        "classifiers_trained": False, "new_split_created": False, "COMPLETE_written": False,
        "execution_boundary": "Normal views and normalization approval remain blocked; no subsequent phase",
        "output_directory": str(run), "finished_utc": datetime.now(timezone.utc).isoformat()}
    write_json(run/"execution_status.json", status)
    report = f"""# Phase 21 source harmonization and multiscale report

Status: {status['status']}. Technical errors: {len(errors)}.
Generated full-field global RGB views: {len(globals_out)}.
Existing native Phase 17 local views verified and referenced: {len(locals_out)}.
Same-original paired rows: {len(pairs)}. New local files generated: 0.
Global split counts: {status['global_counts_per_split']}.
Local split counts: {status['local_counts_per_split']}.

## Implemented and checked
Explicit pinned runs, original byte identity, fixed labels/IDs, split membership,
decoded dimensions/modes and per-model saved preprocessing specifications are checked.
RGB/L/opaque-RGBA/opaque-palette conversions follow the documented existing policy;
unsupported modes or transparency fail rather than being silently transformed.
EXIF orientation is recorded and not transposed. ICC transforms, augmentation,
stain normalization and learned preprocessing are not applied.

Global views use white square padding followed by the saved UNI2-h interpolation
to its saved input dimensions. No source pixel field is cropped or stretched,
and small sources are padded without digital enlargement. Downsampling necessarily
reduces fine sampling; full-field geometry is not perfect biological-detail retention.
These are RGB view files, not normalized official evaluation tensors. Saved crop
and normalization settings must be reviewed before any later model phase; a second
silent crop/resize would invalidate the full-field claim. No exact timm-transform
equivalence is asserted for the new geometry.

Every approved local keep_all window is retained from immutable Phase 17 files.
Their PNG and RGB hashes, coordinates, split and native pixels/white padding are
verified against the SAME original. One global view pairs with a complete local
bag; no arbitrary central-window selection or cross-image/magnification pairing
is substituted. Reused local file paths refer to the explicit Phase 17 run.

## Investigated, not approved or executed
Stain normalization is optional and disabled. Existing source-audit evidence does
not establish an appropriate training-only reference or preservation of nuclear
and tissue information after normalization. No original/normalized comparison
was executed, so no reference, parameters or normalization approval are invented.
The configuration records null reference/parameters and exact fingerprints.
Consistent decoding/geometry is implemented; improved stain consistency, removal
of source bias, feature quality or classification performance is not demonstrated.

## Scientific limits and affected operations stopped
HGD native magnifications 4x/10x/20x/40x remain separate recorded strata; unknown
or ambiguous values remain flagged. Physical MPP and verified spatial registration
are unavailable. Local views preserve native digital pixels relative to a smaller
global rendering, but do not create optical resolution or prove clinical nuclear
detail adequacy. No image from one magnification is paired with another original.

The 8 HGD Normal records are retained for provenance/identity review without a
new split. The external 740 conditional NORM candidates and 1 quality hold remain
source identified and unassigned. No global/local pairs are generated for them.
The external originals are already native 224x224: a second 224 crop or enlargement
would not establish a genuine additional scale. A larger native source field and
an explicitly approved grouping/split protocol are needed before that operation.
Mixed records are excluded from pure Normal, not relabeled. Prior quality holds
and all source identities are retained in source_image_manifest.csv.

## Review and completion boundary
Training examples cover every available grade/magnification stratum in
multiscale_visual_review/. Normal provenance examples show their originals with
explicit BLOCKED global/local placeholders; these are not fabricated pairs.
The external prior audit contact sheet is reused as a clearly labeled report
artifact. Clinical decisions remain blank. All newly generated views have
technical replay/readback checks; local views retain exact native pixels.

COMPLETE.json is intentionally absent while requested Normal view operations
remain blocked. Optional stain normalization is disabled, not a prerequisite
for the RGB baseline. Optical/clinical claims are withheld separately.
execution_status.json distinguishes technical grade-scope success from blocked
scientific operations. No four-class validation, optical-resolution improvement,
clinical adequacy or improved visual consistency is claimed.

No weights, embeddings, Cross-Attention, MLP, performance evaluation or later
phase is implemented or executed. STOP after Phase 21 outputs and reports.
"""
    with (run/"source_harmonization_report.md").open("x", encoding="utf-8") as stream:
        stream.write(report)
    hashes = {p.relative_to(run).as_posix(): sha_file(p) for p in sorted(run.rglob("*")) if p.is_file()}
    write_json(run/"output_hashes.json", hashes)
    print(json.dumps(status, indent=2), flush=True)
    if errors:
        raise RuntimeError(f"Phase 21 technical QC failed; inspect {run/'errors.csv'}. No COMPLETE.json.")
    print("STOP: assigned grade views complete; unassigned Normal operations and scientific approval remain blocked.", flush=True)
    return run
