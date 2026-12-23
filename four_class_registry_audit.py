"""Four-class expansion A1: Colab-only Normal audit and provisional registry.

No splitting, patches, encoders, classification or automatic label approval.
Only synthetic helpers are exercised locally by the accompanying unit tests.
"""
import csv
import hashlib
import io
import json
import os
import platform
import re
import warnings
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import numpy as np
import PIL
from PIL import Image, ImageOps, ImageFile

VERSION = "1.0"
NORMAL_FOLDER = "Normal_Colon"
MIXED_FOLDER = "Mixed_Normal_Tumoral_Colon"
MAG_RE = re.compile(r"(?<![A-Za-z0-9.])(?:(4|10|20|40)\s*[x×]|[x×]\s*(4|10|20|40))(?![A-Za-z0-9])", re.I)
IDENTITY_COLUMNS = ["relative_path", "verified_label", "verified_sample_id",
                    "verified_patient_id", "identifier_namespace", "verification_status", "source_reference"]
ImageFile.LOAD_TRUNCATED_IMAGES = False


def require(value, message):
    if not value:
        raise ValueError(message)


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def digest_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    with Path(path).open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        return list(reader), list(reader.fieldnames or [])


def write_csv(path, rows, fields=None):
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row)) or ["status"]
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def checked_relative(relative):
    require(relative and not PurePosixPath(relative).is_absolute() and ":" not in relative
            and "\\" not in relative and all(x not in {"", ".", ".."} for x in relative.split("/")),
            f"Unsafe path: {relative!r}")
    return PurePosixPath(relative)


def child(root, relative):
    path = Path(root).joinpath(*checked_relative(relative).parts).resolve()
    require(Path(root).resolve() in path.parents, f"Path escapes root: {relative}")
    return path


def assert_colab_drive(project):
    try:
        import google.colab  # noqa: F401; never mount or authenticate implicitly.
    except ImportError:
        raise RuntimeError("Real-data A1 execution is restricted to Google Colab with Drive mounted.") from None
    mount = Path("/content/drive/MyDrive").resolve()
    require(mount.is_dir() and mount in Path(project).resolve().parents,
            "Mount Drive in section 1 and use a project under /content/drive/MyDrive.")


def name_evidence(relative):
    inside = PurePosixPath(*checked_relative(relative).parts[1:])
    tokens = sorted({(m.group(1) or m.group(2)) + "x" for m in MAG_RE.finditer(str(inside))},
                    key=lambda x: int(x[:-1]))
    components = [MAG_RE.sub("", p).strip(" _-.()[]") for p in inside.parent.parts]
    stem = MAG_RE.sub("", inside.stem).strip(" _-.()[]")
    return {"magnification": tokens[0] if len(tokens) == 1 else "ambiguous" if tokens else "unknown",
            "candidate_key": "/".join([p for p in components if p] + ([stem] if stem else []))}


def class_definitions(previous):
    definitions = {(r["class_folder"], r["grade_label"], r["class_id"]) for r in previous}
    require(len(definitions) == 3 and all(len({d[i] for d in definitions}) == 3 for i in range(3)),
            "Prior class mapping is not one-to-one across three tumor grades")
    ids = [int(d[2]) for d in definitions]
    require(all(str(int(d[2])) == d[2] for d in definitions), "Saved IDs must remain exact integers")
    require(NORMAL_FOLDER not in {d[0] for d in definitions}
            and MIXED_FOLDER not in {d[0] for d in definitions}, "Unexpected prior primary classes")
    mapping = {folder: {"label": label, "class_id": value, "label_basis": "unchanged_fixed_three_class_registry"}
               for folder, label, value in sorted(definitions)}
    mapping[NORMAL_FOLDER] = {"label": "Normal", "class_id": str(max(ids)+1),
                              "label_basis": "explicit_folder_name; confirmation_pending"}
    return mapping


def verified_evidence(path, known_paths):
    if path is None:
        return {}, []
    rows, fields = read_csv(path)
    require(set(IDENTITY_COLUMNS) <= set(fields), "Verified metadata schema incomplete")
    require(len({r["relative_path"] for r in rows}) == len(rows), "Duplicate verified metadata paths")
    sample_patients = defaultdict(set)
    for row in rows:
        require(row["relative_path"] in known_paths, "Verified metadata contains unknown source")
        require(row["verification_status"] == "verified" and row["source_reference"].strip(),
                "Every supplied evidence row needs verified status and a source reference")
        has_id = row["verified_sample_id"] or row["verified_patient_id"]
        require(not has_id or row["identifier_namespace"].strip(), "Scoped ID namespace is required")
        if row["verified_sample_id"] and row["verified_patient_id"]:
            sample_patients[(row["identifier_namespace"], row["verified_sample_id"])].add(row["verified_patient_id"])
    conflicts = [{"identifier_namespace": scope, "verified_sample_id": sample,
                  "patients": ";".join(sorted(patients))}
                 for (scope, sample), patients in sample_patients.items() if len(patients) > 1]
    return {r["relative_path"]: r for r in rows}, conflicts


def decoded_rgb(image):
    require(getattr(image, "n_frames", 1) == 1, "Multi-frame source requires human policy review")
    image.load()
    if image.mode == "RGB":
        return image.copy(), "RGB_unchanged"
    if image.mode == "L":
        return image.convert("RGB"), "L_replicated_for_fingerprint_only"
    if image.mode == "RGBA" and image.getchannel("A").getextrema() == (255, 255):
        return image.convert("RGB"), "opaque_RGBA_for_fingerprint_only"
    if image.mode == "P" and "transparency" not in image.info:
        return image.convert("RGB"), "opaque_palette_for_fingerprint_only"
    raise ValueError(f"Unsupported color/alpha mode requires review: {image.mode}")


def difference_hash(image):
    gray = np.asarray(ImageOps.grayscale(image).resize((9, 8), Image.Resampling.LANCZOS))
    bits = (gray[:, 1:] > gray[:, :-1]).ravel()
    return int.from_bytes(np.packbits(bits).tobytes(), "big")


def compact_view(image):
    return {"dhash": difference_hash(image),
            "thumbnail": np.asarray(image.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.uint8)}


def normal_views(rgb):
    # Audit comparisons only: no original is written or transformed for training.
    operations = [None, Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_180,
                  Image.Transpose.ROTATE_270, Image.Transpose.FLIP_LEFT_RIGHT,
                  Image.Transpose.FLIP_TOP_BOTTOM, Image.Transpose.TRANSPOSE, Image.Transpose.TRANSVERSE]
    return [compact_view(rgb if op is None else rgb.transpose(op)) for op in operations]


def inspect_source(path, prior, normal=False):
    before = path.stat()
    data = path.read_bytes()
    result = {"sha256": digest_bytes(data), "actual_size_bytes": len(data),
              "actual_mtime_ns": before.st_mtime_ns, "technical_status": "needs_review",
              "source_matches_saved_hash": bool(prior.get("sha256")) and digest_bytes(data) == prior["sha256"],
              "error": "", "quality_flags": "", "pixel_sha256": "", "width": None, "height": None,
              "format": "", "mode": "", "frames": None, "decode_warnings": ""}
    view, variants = None, None
    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            with Image.open(io.BytesIO(data)) as image:
                result.update(width=image.width, height=image.height, format=image.format,
                              mode=image.mode, frames=getattr(image, "n_frames", 1),
                              exif_orientation=str(image.getexif().get(274, "")))
                rgb, action = decoded_rgb(image)
                result["fingerprint_color_action"] = action
                result["pixel_sha256"] = digest_bytes(
                    f"RGB|{rgb.width}|{rgb.height}|".encode() + rgb.tobytes())
                view = compact_view(rgb)
                variants = normal_views(rgb) if normal else None
                if normal:
                    gray = np.asarray(ImageOps.grayscale(rgb.resize((128, 128))), dtype=np.float32) / 255
                    laplace = (gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2]
                               + gray[1:-1, 2:] - 4 * gray[1:-1, 1:-1])
                    result.update(gray_std=float(gray.std()), laplacian_variance=float(laplace.var()),
                                  dark_fraction=float((gray < 0.05).mean()), pale_fraction=float((gray > 0.95).mean()))
                    flags = []
                    if float(gray.std()) < 0.01:
                        flags.append("low_contrast_review_only")
                    if min(rgb.size) < 224:
                        flags.append("would_require_approved_white_padding")
                    result["quality_flags"] = ";".join(flags)
            result["decode_warnings"] = ";".join(str(w.message) for w in caught)
            result["technical_status"] = "decoded_single_frame_supported_mode"
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            f"Source changed during read-only inspection: {path}")
    return result, view, variants


def normal_pair_audit(records, views, transformed, hamming_limit=8, rmse_limit=0.10):
    """Only new Normal-vs-Normal and Normal-vs-other comparisons; no diagnosis."""
    by_path = {r["relative_path"]: r for r in records}
    exact, near = [], []
    comparisons = 0
    for left in sorted(transformed):
        for right in sorted(views):
            if left == right or (right in transformed and right < left):
                continue
            a, b = by_path[left], by_path[right]
            comparisons += 1
            same_bytes = a["sha256"] == b["sha256"]
            same_pixels = bool(a.get("pixel_sha256")) and a["pixel_sha256"] == b.get("pixel_sha256")
            scores = []
            for orientation, v in enumerate(transformed[left]):
                hamming = (v["dhash"] ^ views[right]["dhash"]).bit_count()
                delta = (v["thumbnail"].astype(np.float32) - views[right]["thumbnail"].astype(np.float32)) / 255
                rmse = float(np.sqrt(np.mean(delta * delta)))
                scores.append((rmse, hamming, orientation))
            rmse, hamming, orientation = min(scores)
            shared = {"left_path": left, "right_path": right,
                      "left_class_folder": a["class_folder"], "right_class_folder": b["class_folder"],
                      "cross_folder": a["class_folder"] != b["class_folder"],
                      "dhash_hamming": hamming, "rgb_thumbnail_rmse": rmse,
                      "normal_audit_orientation": orientation,
                      "review_decision": "", "source_reference": ""}
            if same_bytes or same_pixels:
                exact.append({**shared, "evidence": "exact_bytes" if same_bytes else "exact_decoded_RGB"})
            elif any(h <= hamming_limit and e <= rmse_limit for e, h, _ in scores):
                # Scores are a screening rule, not proof of the same specimen.
                rmse, hamming, orientation = min(s for s in scores
                                                if s[1] <= hamming_limit and s[0] <= rmse_limit)
                near.append({**shared, "dhash_hamming": hamming, "rgb_thumbnail_rmse": rmse,
                             "normal_audit_orientation": orientation,
                             "evidence": "unverified_near_duplicate_candidate"})
    return exact, near, comparisons


def conservative_groups(records, pair_edges=()):
    rows = sorted(records, key=lambda r: r["relative_path"])
    parent = list(range(len(rows)))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    def union(a, b):
        a, b = find(a), find(b)
        if a != b:
            parent[max(a, b)] = min(a, b)
    owners, indices = {}, {r["relative_path"]: i for i, r in enumerate(rows)}
    for i, row in enumerate(rows):
        tokens = []
        for field in ("sha256", "pixel_sha256"):
            if row.get(field):
                tokens.append((field, row[field]))
        for field in ("verified_sample_id", "verified_patient_id"):
            if row.get(field):
                tokens.append((field, row["identifier_namespace"], row[field]))
        if row.get("candidate_key"):
            tokens.append(("unverified_filename_guard", row["class_folder"], row["candidate_key"]))
        for token in tokens:
            if token in owners:
                union(i, owners[token])
            else:
                owners[token] = i
    for left, right in pair_edges:
        if left in indices and right in indices:
            union(indices[left], indices[right])
    members = defaultdict(list)
    for i, row in enumerate(rows):
        members[find(i)].append(row["relative_path"])
    identifiers = {key: "guard_" + digest_bytes(json.dumps(sorted(paths)).encode())[:24]
                   for key, paths in members.items()}
    return {row["relative_path"]: identifiers[find(i)] for i, row in enumerate(rows)}


def eligibility(record, evidence, unresolved_pairs, cross_label_exact):
    reasons = []
    if not record["in_four_class_scope"]:
        reasons.append("outside_four_class_scope_mixed_or_unregistered")
    if record.get("technical_status") != "decoded_single_frame_supported_mode":
        reasons.append("technical_integrity_or_mode_requires_review")
    if not record.get("source_matches_saved_hash"):
        reasons.append("new_or_changed_source_against_saved_audit")
    if record["relative_path"] in cross_label_exact:
        reasons.append("conflicting_cross_folder_exact_duplicate")
    if record["relative_path"] in unresolved_pairs:
        reasons.append("near_duplicate_candidate_requires_human_review")
    if record.get("identity_conflict"):
        reasons.append("verified_sample_maps_to_multiple_patients")
    verified_label = evidence.get("verified_label", "")
    if verified_label and verified_label != record["class_label"]:
        reasons.append("authoritative_label_conflicts_with_folder_or_saved_registry")
    if record["class_folder"] == NORMAL_FOLDER and verified_label != "Normal":
        reasons.append("normal_label_and_tissue_purity_confirmation_pending")
    if not (evidence.get("verified_sample_id") or evidence.get("verified_patient_id")):
        reasons.append("authoritative_specimen_or_patient_identity_unavailable")
    technical = (record["in_four_class_scope"] and record.get("source_matches_saved_hash")
                 and record.get("technical_status") == "decoded_single_frame_supported_mode"
                 and record["relative_path"] not in cross_label_exact)
    return {"technically_eligible": bool(technical), "eligible_for_new_split": not reasons,
            "eligibility_reasons": ";".join(reasons),
            "label_confirmation": "outside_four_class_scope" if not record["in_four_class_scope"]
            else "verified_external_evidence" if verified_label == record["class_label"]
            else "retained_prior_grade_label" if record["class_folder"] != NORMAL_FOLDER
            else "folder_label_pending_human_confirmation"}


def group_feasibility(registry):
    output = []
    for folder in sorted({r["class_folder"] for r in registry}):
        members = [r for r in registry if r["class_folder"] == folder]
        groups = {r["conservative_leakage_group"] for r in members if r["technically_eligible"]}
        output.append({"class_folder": folder, "images": len(members),
                       "technically_eligible_images": sum(r["technically_eligible"] for r in members),
                       "eligible_for_new_split": sum(r["eligible_for_new_split"] for r in members),
                       "conservative_groups": len(groups), "required_partition_count": 3,
                       "three_partition_representation_possible_under_guard": len(groups) >= 3,
                       "groups_are_verified_patients": False})
    return output


def load_saved_context(project, verified_path=None):
    results = project / "Results"
    split = results / "Dataset_Splits/run_4c32abb959757b67"
    audit = results / "Dataset_Audit"
    preprocess = results / "Preprocessing/v1.1_20261223T155112310981Z"
    review = results / "Patch_Policy_Review/review_v1.0_20261223T175037484602Z"
    phase17 = results / "Patch_Generation/patches_v1.0_20261223T185220741645Z"
    inputs = {}
    def pin(path, expected=None):
        require(path.is_file(), f"Missing prior artifact: {path}")
        actual = digest_file(path)
        require(expected is None or actual == expected, f"Prior artifact changed: {path}")
        inputs[str(path)] = actual
    review_hashes = read_json(review / "output_hashes.json")
    pin(review / "output_hashes.json")
    pin(review / "integrity_report.json", review_hashes["integrity_report.json"])
    rv = read_json(review / "integrity_report.json")
    require(rv["computational_review_complete"], "Prior Phase 16 review not complete")
    for folder, name in ((split, "COMPLETE.json"), (preprocess, "COMPLETE.json"),
                         (preprocess, "preprocessing_config.json"), (preprocess, "model_specs.json")):
        pin(folder / name, rv["input_fingerprints_sha256"].get(str(folder / name)))
        require(str(folder / name) in rv["input_fingerprints_sha256"], "Prior artifact is not pinned by review")
    split_complete = read_json(split / "COMPLETE.json")
    for name in ("split_manifest.csv", "excluded_images.csv", "split_config.json", "source_audit_report.md"):
        pin(split / name, split_complete["files_sha256"][name])
    cfg = read_json(split / "split_config.json")
    for name, value in cfg["audit_report_sha256"].items():
        pin(child(audit, name), value)
    baseline, _ = read_csv(audit / "dataset_manifest.csv")
    previous, _ = read_csv(split / "split_manifest.csv")
    require(len({r["relative_path"] for r in baseline}) == len(baseline), "Prior registry paths repeat")
    require(len(previous) == 1899, "Expected fixed three-class source population changed")
    mapping = class_definitions(previous)
    require(NORMAL_FOLDER in {r["class_folder"] for r in baseline},
            "Normal folder is not established by prior audit; no heuristic folder relabeling")
    pp_complete = read_json(preprocess / "COMPLETE.json")
    for name in ("preprocessing_config.json", "model_specs.json", "uni2_h_official_config.json", "virchow2_official_config.json"):
        pin(preprocess / name, pp_complete["files_sha256"][name])
    specs = read_json(preprocess / "model_specs.json")
    for slug, expected in (("uni2_h", "MahmoodLab/UNI2-h"), ("virchow2", "paige-ai/Virchow2")):
        require(specs[slug]["repo_id"] == expected and re.fullmatch(r"[0-9a-f]{40}", specs[slug]["revision"]),
                "Unexpected saved encoder provenance")
    pin(phase17 / "COMPLETE.json")
    pg = read_json(phase17 / "COMPLETE.json")
    pin(phase17 / "qc_report.json", pg["qc_report_sha256"])
    pin(phase17 / "approved_policy.json", pg["policy_sha256"])
    require(read_json(phase17 / "qc_report.json")["status"] == "complete", "Prior patch QC not complete")
    dataset = Path(read_json(preprocess / "preprocessing_config.json")["dataset_path"])
    require(dataset.is_dir(), "Saved original dataset is unavailable on Drive")
    if verified_path is not None:
        pin(Path(verified_path))
    return dataset, baseline, previous, mapping, specs, inputs


def run_registry_audit(project, verified_metadata=None, hamming_limit=8, rmse_limit=0.10):
    project = Path(project)
    assert_colab_drive(project)
    require(0 <= hamming_limit <= 64 and 0 <= rmse_limit <= 1, "Invalid near-duplicate screening settings")
    dataset, baseline, previous, mapping, specs, inputs = load_saved_context(project, verified_metadata)
    output_root = project / "Results/Four_Class_Expansion"
    require(dataset.resolve() not in output_root.resolve().parents and dataset.resolve() != output_root.resolve(),
            "New reports must be outside the dataset")
    run = output_root / ("registry_audit_v" + VERSION + "_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    run.mkdir(parents=True, exist_ok=False)
    by_path = {r["relative_path"]: r for r in baseline}
    previous_by_path = {r["relative_path"]: r for r in previous}
    known_folders = sorted({r["class_folder"] for r in baseline})
    present, symlinks = set(), []
    for folder in known_folders:
        root = child(dataset, folder)
        require(root.is_dir() and not root.is_symlink(), f"Missing/linked source class directory: {root}")
        for directory, subdirs, files in os.walk(root, followlinks=False):
            for name in list(subdirs):
                path = Path(directory) / name
                if path.is_symlink():
                    subdirs.remove(name)
                    symlinks.append(path.relative_to(dataset).as_posix())
            for name in files:
                path = Path(directory) / name
                relative = path.relative_to(dataset).as_posix()
                if path.is_symlink():
                    symlinks.append(relative)
                else:
                    present.add(relative)
    outside_folders = sorted(p.name for p in dataset.iterdir() if p.is_dir() and p.name not in known_folders)
    inventory_changes = [{"relative_path": p, "change": "new_unregistered_file"} for p in sorted(present-set(by_path))]
    inventory_changes += [{"relative_path": p, "change": "saved_source_missing"} for p in sorted(set(by_path)-present)]
    evidence, identity_conflicts = verified_evidence(verified_metadata, present) if verified_metadata else ({}, [])
    write_json(run / "configuration.json", {"version": VERSION, "stage": "A1_audit_and_provisional_registry_only",
        "dataset_root": str(dataset), "input_fingerprints_sha256": inputs, "class_definitions": mapping,
        "near_duplicate_rule": {"dhash_bits": 64, "hamming_max": hamming_limit, "rgb_thumbnail": [32, 32],
                                "rmse_max": rmse_limit, "D4_audit_orientations": 8,
                                "candidate_only": True, "scope": "Normal vs Normal and every other registered image"},
        "seed_reserved_for_future_split": 2026, "target_ratios_for_future_split": [0.70, 0.15, 0.15],
        "software": {"python": platform.python_version(), "Pillow": PIL.__version__, "numpy": np.__version__}})
    records, views, transformed, errors = [], {}, {}, []
    stats = {}
    for index, relative in enumerate(sorted(present | set(by_path)), 1):
        prior = by_path.get(relative, {})
        folder = checked_relative(relative).parts[0]
        definition = mapping.get(folder, {"label": "", "class_id": "", "label_basis": "outside_four_class_scope"})
        record = {**prior, "relative_path": relative, "class_folder": folder,
                  "saved_audit_sha256": prior.get("sha256", ""),
                  "original_audit_grade_label": prior.get("grade_label", ""),
                  "class_label": definition["label"], "class_id": definition["class_id"],
                  "label_basis": definition["label_basis"], "in_four_class_scope": folder in mapping,
                  "previous_three_class_split": previous_by_path.get(relative, {}).get("split", ""),
                  "previous_verified_patient_id": previous_by_path.get(relative, {}).get("verified_patient_id", ""),
                  "previous_verified_sample_id": previous_by_path.get(relative, {}).get("verified_sample_id", ""),
                  "new_split": "", "source_matches_saved_hash": False,
                  "technical_status": "missing", "pixel_sha256": ""}
        # Reuse saved magnification and candidate keys, never infer patient IDs.
        if not prior:
            record.update(name_evidence(relative))
        supplied = evidence.get(relative, {})
        for field in ("verified_sample_id", "verified_patient_id", "identifier_namespace", "source_reference"):
            record[field] = supplied.get(field, "")
        record["identity_conflict"] = any(
            c["identifier_namespace"] == record["identifier_namespace"]
            and c["verified_sample_id"] == record["verified_sample_id"] for c in identity_conflicts)
        try:
            path = child(dataset, relative)
            current, view, variants = inspect_source(path, prior, folder == NORMAL_FOLDER)
            record.update(current)
            stats[relative] = (path.stat().st_size, path.stat().st_mtime_ns)
            if view is not None:
                views[relative] = view
            if variants is not None:
                transformed[relative] = variants
            if current["error"]:
                errors.append({"relative_path": relative, "error": current["error"]})
        except Exception as error:
            record.update(error=f"{type(error).__name__}: {error}")
            errors.append({"relative_path": relative, "error": record["error"]})
        records.append(record)
        if index % 100 == 0:
            print(f"A1 audit: {index}/{len(present | set(by_path))} sources; no split or patches created", flush=True)
    exact, near, comparisons = normal_pair_audit(records, views, transformed, hamming_limit, rmse_limit)
    # Also retain all prior exact-copy groups, including tumor-only duplicates.
    cross_exact = set()
    for hash_field in ("sha256", "pixel_sha256"):
        exact_classes = defaultdict(set)
        for row in records:
            if row.get(hash_field):
                exact_classes[row[hash_field]].add(row["class_folder"])
        cross_exact.update(r["relative_path"] for r in records
                           if r.get(hash_field) and len(exact_classes[r[hash_field]]) > 1)
    cross_exact.update(p[key] for p in exact if p["cross_folder"] for key in ("left_path", "right_path"))
    pending_pairs = {p[key] for p in near for key in ("left_path", "right_path")}
    for r in records:
        r.update(eligibility(r, evidence.get(r["relative_path"], {}), pending_pairs, cross_exact))
    in_scope = [r for r in records if r["in_four_class_scope"]]
    groups = conservative_groups(in_scope, [(p["left_path"], p["right_path"]) for p in exact + near])
    for r in in_scope:
        r["conservative_leakage_group"] = groups[r["relative_path"]]
    feasibility = group_feasibility(in_scope)
    previous_partitions = defaultdict(set)
    for r in in_scope:
        if r["previous_three_class_split"]:
            previous_partitions[r["conservative_leakage_group"]].add(r["previous_three_class_split"])
    previous_overlap = [{"conservative_leakage_group": group, "previous_splits": ";".join(sorted(parts)),
                         "interpretation": "potential_overlap_under_new_guard_not_verified_specimen_identity"}
                        for group, parts in sorted(previous_partitions.items()) if len(parts) > 1]
    blockers = []
    if errors:
        blockers.append("Image integrity/mode failures require review")
    if inventory_changes or symlinks:
        blockers.append("Inventory changes or skipped symlinks require reconciliation")
    if identity_conflicts:
        blockers.append("Verified sample identifiers map to conflicting patients")
    if near or cross_exact:
        blockers.append("Duplicate or near-duplicate label/provenance review is unresolved")
    if previous_overlap:
        blockers.append("New conservative guard links previously separate partitions; investigate provenance without altering the old split")
    if any(not r["eligible_for_new_split"] for r in in_scope):
        blockers.append("Label/provenance/identity approvals remain incomplete; no image is silently dropped")
    if any(not r["three_partition_representation_possible_under_guard"] for r in feasibility):
        blockers.append("A class has fewer than three conservative leakage groups; do not break groups to force proportions")
    changed = []
    for relative, before in stats.items():
        now = child(dataset, relative).stat()
        if before != (now.st_size, now.st_mtime_ns):
            changed.append(relative)
    for path, expected in inputs.items():
        if digest_file(path) != expected:
            changed.append(path)
    if changed:
        blockers.append("Source/artifact metadata changed during audit")
    class_counts = []
    for folder, definition in mapping.items():
        rows = [r for r in in_scope if r["class_folder"] == folder]
        class_counts.append({"class_folder": folder, "class_label": definition["label"],
            "class_id": definition["class_id"], "registered_sources": len(rows),
            "present_sources": sum(r["relative_path"] in present for r in rows),
            "technical_candidates": sum(r["technically_eligible"] for r in rows),
            "eligible_for_new_split": sum(r["eligible_for_new_split"] for r in rows)})
    summary = {"stage": "A1", "audit_execution_complete": not errors and not changed,
        "registry_status": "provisional_pending_review" if blockers else "validated_ready_for_separate_split_stage",
        "normal_images_present": sum(r["class_folder"] == NORMAL_FOLDER and r["relative_path"] in present for r in records),
        "class_counts": class_counts, "normal_related_pair_comparisons": comparisons,
        "normal_related_exact_duplicate_pairs": len(exact), "near_duplicate_candidates": len(near),
        "identity_conflicts": identity_conflicts, "errors": len(errors), "blockers": blockers,
        "potential_previous_split_overlaps_under_new_guard": len(previous_overlap),
        "split_created": False, "patches_generated": False, "feature_extraction": False,
        "classifiers_trained": False, "patient_independence_established": False,
        "preprocessing_reassessment": "deferred_until_new_four_class_split_is_validated",
        "patch_policy": "approved_224_224_keep_all_retained; no new comparisons or changes",
        "unregistered_top_level_directories_not_automatically_classified": outside_folders,
        "changed_sources_or_artifacts": changed, "output_directory": str(run),
        "finished_utc": datetime.now(timezone.utc).isoformat()}
    write_csv(run / "inventory.csv", records)
    write_csv(run / "four_class_registry.csv", in_scope)
    write_csv(run / "class_distribution.csv", class_counts)
    mag_counts = Counter((r["class_folder"], r.get("magnification", "unknown")) for r in in_scope)
    write_csv(run / "magnification_distribution.csv", [{"class_folder": c, "magnification": m, "images": n}
              for (c, m), n in sorted(mag_counts.items())], ["class_folder", "magnification", "images"])
    write_csv(run / "image_integrity.csv", [{k: r.get(k, "") for k in
        ("relative_path", "sha256", "saved_audit_sha256", "source_matches_saved_hash", "technical_status", "width", "height",
         "format", "mode", "frames", "actual_size_bytes", "actual_mtime_ns", "gray_std",
         "laplacian_variance", "dark_fraction", "pale_fraction", "quality_flags", "error")}
        for r in records])
    pair_fields = ["left_path", "right_path", "left_class_folder", "right_class_folder", "cross_folder",
                   "dhash_hamming", "rgb_thumbnail_rmse", "normal_audit_orientation", "review_decision", "source_reference", "evidence"]
    write_csv(run / "exact_normal_overlap.csv", exact, pair_fields)
    write_csv(run / "near_duplicate_candidates.csv", near, pair_fields)
    duplicate_members = Counter(r.get("sha256", "") for r in records if r.get("sha256"))
    write_csv(run / "exact_duplicate_members.csv", [{"relative_path": r["relative_path"], "sha256": r["sha256"],
              "class_folder": r["class_folder"], "group_size": duplicate_members[r["sha256"]]}
              for r in records if r.get("sha256") and duplicate_members[r["sha256"]] > 1],
              ["relative_path", "sha256", "class_folder", "group_size"])
    write_csv(run / "label_consistency.csv", [{k: r.get(k, "") for k in
        ("relative_path", "original_audit_grade_label", "class_label", "class_id", "label_basis", "label_confirmation",
         "eligibility_reasons")} for r in records])
    write_csv(run / "source_provenance.csv", [{k: r.get(k, "") for k in
        ("relative_path", "sha256", "saved_audit_sha256", "candidate_key", "identifier_hints", "verified_patient_id", "verified_sample_id",
         "identifier_namespace", "source_reference", "previous_verified_patient_id", "previous_verified_sample_id",
         "previous_three_class_split", "new_split")}
        for r in records])
    write_csv(run / "prior_split_overlap_under_new_guard.csv", previous_overlap,
              ["conservative_leakage_group", "previous_splits", "interpretation"])
    write_csv(run / "exclusions_uncertainties.csv", [{"relative_path": r["relative_path"],
        "eligible_for_new_split": r["eligible_for_new_split"], "reasons": r["eligibility_reasons"]}
        for r in records if not r["eligible_for_new_split"]])
    write_csv(run / "conservative_group_membership.csv", [{"relative_path": r["relative_path"],
        "class_folder": r["class_folder"], "conservative_leakage_group": r["conservative_leakage_group"],
        "candidate_key": r.get("candidate_key", ""), "group_basis": "exact_bytes_RGB_verified_IDs_unverified_filename_guard_and_pending_near_pairs"}
        for r in in_scope])
    write_csv(run / "three_partition_feasibility.csv", feasibility)
    write_csv(run / "verified_metadata_template.csv", [{"relative_path": r["relative_path"],
        **{k: "" for k in IDENTITY_COLUMNS if k != "relative_path"}} for r in in_scope], IDENTITY_COLUMNS)
    write_csv(run / "inventory_changes.csv", inventory_changes, ["relative_path", "change"])
    write_csv(run / "skipped_symlinks.csv", [{"relative_path": p} for p in symlinks], ["relative_path"])
    write_csv(run / "errors.csv", errors, ["relative_path", "error"])
    write_json(run / "saved_preprocessing_review.json", {"status": "source_configurations_verified_only",
        "models": specs, "normal_training_policy_validation": "pending_new_four_class_split",
        "no_input_configuration_changed": True, "no_preprocessing_or_weights_executed": True})
    write_json(run / "source_locations.json", {"dataset_root": str(dataset),
        "normal_folder": NORMAL_FOLDER, "normal_absolute_path": str(dataset / NORMAL_FOLDER),
        "saved_audit_folder_names": known_folders,
        "normal_label_inferred_from_appearance": False})
    write_json(run / "stage_status.json", summary)
    report = "# A1 Normal audit and provisional four-class registry\n\n"
    report += "Actual measured class counts:\n\n| Class | Registered | Present | Technical candidates | Eligible for new split |\n| --- | ---: | ---: | ---: | ---: |\n"
    for row in class_counts:
        report += f"| {row['class_label']} | {row['registered_sources']} | {row['present_sources']} | {row['technical_candidates']} | {row['eligible_for_new_split']} |\n"
    report += "\nConservative group feasibility:\n\n"
    for row in feasibility:
        report += f"- {row['class_folder']}: {row['conservative_groups']} groups; three-partition representation: {row['three_partition_representation_possible_under_guard']}.\n"
    report += f"\nNormal-related comparisons: {comparisons}; exact pairs: {len(exact)}; near candidates: {len(near)}. Errors: {len(errors)}.\n"
    report += "\nBlockers:\n\n" + "\n".join("- " + b for b in blockers or ["No automatic continuation: review this audit before the separate split stage."])
    report += "\n\nFolder labels and filename groups do not establish tissue purity or patient independence. Normal is not automatically approved."
    report += " Mixed remains outside the four-class scope. No file is removed or relabeled. Grade IDs are retained; Normal receives a new reserved ID."
    report += " Technical quality proxies are review flags, not diagnoses or automatic exclusions.\n"
    report += "\nNear-duplicate screening compares only Normal-related pairs with D4 orientations, 64-bit dHash and 32x32 RGB RMSE."
    report += " It can miss cropped/stain-altered or spatially related fields; similarity is not a verified specimen link."
    report += " Crop/registration/biological identity is not inferred. Pending near pairs are guarded together for feasibility only, not approved as matches.\n"
    report += "\nSTOP: no split, preprocessing replay, patch generation, encoder weights, features or classifiers."
    report += " New split and patch counts are not available because those stages have not run."
    report += " AUDIT_COMPLETE.json, when present, certifies this computation only; it is not approval or four-class pipeline completion.\n"
    with (run / "audit_report.md").open("x", encoding="utf-8") as stream:
        stream.write(report)
    hashes = {p.name: digest_file(p) for p in run.iterdir() if p.is_file()}
    write_json(run / "output_hashes.json", hashes)
    if summary["audit_execution_complete"]:
        write_json(run / "AUDIT_COMPLETE.json", {"stage": "A1_audit_only", "registry_status": summary["registry_status"],
            "split_authorized": False, "output_hashes_sha256": digest_file(run / "output_hashes.json")})
    print(report, flush=True)
    print("OUTPUT:", run, flush=True)
    return run
