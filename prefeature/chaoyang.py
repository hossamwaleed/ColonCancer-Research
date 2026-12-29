"""Chaoyang audit adapter, invoked explicitly in Colab; never downloads data.

Official schema: list of objects with root-relative ``name`` and integer ``label``.
Other annotation fields are preserved verbatim, never interpreted as patient IDs.
"""
from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np
from PIL import Image

from .core import Stage, digest, image, load, require, rows, safe, save, sha, table, verify
from .design import grouped_registry

LABELS = {0: "Normal", 1: "Serrated", 2: "Adenocarcinoma", 3: "Adenoma"}
SOURCE = "https://github.com/bupt-ai-cz/HSA-NRL"


def annotations(root: Path) -> tuple[list[dict], dict]:
    """Inspect actual schema; reject implicit labels, traversal and ambiguous paths."""
    records, provenance = [], {}
    for partition in ("train", "test"):
        path = root / (partition + ".json")
        data = load(path)
        require(isinstance(data, list) and data, f"Expected nonempty annotation list: {path}")
        provenance[str(path)] = sha(path)
        for index, entry in enumerate(data):
            require(isinstance(entry, dict) and isinstance(entry.get("name"), str), "Expected annotation object with name")
            require(type(entry.get("label")) is int and entry["label"] in LABELS, "Unknown/noninteger Chaoyang label")
            safe(root, entry["name"])
            require(entry["name"].split("/")[0] == partition, "Annotation name must include its original train/test directory")
            records.append({"name": entry["name"], "label": entry["label"], "original_partition": partition,
                            "annotation_index": index, "annotation_json": json.dumps(entry, sort_keys=True)})
    readme = root / "README.md"
    require(readme.is_file(), "Chaoyang README.md required for annotation provenance review")
    provenance[str(readme)] = sha(readme)
    return records, provenance


def perceptual(rgb: Image.Image) -> tuple[int, np.ndarray]:
    small = np.asarray(rgb.resize((9, 8)).convert("L"))
    bits = (small[:, 1:] > small[:, :-1]).ravel()
    value = sum(int(b) << i for i, b in enumerate(bits))
    thumb = np.asarray(rgb.resize((16, 16)), dtype=np.float32) / 255
    return value, thumb


def audit(cfg: dict) -> Path:
    """Manual preparation stage: all labels inspected, only label 0 integrated.

    Cross-source comparisons reuse verified fixed-grade originals; no old audit is
    overwritten. Near matches are precautionary links requiring expert review.
    """
    from .pipeline import inputs, run_root
    root = Path(cfg["chaoyang_root"])
    ann, fps = annotations(root)
    grades, _, _, grade_fps = inputs(cfg, need_norm=False)
    fps.update(grade_fps)
    metadata = cfg.get("chaoyang_identity_csv")
    mapping = {}
    if metadata:
        fps[str(metadata)] = sha(metadata)
        for m in rows(metadata):
            require(m["relative_path"] not in mapping and m.get("verification_status") == "verified"
                    and m.get("source_reference") and m.get("identity_namespace"), "Invalid or repeated verified identity mapping")
            mapping[m["relative_path"]] = m
    stage = Stage(run_root(cfg), "chaoyang_audit", cfg, fps)
    if stage.done:
        return stage.path
    inventory, errors = [], []
    for a in ann:
        try:
            path = safe(root, a["name"])
            file_hash = sha(path)
            def inspect():
                rgb = image(path, file_hash)
                with Image.open(path) as raw:
                    mode, channels = raw.mode, len(raw.getbands())
                phash, _ = perceptual(rgb)
                return {"relative_path": a["name"], "sha256": file_hash,
                        "rgb_sha256": digest([rgb.size, rgb.tobytes().hex()]),
                        "width": rgb.width, "height": rgb.height, "original_mode": mode,
                        "original_channels": channels, "dhash": phash}
            r = stage.cached({"name": a["name"], "sha": file_hash}, inspect)
            r = {**r, **a, "source_dataset": "Chaoyang", "class_label": LABELS[a["label"]],
                 "source_image_id": "chaoyang_" + digest([a["name"], file_hash])[:24],
                 "original_path": str(path), "split": "", "class_id": "", "magnification": "unknown",
                 "record_role": "conditional_external_candidate_registry_only", "physical_mpp": "unknown",
                 "physical_scale_verified": False, "annotation_source": SOURCE,
                 "annotation_file_sha256": fps[str(root/(a["original_partition"]+".json"))]}
            if a["name"] in mapping:
                m = mapping[a["name"]]
                require(m["source_sha256"] == file_hash, "Identity mapping hash mismatch")
                for field in ("verified_patient_id", "verified_slide_id"):
                    if m.get(field):
                        r[field] = m["identity_namespace"] + ":" + m[field]
                r["identity_source_reference"] = m["source_reference"]
            inventory.append(r)
        except Exception as exc:
            errors.append({"name": a["name"], "error": str(exc)})
    table(stage.path/"errors.csv", errors)
    require(not errors, "Chaoyang audit has unreadable/missing images or invalid mappings; inspect errors.csv")
    require(set(mapping) <= {r["name"] for r in inventory}, "Identity mapping contains unknown images")
    names = Counter(r["name"] for r in inventory)
    table(stage.path/"repeated_annotations.csv", [r for r in inventory if names[r["name"]] > 1])
    conflicts = {name for name in names if len({r["label"] for r in inventory if r["name"] == name}) > 1}
    # Keep one image record, preserving all original annotations in a separate artifact.
    table(stage.path/"annotation_records.csv", inventory)
    unique = list({r["name"]: r for r in inventory}.values())
    all_records = grades + unique
    edges, compact = [], []
    for i, r in enumerate(all_records):
        rgb = image(r["original_path"], r["sha256"])
        ph, thumb = perceptual(rgb)
        r["rgb_sha256"] = digest([rgb.size, rgb.tobytes().hex()])
        for other, oph, ot in compact:
            # Native dimensions retained; this is only a conservative visual screen.
            distance = (ph ^ oph).bit_count()
            exact = r["sha256"] == other["sha256"] or r["rgb_sha256"] == other["rgb_sha256"]
            if not exact and distance > cfg.get("chaoyang_near_hamming", 8):
                continue
            rmse = float(np.sqrt(np.mean((thumb-ot)**2)))
            if exact or rmse <= cfg.get("chaoyang_near_rmse", .08):
                edges.append({"left": other["source_image_id"], "right": r["source_image_id"],
                              "hamming": distance, "thumbnail_rmse": rmse,
                              "kind": "exact" if r["rgb_sha256"] == other["rgb_sha256"] else "near_review_required"})
        compact.append((r, ph, thumb))
        if (i+1) % 100 == 0:
            print(f"Chaoyang duplicate screening {i+1}/{len(all_records)}", flush=True)
    grouped = grouped_registry(all_records, [(e["left"], e["right"]) for e in edges])
    by_id = {r["source_image_id"]: r for r in grouped}
    normals = [by_id[r["source_image_id"]] for r in unique if r["label"] == 0]
    for r in normals:
        if r["name"] in conflicts:
            r["record_role"] = "quality_hold_annotation_conflict"
    table(stage.path/"normal_inventory.csv", normals)
    table(stage.path/"combined_duplicate_registry.csv", grouped)
    table(stage.path/"overlap_edges.csv", edges)
    annotated = {r["name"] for r in inventory}
    files = {p.relative_to(root).as_posix() for part in ("train", "test") for p in (root/part).rglob("*") if p.is_file()}
    table(stage.path/"unannotated_files.csv", [{"relative_path": p} for p in sorted(files-annotated)])
    original_overlap = []
    for field in ("verified_patient_id", "verified_slide_id", "sha256", "rgb_sha256", "candidate_grouping_identifier"):
        values = defaultdict(set)
        for r in unique:
            value = by_id[r["source_image_id"]].get(field)
            if value:
                values[value].add(r["original_partition"])
        original_overlap.extend({"field": field, "value": k} for k, parts in values.items() if len(parts) > 1)
    table(stage.path/"original_partition_overlap.csv", original_overlap)
    summary = {"normal_images": len(normals), "annotation_counts": dict(Counter(r["class_label"] for r in inventory)),
               "verified_normal_patients": len({r["verified_patient_id"] for r in normals if r.get("verified_patient_id")}),
               "all_normal_patient_ids_verified": all(r.get("verified_patient_id") for r in normals),
               "true_independent_case_count": None, "annotation_conflicting_paths": sorted(conflicts),
               "annotator_disagreement": "raw annotation fields preserved; no independent ratings inferred",
               "limitation": "Unique images/precautionary groups are not independent patients. Verify mapping and histology before Gate2.",
               "source_class_confounding": "Chaoyang supplies Normal only; CRC-HGD supplies grades. No identifiable cross-source causal effect.",
               "official_source": SOURCE, "input_fingerprints": fps}
    if summary["all_normal_patient_ids_verified"]:
        summary["true_independent_case_count"] = summary["verified_normal_patients"]
    save(stage.path/"audit_summary.json", summary)
    (stage.path/"audit_report.md").write_text("# Chaoyang candidate audit\n\n"+json.dumps(summary, indent=2)+
        "\n\nReview README and raw annotation fields, near matches, label conflicts and original split overlap. "
        "Only Normal enters the candidate registry. Original train/test partitions are provenance only. "
        "No annotation correction or split approval is automatic.\n", encoding="utf-8")
    require(all(sha(p) == h for p, h in fps.items()), "Audit input changed")
    return stage.finish()
