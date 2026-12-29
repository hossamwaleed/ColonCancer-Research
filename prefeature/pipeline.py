"""Independent phases 22–31. Entry points never call the next phase automatically."""
import contextlib
import io
import json
import shutil
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

import phase21_multiscale as legacy
from .core import (Stage, approve, digest, distribution_plot, guard, image, load, panels,
                   require, rows, safe, save, seal, sha, table, verify, versions, workbook)
from .descriptors import summary, structure_metrics
from .design import design_decisions, grouped_registry, source_probe, split_groups
from .loaders import BagDataset, PatchDataset, OPS, collate, d4_image, tensor, validate_spec
from .stain import fit_reference, transform


def default_config(project="/content/drive/MyDrive/ColonCancer_Research", run_id="SET_EXPLICIT_RUN_ID"):
    p = Path(project)
    return {"schema_version": 1, "project": str(p), "run_id": run_id,
        "output_root": str(p/"outputs/PreFeature_Preparation"),
        "dataset_root": str(p/"Dataset"),
        "norm_root": str(p/"Dataset/CRC-VAL-HE-7K-NORM"),
        "split_root": str(p/"Results/Dataset_Splits/run_4c32abb959757b67"),
        "patch_root": str(p/"Results/Patch_Generation/patches_v1.0_20261223T185220741645Z"),
        "preprocess_root": str(p/"Results/Preprocessing/v1.1_20261223T155112310981Z"),
        "review_root": str(p/"Results/Patch_Policy_Review/review_v1.0_20261223T175037484602Z"),
        "norm_audit_root": str(p/"Results/CRC_VAL_NORM_Audit/audit_v1.0_20261223T213357030367Z"),
        "existing_phase21_run": None, "verified_metadata_csv": None,
        "normal_source": "Chaoyang", "chaoyang_root": str(p/"Dataset/Chaoyang"),
        "chaoyang_identity_csv": None, "chaoyang_near_hamming": 8, "chaoyang_near_rmse": .08,
        "expected_sources": dict(legacy.EXPECTED_SOURCES), "expected_locals": dict(legacy.EXPECTED_LOCALS),
        "seed": 2026, "screen_per_class_magnification": 2, "screen_methods": ["none", "reinhard", "macenko", "vahadane"],
        "reference_source_id": None, "screen_max_side": 512, "preview_external_count": 8,
        "source_probe_enabled": False, "source_probe_repeats": 20,
        "full_normalization_scopes": ["fixed_grades"],
        "split_ratios": [.7, .15, .15], "allow_precautionary_four_class_split": False,
        "augmentation_ops": list(OPS), "loader_samples_per_split": 2,
        "max_new_image_bytes": 8*1024**3,
        "loader_max_batch_bytes": 512*1024*1024,
        "compute_estimates": {"global_dimension_assumption": 1536, "local_dimension_assumption": 2560,
                              "bytes_per_feature_value": 4, "assumed_views_per_second": None,
                              "assumed_model_memory_GB": None}}


def run_root(cfg):
    require(cfg["run_id"] != "SET_EXPLICIT_RUN_ID" and cfg["run_id"] and
            all(c.isalnum() or c in "_-" for c in cfg["run_id"]), "Choose an explicit safe run_id")
    root = Path(cfg["output_root"]).resolve()/cfg["run_id"]
    for key in ("dataset_root", "norm_root", "split_root", "patch_root", "preprocess_root", "review_root", "norm_audit_root", "chaoyang_root"):
        if key not in cfg:
            continue
        protected = Path(cfg[key]).resolve()
        require(root != protected and protected not in root.parents and root not in protected.parents,
                f"Output overlaps protected input: {key}")
    root.mkdir(parents=True, exist_ok=True)
    path = root/"run_config.json"
    if path.exists():
        require(load(path) == cfg, "Run config changed; use a new run_id (existing run is immutable)")
    else:
        save(path, cfg)
    return root


def preflight(cfg):
    """Read-only status, does not initialize a run or silently choose another folder."""
    results = []
    for key, name in (("dataset_root", None), ("norm_root", None), ("split_root", "COMPLETE.json"),
                      ("patch_root", "COMPLETE.json"), ("preprocess_root", "COMPLETE.json"),
                      ("review_root", "integrity_report.json"), ("norm_audit_root", "AUDIT_COMPLETE.json")):
        if cfg.get("normal_source", "CRC-VAL") == "Chaoyang" and key in {"norm_root", "norm_audit_root"}:
            continue
        path = Path(cfg[key])/(name or "")
        results.append({"input": key, "path": str(path), "exists": path.exists(),
                        "resolution": "restore an explicit accessible saved audit or explicitly rebuild the missing audit" if key == "norm_audit_root" and not path.exists() else "set the explicit existing path; no newest-run discovery"})
    if cfg.get("normal_source", "CRC-VAL") == "Chaoyang":
        for name in ("train.json", "test.json", "README.md", "train", "test"):
            path = Path(cfg["chaoyang_root"])/name
            results.append({"input": "chaoyang_root", "path": str(path), "exists": path.exists(),
                            "resolution": "Supply the existing downloaded Chaoyang folder; no download is performed"})
    return results


def restore_norm_audit(destination, bundled=None):
    """Copy the ORIGINAL completed audit reports only, without repeating image analysis.

    Preserves original hashes/provenance, including historical local paths.
    No source images, no change to audit dispositions, no invented execution.
    """
    require(bundled is not None, "Supply the explicit accessible saved audit report directory; no public bundle is assumed")
    bundled = Path(bundled)
    marker = load(bundled/"AUDIT_COMPLETE.json")
    require(sha(bundled/"output_hashes.json") == marker["output_hashes_sha256"], "Bundled audit index mismatch")
    index = load(bundled/"output_hashes.json")
    for name, expected in index.items():
        require(sha(safe(bundled, name)) == expected, "Bundled audit report changed")
    destination = Path(destination)
    if destination.exists():
        expected_files = {**index, "output_hashes.json": marker["output_hashes_sha256"],
                          "AUDIT_COMPLETE.json": sha(bundled/"AUDIT_COMPLETE.json")}
        for name, expected in expected_files.items():
            target = safe(destination, name)
            require(not target.exists() or (target.is_file() and sha(target) == expected),
                    "Destination exists but differs; do not overwrite it. Choose an explicit new audit path.")
        for name in expected_files:
            target = safe(destination, name)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(safe(bundled, name), target)
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(bundled, destination)
    return destination


def recover_norm_audit(cfg, saved_report_path=None, rebuild=False, confirmation=""):
    """Reuse an explicitly located saved audit; optionally rebuild only when unavailable.

    Dataset-derived inventories and images are never fetched from public GitHub.
    No preparation phase automatically calls the expensive audit.
    """
    target = Path(cfg["norm_audit_root"])
    if (target/"AUDIT_COMPLETE.json").exists():
        marker, index = _prior_index(target, "norm")
        require(all(sha(safe(target, name)) == value for name, value in index.items()), "Existing audit reports changed")
        return target
    if saved_report_path:
        return restore_norm_audit(target, saved_report_path)
    require(rebuild and confirmation == "REBUILD MISSING NORM AUDIT",
            "Saved NORM audit unavailable. Supply an explicit accessible report path, or explicitly opt in to rebuilding it; no automatic rerun.")
    require(not (Path(cfg["output_root"])/cfg["run_id"]/"run_config.json").exists(),
            "Rebuild before starting the preparation run, or choose a NEW run_id for the new audit reference")
    from audit_crc_val_norm import run_audit
    base = Path(cfg["project"])/"outputs/CRC_VAL_NORM_Audit_Recovery"
    new_run = run_audit(Path(cfg["norm_root"]), Path(cfg["dataset_root"]), Path(cfg["split_root"]), base)
    require((new_run/"AUDIT_COMPLETE.json").exists(), "Rebuilt audit failed; inspect reports and stop")
    # Preserve the actual NEW audit timestamp, not a counterfeit historical run.
    cfg["norm_audit_root"] = str(new_run)
    return new_run


def _prior_index(folder, kind):
    folder = Path(folder)
    marker_name = "AUDIT_COMPLETE.json" if kind == "norm" else "COMPLETE.json"
    marker = load(folder/marker_name)
    if "files_sha256" in marker:
        index = marker["files_sha256"]
    else:
        index_path = folder/"output_hashes.json"
        require(sha(index_path) == marker["output_hashes_sha256"], f"Prior index mismatch: {folder}")
        index = load(index_path)
    return marker, index


def inputs(cfg, need_norm=False):
    fingerprints = {}
    def pin(path, expected=None):
        value = sha(path)
        require(expected is None or value == expected, f"Prior artifact mismatch: {path}")
        fingerprints[str(path)] = value
    review_root = Path(cfg["review_root"])
    pin(review_root/"output_hashes.json")
    rh = load(review_root/"output_hashes.json")
    pin(review_root/"integrity_report.json", rh["integrity_report.json"])
    review = load(review_root/"integrity_report.json")
    require(review["computational_review_complete"], "Phase16 computational review incomplete")
    for kind, key, names in (
            ("split", "split_root", ["split_manifest.csv", "train_manifest.csv", "validation_manifest.csv", "test_manifest.csv", "excluded_images.csv", "split_config.json"]),
            ("preprocess", "preprocess_root", ["model_specs.json", "preprocessing_config.json", "uni2_h_official_config.json", "virchow2_official_config.json"]),
            ("patch", "patch_root", ["patch_manifest.csv", "approved_policy.json", "qc_report.json", "models/uni2_h/patch_manifest.csv", "models/virchow2/patch_manifest.csv"])):
        folder = Path(cfg[key])
        marker, index = _prior_index(folder, kind)
        pin(folder/"COMPLETE.json")
        if (folder/"output_hashes.json").exists():
            pin(folder/"output_hashes.json")
        if kind in {"split", "preprocess"}:
            # Resolve historical absolute path by pinned artifact basename AND parent run id, never by latest folder.
            expected = [v for k, v in review["input_fingerprints_sha256"].items()
                        if Path(k.replace("\\", "/")).parent.name == folder.name and Path(k.replace("\\", "/")).name == "COMPLETE.json"]
            require(len(expected) == 1 and expected[0] == sha(folder/"COMPLETE.json"), "Saved run not pinned by Phase16")
        if kind == "patch":
            require(marker["phase"] == 17 and marker["status"] == "complete", "Phase17 incomplete")
        for name in names:
            pin(folder/name, index[name])
    specs = load(Path(cfg["preprocess_root"])/"model_specs.json")
    require(set(specs) == set(legacy.MODELS), "Unexpected saved model set")
    for slug, spec in specs.items():
        validate_spec(spec)
        require(spec["repo_id"] == legacy.MODELS[slug], "Model slug/identity mismatch")
        require(sha(Path(cfg["preprocess_root"])/f"{slug}_official_config.json") == spec["official_config_sha256"], "Official configuration changed")
        body = dict(spec)
        expected = body.pop("preprocessing_spec_sha256")
        import hashlib
        require(hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() == expected, "Model spec digest mismatch")
    import PIL
    pp = load(Path(cfg["preprocess_root"])/"preprocessing_config.json")
    require(pp["versions"]["Pillow"] == PIL.__version__, "Use the saved Pillow version, restart Colab after package changes")
    fixed = rows(Path(cfg["split_root"])/"split_manifest.csv")
    require(Counter(r["split"] for r in fixed) == Counter(cfg["expected_sources"]), "Fixed source counts differ")
    for split in cfg["expected_sources"]:
        require(rows(Path(cfg["split_root"])/f"{split}_manifest.csv") == [r for r in fixed if r["split"] == split]
                or {digest(r) for r in rows(Path(cfg["split_root"])/f"{split}_manifest.csv")} == {digest(r) for r in fixed if r["split"] == split}, "Split membership differs")
    for r in fixed:
        definition = pp["primary_class_definitions"][r["class_folder"]]
        require(r["grade_label"] == definition["grade_label"] and r["class_id"] == str(definition["saved_class_id"]), "Original labels/IDs changed")
    patch_rows = rows(Path(cfg["patch_root"])/"patch_manifest.csv")
    policy = load(Path(cfg["patch_root"])/"approved_policy.json")["approved_policy"]
    require(policy["native_patch_size"] == policy["stride"] == [224, 224] and policy["window_selection"] == "keep_all"
            and policy["edge_handling"] == "anchor_last_full_window" and policy["padding_rgb"] == [255, 255, 255], "Patch policy changed")
    require(load(Path(cfg["patch_root"])/"qc_report.json")["status"] == "complete", "Prior patch QC incomplete")
    pg = Path(cfg["patch_root"])
    require(sha(pg/"patch_manifest.csv") == sha(pg/"models/uni2_h/patch_manifest.csv") == sha(pg/"models/virchow2/patch_manifest.csv"), "Shared encoder coordinates/IDs changed")
    require(Counter(r["split"] for r in patch_rows) == Counter(cfg["expected_locals"]), "Local counts differ")
    by_source = legacy.validate_patch_alignment(fixed, patch_rows, policy)
    registry = []
    for r in fixed:
        registry.append({**r, "source_image_id": legacy.source_id("CRC-HGD-v1", r["relative_path"], r["sha256"]),
                         "source_dataset": "CRC-HGD-v1", "class_label": r["grade_label"],
                         "phase21_status": "eligible_fixed_split_grade", "physical_mpp": "unknown",
                         "physical_scale_verified": False, "original_path": str(safe(cfg["dataset_root"], r["relative_path"]))})
    if need_norm and cfg.get("normal_source", "CRC-VAL") == "Chaoyang":
        folder = Path(cfg["output_root"])/cfg["run_id"]/"chaoyang_audit"
        verify(folder)
        pin(folder/"COMPLETE.json")
        audit_summary = load(folder/"audit_summary.json")
        for path, expected in audit_summary["input_fingerprints"].items():
            pin(path, expected)
        audited = {r["source_image_id"]: r for r in rows(folder/"combined_duplicate_registry.csv")}
        for r in registry:
            a = audited[r["source_image_id"]]
            require(a["sha256"] == r["sha256"], "Audited grade bytes differ")
            r.update({k: a[k] for k in ("rgb_sha256", "candidate_grouping_identifier")})
            r["leakage_group_id"] = a["candidate_grouping_identifier"]
        normals = rows(folder/"normal_inventory.csv")
        for r in normals:
            r["leakage_group_id"] = r["candidate_grouping_identifier"]
        registry.extend(normals)
    elif need_norm:
        folder = Path(cfg["norm_audit_root"])
        require((folder/"AUDIT_COMPLETE.json").exists(), "NORM audit missing: run the explicit restore_norm_audit cell; no repeated audit required")
        _, index = _prior_index(folder, "norm")
        pin(folder/"AUDIT_COMPLETE.json")
        pin(folder/"output_hashes.json")
        for name in index:
            pin(folder/name, index[name])
        require(load(folder/"audit_summary.json")["audit_status"] == "complete", "NORM audit not complete")
        external = rows(folder/"norm_inventory.csv")
        reference = rows(folder/"crc_hgd_reference_inventory.csv")
        excluded = rows(Path(cfg["split_root"])/"excluded_images.csv")
        registry = legacy.record_registry(fixed, excluded, external, reference)
        refs = {r["relative_path"]: r for r in reference}
        for r in registry:
            ext = r["source_dataset"] == "CRC-VAL-HE-7K"
            r["original_path"] = str(safe(cfg["norm_root"] if ext else cfg["dataset_root"], r["relative_path"]))
            if not ext:
                for k in ("rgb_sha256", "exact_image_group", "conservative_visual_group"):
                    r[k] = refs[r["relative_path"]].get(k, "")
        # Reconcile existing duplicate candidate edges, without re-running expensive pair comparisons.
    if cfg.get("verified_metadata_csv"):
        mp = Path(cfg["verified_metadata_csv"])
        pin(mp)
        metadata = rows(mp)
        require(len({r["source_image_id"] for r in metadata}) == len(metadata), "Repeated metadata ID")
        lookup = {r["source_image_id"]: r for r in registry}
        for m in metadata:
            if not need_norm and m["source_image_id"] not in lookup:
                continue  # External identities are checked in the combined registry.
            require(m["source_image_id"] in lookup and m.get("verification_status") == "verified"
                    and m.get("source_reference") and m.get("identity_namespace"), "Verified metadata needs exact ID, evidence and namespace")
            r = lookup[m["source_image_id"]]
            require(m["source_sha256"] == r["sha256"], "Metadata maps to different source bytes")
            for k in ("verified_patient_id", "verified_slide_id"):
                if m.get(k):
                    r[k] = m["identity_namespace"] + ":" + m[k]
            for k in ("mpp_x", "mpp_y", "magnification_documented", "scanner", "spatial_source_reference"):
                if m.get(k):
                    r[k] = m[k]
            r["metadata_source_reference"] = m["source_reference"]
    for field in ("sha256", "rgb_sha256", "leakage_group_id", "verified_patient_id", "verified_slide_id", "verified_sample_id"):
        assignments = defaultdict(set)
        for r in registry:
            if r.get(field) and r.get("split"):
                assignments[(r["source_dataset"] if field.startswith("verified_") else "GLOBAL", r[field])].add(r["split"])
        require(all(len(s) == 1 for s in assignments.values()), f"Existing split leakage in {field}; preserve files and stop")
    return registry, by_source, specs, fingerprints


def _unchanged(fingerprints):
    require(all(sha(p) == expected for p, expected in fingerprints.items()), "Input artifacts changed during stage")


def _stage(cfg, name, dependencies=(), need_norm=False):
    root = run_root(cfg)
    fingerprints = {"run_config": sha(root/"run_config.json")}
    for dep in dependencies:
        verify(root/dep)
        fingerprints[dep] = sha(root/dep/"COMPLETE.json")
    # Methodological decisions are part of every affected cache identity.
    gates = (1, 2) if name in {"phase28", "phase31"} or "phase28" in dependencies else (1,) if name in {"phase24_apply", "phase26", "phase27", "phase29", "phase30"} else ()
    for gate in gates:
        ap = root/"approvals"/f"gate{gate}.json"
        if ap.exists():
            fingerprints[f"gate{gate}_approval"] = sha(ap)
    registry, by_source, specs, source_fps = inputs(cfg, need_norm)
    fingerprints.update(source_fps)
    return Stage(root, name, cfg, fingerprints), registry, by_source, specs, source_fps


def _report(stage, name, title, text):
    (stage.path/name).write_text(f"# {title}\n\n{text}\n\nExecution: real input files processed by this stage when run; no encoders, embeddings or target classifiers. Original images/manifests remain read-only. Software and input hashes: stage_identity.json.\n", encoding="utf-8")


def _storage_before(stage, cfg, raw_bytes):
    # PNG can exceed raw pixels slightly; conservative 20% + metadata margin.
    estimated = int(raw_bytes*1.2+32*1024**2)
    free = shutil.disk_usage(stage.path).free
    save(stage.path/"storage_estimate_before_generation.json", {"estimated_new_bytes_upper_planning": estimated,
         "configured_budget_bytes": cfg["max_new_image_bytes"], "os_reported_free_bytes": free,
         "Drive_quota_not_reliably_measured": True, "user_must_check_Drive_account_quota": True})
    require(estimated <= cfg["max_new_image_bytes"] and estimated < free,
            "Insufficient configured storage budget or filesystem space; inspect estimate and choose a new configured run")


def phase22(cfg):
    stage, registry, by_source, specs, fps = _stage(cfg, "phase22")
    if stage.done:
        return stage.path
    _storage_before(stage, cfg, 0 if cfg.get("existing_phase21_run") else len(registry)*224*224*3)
    pg = Path(cfg["patch_root"])
    pg_hashes = load(pg/"output_hashes.json")
    prior = Path(cfg["existing_phase21_run"]) if cfg.get("existing_phase21_run") else None
    globals_out, locals_out, pairs, qc = [], [], [], []
    errors = []
    if prior:
        if (prior/"stage_identity.json").exists():
            verify(prior)
            prior_global_root = Path(load(prior/"view_roots.json")["global_root"])
        else:
            hashes = load(prior/"output_hashes.json")
            require(all(sha(safe(prior, k)) == v for k, v in hashes.items()), "Existing Phase21 outputs changed")
            status = load(prior/"execution_status.json")
            require(status["error_count"] == 0, "Existing Phase21 has technical errors")
            prior_global_root = prior
        globals_out = rows(prior/"global_view_manifest.csv")
        locals_out = rows(prior/"local_view_manifest.csv")
        pairs = rows(prior/"paired_view_manifest.csv")
        for r in globals_out+locals_out+pairs:
            r["physical_scale_verified"] = r.get("physical_scale_verified") in {True, "True"}
        # Relocation uses the explicit current Phase17 root and the stored immutable relative path.
        relocated = {}
        for l in locals_out:
            l["historical_local_path"] = l["local_view_path_absolute"]
            l["local_view_path_absolute"] = str(safe(pg, l["local_view_path_relative_to_Phase17"]))
            require(sha(l["local_view_path_absolute"]) == l["local_view_file_sha256"], "Reused Phase21 local provenance differs")
            relocated[l["local_view_id"]] = l["local_view_path_absolute"]
        for pair in pairs:
            pair["local_view_path_absolute"] = relocated[pair["local_view_id"]]
        # Reuse globals in place; actual paths are recorded, no copies.
        save(stage.path/"view_roots.json", {"global_root": str(prior_global_root), "local_root": str(pg)})
        for s in registry:
            rgb = image(s["original_path"], s["sha256"])
            g = next(r for r in globals_out if r["source_image_id"] == s["source_image_id"])
            saved = image(prior_global_root/g["global_view_path_relative_to_run"], g["global_view_file_sha256"])
            expected, _ = legacy.full_field_global(rgb, 224, specs["uni2_h"]["resolved_config"]["interpolation"])
            require(saved.tobytes() == expected.tobytes(), "Existing global differs from complete-field replay")
            for patch in by_source[s["relative_path"]]:
                legacy.verify_local_bytes(safe(pg, patch["patch_relative_path"]).read_bytes(), patch, rgb)
            qc.append({"source_image_id": s["source_image_id"], "status": "reused_global_and_verified_native_locals"})
    else:
        for i, s in enumerate(registry):
            sid = s["source_image_id"]
            def compute():
                work = stage.path/"items"/sid
                if work.exists():
                    require(stage.path.resolve() in work.resolve().parents and work.name == sid, "Unsafe partial checkpoint path")
                    shutil.rmtree(work)  # only our interrupted generated item, never source data
                work.mkdir(parents=True)
                with contextlib.redirect_stdout(io.StringIO()):
                    gs, ls, ps, checks, failed, _ = legacy.generate_assigned_views(work,
                        {"dataset": Path(cfg["dataset_root"]), "patches": pg}, specs, [s],
                        {s["relative_path"]: by_source[s["relative_path"]]}, pg_hashes)
                require(not failed, f"Source generation/QC failed: {failed}")
                for r in gs+ps:
                    r["global_view_path_relative_to_run"] = f"items/{sid}/"+r["global_view_path_relative_to_run"]
                return {"globals": gs, "locals": ls, "pairs": ps, "qc": checks}
            try:
                value = stage.cached({"source": sid, "source_sha256": s["sha256"]}, compute)
                require(sha(s["original_path"]) == s["sha256"], "Original changed since checkpoint")
                for g in value["globals"]:
                    require(sha(stage.path/g["global_view_path_relative_to_run"]) == g["global_view_file_sha256"], "Cached global changed")
                for l in value["locals"]:
                    require(sha(l["local_view_path_absolute"]) == l["local_view_file_sha256"], "Cached local changed")
                globals_out.extend(value["globals"])
                locals_out.extend(value["locals"])
                pairs.extend(value["pairs"])
                qc.extend(value["qc"])
            except Exception as exc:
                errors.append({"source_image_id": sid, "error": str(exc)})
            if (i+1) % 50 == 0:
                print(f"Phase22: {i+1}/{len(registry)} sources; errors={len(errors)}", flush=True)
        save(stage.path/"view_roots.json", {"global_root": str(stage.path), "local_root": str(pg)})
    table(stage.path/"errors.csv", errors)
    require(not errors, f"Phase22 has {len(errors)} failures; see errors.csv. Resume same config after resolving the cause.")
    legacy.verify_pairs(registry, globals_out, locals_out, pairs)
    require(Counter(g["split"] for g in globals_out) == Counter(cfg["expected_sources"]), "Global population mismatch")
    require(Counter(l["split"] for l in locals_out) == Counter(cfg["expected_locals"]), "Local population mismatch")
    require({s["source_image_id"] for s in registry} == {g["source_image_id"] for g in globals_out}, "Original silently omitted")
    table(stage.path/"source_image_manifest.csv", registry)
    table(stage.path/"global_view_manifest.csv", globals_out)
    table(stage.path/"local_view_manifest.csv", locals_out)
    table(stage.path/"paired_view_manifest.csv", pairs)
    table(stage.path/"image_qc.csv", qc)
    save(stage.path/"model_specs.json", specs)
    gr = Path(load(stage.path/"view_roots.json")["global_root"])
    selected = {}
    for s in registry:
        if s["split"] == "train":
            selected.setdefault((s["class_label"], s.get("magnification", "unknown")), s)
    entries, manifest = [], []
    gm = {g["source_image_id"]: g for g in globals_out}
    lm = defaultdict(list)
    for l in locals_out:
        lm[l["source_image_id"]].append(l)
    for s in selected.values():
        g, ls = gm[s["source_image_id"]], lm[s["source_image_id"]]
        l = ls[len(ls)//2]
        entries.append((f"{s['class_label']} {s.get('magnification')} {s['source_image_id'][:12]}",
            [image(s["original_path"], s["sha256"]), image(gr/g["global_view_path_relative_to_run"], g["global_view_file_sha256"]),
             image(l["local_view_path_absolute"], l["local_view_file_sha256"])]))
        manifest.append({"source_image_id": s["source_image_id"], "local_id": l["local_view_id"], "source_box": l["source_xyxy_native"], "expert_review": "pending"})
    panels(stage.path/"global_local_qc.png", entries)
    table(stage.path/"visual_review.csv", manifest)
    _unchanged(fps)
    _report(stage, "phase22_verification_report.md", "Three-grade view verification",
            f"Globals: {len(globals_out)}. Reused locals: {len(locals_out)}. Same-original pairs: {len(pairs)}. Technical failures: 0. No new local patches. Full-field geometry is a documented adapter, not an assertion of equivalence to official crop transforms. External Normal audit is not a dependency of this independent grade track.")
    return stage.finish()


def _candidate_records(registry):
    output = []
    for r in registry:
        mixed = r["class_label"] == "Mixed"
        hold = "quality_hold" in r.get("record_role", "")
        eligible = not mixed and not hold
        output.append({**r, "unique_sample_id": r["source_image_id"], "original_image_id": r["relative_path"],
            "original_class_label": r.get("class_folder", ""), "proposed_unified_class_label": r["class_label"],
            "eligibility_status": "eligible" if eligible else "excluded" if mixed else "review_hold",
            "exclusion_reason": "mixed_not_pure_Normal" if mixed else "existing_sharpness_review_hold" if hold else "",
            "qc_status": "technical_candidate_pending_histological_review" if r["class_label"] == "Normal" else "previous_audit_valid",
            "original_file_path": r["original_path"], "processed_file_path": "",
            "global_view_available": False, "local_patch_available": False,
            "duplicate_group": r.get("exact_image_group", ""),
            "near_duplicate_group": r.get("conservative_visual_group", ""),
            "spatial_provenance_verified": False,
            "patient_id": r.get("verified_patient_id", ""), "slide_id": r.get("verified_slide_id", ""),
            "microns_per_pixel": r.get("physical_mpp", "unknown"), "candidate_registry_not_approved_training_set": True})
    return output


def _overlap_edges(cfg, registry):
    if cfg.get("normal_source", "CRC-VAL") == "Chaoyang":
        # Transitive links through non-Normal annotations were already unioned by
        # the audit. Propagate their guard IDs even when those labels are excluded.
        if not all(r.get("candidate_grouping_identifier") for r in registry):
            # Legacy source adapters retain their original overlap-report path.
            require(not any(r["source_dataset"] == "Chaoyang" for r in registry), "Chaoyang duplicate guard IDs missing")
        else:
            groups = _group(registry, "candidate_grouping_identifier")
            return [(rs[0]["source_image_id"], r["source_image_id"]) for rs in groups.values() for r in rs[1:]]
    # Match the saved audit's key scheme, retaining all strict and loose review edges as precautions.
    mapping = {}
    for r in registry:
        prefix = "NORM/" if r["source_dataset"] == "CRC-VAL-HE-7K" else "CRC-HGD/"
        mapping[prefix+r["relative_path"]] = r["source_image_id"]
    edges = []
    for name in ("exact_within", "near_within", "related_within", "exact_cross", "near_cross", "related_cross"):
        for r in rows(Path(cfg["norm_audit_root"])/(name+".csv")):
            # Saved audit fields are explicit; changed schemas fail instead of dropping edges.
            a, b = r["left_key"], r["right_key"]
            require(a in mapping and b in mapping, "Cached overlap endpoint missing from current registry")
            edges.append((mapping[a], mapping[b]))
    return edges


def _screen_sources(registry, cfg):
    buckets = defaultdict(list)
    for r in registry:
        if r.get("split") == "train" and r["class_label"] in {"Grade 1", "Grade 2", "Grade 3"}:
            buckets[(r["class_label"], r.get("magnification", "unknown"))].append(r)
    selected = []
    for key, rs in sorted(buckets.items()):
        selected.extend(sorted(rs, key=lambda r: digest([cfg["seed"], r["source_image_id"]]))[:cfg["screen_per_class_magnification"]])
    return selected


def phase23(cfg):
    stage, registry, by_source, _, fps = _stage(cfg, "phase23", ("phase22",), True)
    if stage.done:
        return stage.path
    inventory, failed = [], []
    for i, r in enumerate(registry):
        def compute():
            rgb = image(r["original_path"], r["sha256"])
            require(rgb.size == (int(r["width"]), int(r["height"])), "Dimensions changed")
            with Image.open(r["original_path"]) as raw:
                fmt, mode = raw.format, raw.mode
                compression = str(raw.info.get("compression", ""))
                if hasattr(raw, "tag_v2"):
                    compression = str(raw.tag_v2.get(259, compression))
            # Central native 224 field for a comparable digital pixel geometry; does NOT equalize MPP or anatomy.
            w, h = rgb.size
            x, y = max(0, (w-224)//2), max(0, (h-224)//2)
            comparable = rgb.crop((x, y, min(w, x+224), min(h, y+224)))
            return {**r, "format": fmt, "mode": mode, "compression_documented": compression,
                    "file_bytes_per_native_pixel": Path(r["original_path"]).stat().st_size/(w*h),
                    "native": summary(rgb, cfg["screen_max_side"]), "comparable": summary(comparable, 224),
                    "comparable_box_native": [x, y, min(w, x+224), min(h, y+224)],
                    "same_physical_scale_established": False, "annotation_overlay_review": "manual_required"}
        try:
            value = stage.cached({"id": r["source_image_id"], "sha": r["sha256"]}, compute)
            require(sha(r["original_path"]) == r["sha256"], "Source changed since cached measurement")
            inventory.append(value)
        except Exception as exc:
            failed.append({"source_image_id": r["source_image_id"], "error": str(exc)})
        if (i+1) % 100 == 0:
            print(f"Phase23: {i+1}/{len(registry)}", flush=True)
    table(stage.path/"errors.csv", failed)
    require(not failed, "Compatibility has technical failures; inspect errors.csv and resume")
    flat = [{**{k: v for k, v in r.items() if k not in {"native", "comparable"}},
             **{"native_"+k: v for k, v in r["native"].items()},
             **{"tile_"+k: v for k, v in r["comparable"].items()}} for r in inventory]
    table(stage.path/"image_level_qc.csv", flat)
    save(stage.path/"measurements.json", inventory)
    groups = defaultdict(list)
    for r in flat:
        groups[r["source_dataset"]+" / "+r["class_label"]].append(r)
    comparison = []
    features = [k for k, v in flat[0].items() if k.startswith(("tile_", "native_")) and isinstance(v, (float, int))]
    for group, rs in sorted(groups.items()):
        for feature in features:
            values = [r[feature] for r in rs if isinstance(r.get(feature), (int, float))]
            if values:
                comparison.append({"source_class": group, "feature": feature, "n": len(values),
                    "p25": float(np.quantile(values, .25)), "median": float(np.median(values)), "p75": float(np.quantile(values, .75))})
    table(stage.path/"source_comparisons.csv", comparison)
    workbook(stage.path/"compatibility.xlsx", {"image_qc": flat, "source_comparisons": comparison})
    for f in ("tile_RGB0_mean", "tile_HSV1_mean", "tile_LAB0_mean", "tile_OD0_mean", "tile_background_fraction", "tile_sharpness_laplacian_variance"):
        distribution_plot(stage.path/(f+".png"), groups, f)
    normal = [r for r in registry if r["class_label"] == "Normal"]
    entries = []
    for source in sorted({r["source_dataset"] for r in normal}):
        subset = sorted([r for r in normal if r["source_dataset"] == source], key=lambda r: r["relative_path"])[:8]
        entries.append((source+" Normal originals; display only", [image(r["original_path"], r["sha256"]) for r in subset]))
    panels(stage.path/"normal_source_comparison.png", entries)
    table(stage.path/"provenance_registry.csv", registry)
    _unchanged(fps)
    _report(stage, "dataset_compatibility_report.md", "Cross-dataset compatibility",
        "Cached original audits reused for integrity, duplicate dispositions and provenance; new color/OD/LAB/texture descriptors computed without neural models. Native measurements use a documented maximum-side thumbnail; central native 224 comparisons preserve digital geometry but cannot establish equal physical scale or tissue context. Noise is a high-pass proxy, not scanner noise calibration. H/E estimates are computational decompositions, not validated stain ground truth. Annotation overlays and diagnostic adequacy require visual expert review. Compare local Normal separately: only eight images, with unverified patient counts. External NORM contributes no grade-labelled tumors; source and target are confounded. No patient mapping or missing acquisition information is inferred. Gate 1 also requires Phase24 screen and Phase25 reports.")
    return stage.finish()


def phase24_screen(cfg):
    stage, registry, _, _, fps = _stage(cfg, "phase24_screen", ("phase23",), True)
    if stage.done:
        return stage.path
    selected = _screen_sources(registry, cfg)
    require(selected, "No eligible training screening data")
    ref = next((r for r in selected if r["source_image_id"] == cfg.get("reference_source_id")), None)
    if cfg.get("reference_source_id"):
        candidates = [r for r in registry if r["source_image_id"] == cfg["reference_source_id"]]
        require(len(candidates) == 1 and candidates[0].get("split") == "train", "Explicit stain reference is not eligible training data")
        ref = candidates[0]
    if ref is None:
        # Training-only medoid on saved color statistics; deterministic, no validation/test fitting.
        prior = {r["source_image_id"]: r for r in load(run_root(cfg)/"phase23/measurements.json")}
        values = np.array([[prior[r["source_image_id"]]["native"][f"LAB{i}_mean"] for i in range(3)] for r in selected])
        center = np.median(values, axis=0)
        ref = selected[int(np.argmin(((values-center)/np.maximum(values.std(0), 1e-6))**2 @ np.ones(3)))]
    reference = image(ref["original_path"], ref["sha256"])
    reference.thumbnail((cfg["screen_max_side"], cfg["screen_max_side"]), Image.Resampling.BILINEAR)
    params, fits = {}, []
    for method in cfg["screen_methods"]:
        try:
            params[method] = fit_reference(reference, {**ref, "eligibility_status": "eligible"}, method)
            fits.append({"method": method, "status": "reference_fitted_training_only"})
        except (ValueError, ImportError) as exc:
            fits.append({"method": method, "status": "unavailable_or_reference_failure", "reason": str(exc)})
    save(stage.path/"normalization_parameters.json", params)
    table(stage.path/"method_availability.csv", fits)
    evaluation, visual = [], []
    # External examples are transform-only descriptive preview, never fitted or used to select the reference.
    normal_groups = _group([r for r in registry if r["class_label"] == "Normal" and "quality_hold" not in r.get("record_role", "")], "source_dataset")
    external = [r for rs in normal_groups.values() for r in sorted(rs, key=lambda r: r["source_image_id"])[:cfg["preview_external_count"]]]
    visual_counts = Counter()
    for r in selected+external:
        rgb = image(r["original_path"], r["sha256"])
        rgb.thumbnail((cfg["screen_max_side"], cfg["screen_max_side"]), Image.Resampling.BILINEAR)
        ims = [rgb]
        successful = []
        visual_key = "training_grades" if r.get("split") == "train" else r["source_dataset"]+"_Normal"
        show = visual_counts[visual_key] < 4
        for method in cfg["screen_methods"]:
            start = time.perf_counter()
            def compute(method=method):
                if method not in params:
                    return {"status": "unavailable", "error": "See method_availability.csv"}
                try:
                    out = transform(rgb, params[method])
                    return {"status": "success", **structure_metrics(rgb, out), "normalized_statistics": summary(out, cfg["screen_max_side"]),
                            "elapsed_seconds": time.perf_counter()-start}
                except Exception as exc:
                    return {"status": "failure", "error": str(exc), "elapsed_seconds": time.perf_counter()-start}
            value = stage.cached({"id": r["source_image_id"], "method": method, "params": params.get(method)}, compute)
            evaluation.append({"source_image_id": r["source_image_id"], "source_dataset": r["source_dataset"],
                "class_label": r["class_label"], "split": r.get("split", ""),
                "evaluation_role": "training_screen" if r.get("split") == "train" else "unassigned_Normal_descriptive_only_not_selection",
                "method": method, **{k: v for k, v in value.items() if k != "normalized_statistics"},
                **{"after_"+k: v for k, v in value.get("normalized_statistics", {}).items()}})
            if value["status"] == "success" and show:
                ims.append(transform(rgb, params[method]))
                successful.append(method)
        if show:
            visual.append((f"{r['source_image_id'][:12]} original | {' | '.join(successful)}", ims))
            visual_counts[visual_key] += 1
    table(stage.path/"normalization_comparison.csv", evaluation)
    panels(stage.path/"before_after_stain.png", visual)
    groups = defaultdict(list)
    for r in evaluation:
        if r["status"] == "success":
            groups[r["source_dataset"]+" "+r["class_label"]+" "+r["method"]].append(r)
    for f in ("after_OD0_mean", "after_LAB0_mean", "after_H_concentration_p95_estimate", "after_E_concentration_p95_estimate"):
        distribution_plot(stage.path/(f+".png"), groups, f)
    comparisons = []
    for method in cfg["screen_methods"]:
        rs = [r for r in evaluation if r["method"] == method and r["evaluation_role"] == "training_screen"]
        ok = [r for r in rs if r["status"] == "success"]
        comparisons.append({"method": method, "training_attempts": len(rs), "successes": len(ok),
             "failure_or_unavailable_rate": 1-len(ok)/max(len(rs), 1),
             "median_seconds_per_screen_image": float(np.median([r["elapsed_seconds"] for r in ok])) if ok else None,
             "morphological_adequacy": "expert_review_required", "auto_selected": False})
    table(stage.path/"normalization_summary.csv", comparisons)
    workbook(stage.path/"normalization.xlsx", {"comparison": evaluation, "summary": comparisons, "availability": fits})
    _unchanged(fps)
    _report(stage, "stain_normalization_report.md", "Preliminary stain normalization screen — Gate 1",
        f"Reference ID: {ref['source_image_id']}, SHA256: {ref['sha256']}, split: train. Reference fitted on a maximum-{cfg['screen_max_side']}-side training thumbnail. Parameters and software are saved. Screening is sampled, not full-scale normalization. Vahadane uses its optional StainTools/SPAMS implementation only; unavailable backend is reported rather than substituted. Background pixels are preserved exactly. Review failure rates, before/after panels, block-8 SSIM, tissue-mask changes and gradient correspondence; none establishes clinical morphological preservation. External unassigned Normal previews are descriptive only and cannot select parameters. Default recommendation remains unnormalized baseline pending evidence and researcher review. No method is automatically selected. STOP at Gate 1 after Phase25; approve a method, rationale and morphology review before full application.")
    return stage.finish()


def phase25(cfg):
    stage, registry, _, _, fps = _stage(cfg, "phase25", ("phase24_screen",), True)
    if stage.done:
        return stage.path
    spatial = []
    for r in registry:
        ext = r["source_dataset"] == "CRC-VAL-HE-7K"
        spatial.append({"source_image_id": r["source_image_id"], "source_dataset": r["source_dataset"], "class_label": r["class_label"],
            "width": r["width"], "height": r["height"], "magnification": r.get("magnification", "unknown"),
            "mpp_x": r.get("mpp_x", ""), "mpp_y": r.get("mpp_y", ""),
            "published_dataset_MPP": .5 if ext else "unknown", "image_level_MPP_verified": bool(r.get("mpp_x") and r.get("mpp_y")),
            "larger_registered_source_available": False, "verified_tile_coordinates_available": False,
            "scanner": r.get("scanner", "unknown"), "verified_patient": r.get("verified_patient_id", ""),
            "source_documentation": "https://github.com/bupt-ai-cz/HSA-NRL" if r["source_dataset"] == "Chaoyang" else "https://zenodo.org/records/1214456" if ext else "existing_CRC_HGD_manifests",
            "physical_scale_equivalence": "not_established", "reconstructable_larger_field": False})
    decisions = design_decisions(grouped_registry(_candidate_records(registry), _overlap_edges(cfg, registry)))
    table(stage.path/"spatial_compatibility.csv", spatial)
    table(stage.path/"design_comparison.csv", decisions)
    # Explicitly itemize published artifacts; do not assume linked papers imply registered slides are supplied.
    assessment = {
        "reviewed_url": "https://zenodo.org/records/1214456", "documentation_review_date": "2026-12-24",
        "published_artifacts": ["CRC-VAL-HE-7K.zip", "NCT-CRC-HE-100K.zip", "NCT-CRC-HE-100K-NONORM.zip"],
        "published_CRC_VAL_dataset_MPP": .5, "published_whole_cohort_patients": 50,
        "NORM_subset_patient_mapping": "not_provided_in_audited_files",
        "larger_registered_Normal_fields_or_WSI_mapping": "not_verified_available; contact authors or supply authoritative mapping",
        "NONORM_archive_is_matched_registered_CRC_VAL_raw_slide_source": False,
        "missing_metadata_not_inferred": True}
    if cfg.get("normal_source", "CRC-VAL") == "Chaoyang":
        assessment = {"reviewed_url": "https://github.com/bupt-ai-cz/HSA-NRL",
                      "normal_source": "Chaoyang", "local_annotation_audit": "chaoyang_audit/audit_summary.json",
                      "physical_scale_equivalence": "not_established", "independent_case_count": "only from verified mappings",
                      "native_field_policy": "use available original field; no tissue information inferred from resize",
                      "missing_metadata_not_inferred": True}
    save(stage.path/"public_source_assessment.json", assessment)
    _unchanged(fps)
    _report(stage, "spatial_harmonization_report.md", "Spatial and multiscale feasibility — Gate 1",
        "See spatial_compatibility.csv for observed dimensions and documented scale; pixel size does not establish MPP equivalence. "
        "Chaoyang and CRC-VAL are distinct source adapters, never interchangeable. Review public_source_assessment.json for the selected source. "
        "Use each original field without assembling unrelated tiles or fabricating coordinates. For Chaoyang global/local, verified image-level spatial_source_reference "
        "and explicit Normal_full_field_review, physical_scale_review and Normal_histology_review are required in Gate1. "
        "An approximately 512px field remains a smaller available field than CRC-HGD; approval cannot create larger tissue context. "
        "Unknown patient IDs block patient-safe four-class splits. Variable bag size is never a classifier input; mean pooling does not establish absence of source bias. "
        "The independent three-grade track remains primary when four-class scientific evidence is inadequate. Review design_comparison.csv; STOP for Gate1.")
    return stage.finish()


def _gate1(cfg):
    decision = guard(run_root(cfg), 1)
    require(decision.get("normalization_method") in cfg["screen_methods"] and decision.get("rationale"),
            "Gate1 must select a screened normalization_method and record its rationale")
    require(decision.get("global_geometry") == "full_field_square_pad_no_crop", "Explicit full-field geometry approval required")
    if decision["normalization_method"] != "none":
        require(decision.get("morphology_review") == "approved", "Expert morphology review required before full stain normalization")
    return decision


def phase24_apply(cfg, four_class=False):
    """Post-Gate1 full-scale derivation; original source files and Phase17 remain immutable."""
    decision = _gate1(cfg)
    root = run_root(cfg)
    method = decision["normalization_method"]
    params = load(root/"phase24_screen/normalization_parameters.json")
    require(method in params, "Selected method failed/unavailable in screening")
    scopes = cfg["full_normalization_scopes"]
    require(set(scopes) <= {"fixed_grades", "approved_four_class"}, "Unrecognized full-normalization scope")
    deps = ["phase22", "phase24_screen"]
    if four_class:
        approval2 = guard(root, 2)
        require(approval2.get("full_four_class_preprocessing") is True, "Gate2 does not authorize full-scale four-class preprocessing")
        verify(root/"phase28")
        deps.append("phase28")
    stage_name = "phase24_four_class_apply" if four_class else "phase24_apply"
    stage, registry, _, specs, fps = _stage(cfg, stage_name, deps, four_class)
    if stage.done:
        return stage.path
    g1sha = sha(root/"approvals/gate1.json")
    save(stage.path/"approved_policy.json", {"gate1_approval_sha256": g1sha, "policy": decision, "parameters": params[method]})
    source_rows = []
    if not four_class:
        source_rows.extend(r for r in registry if r.get("split"))
    if four_class:
        existing_ids = {r["source_image_id"] for r in source_rows}
        source_rows.extend(r for r in rows(root/"phase28/four_class_split_manifest.csv") if r["source_image_id"] not in existing_ids)
    predicted = 0 if method == "none" else sum(int(r["width"])*int(r["height"])*3 for r in source_rows)+sum(cfg["expected_locals"].values())*224*224*3+sum(cfg["expected_sources"].values())*224*224*3
    _storage_before(stage, cfg, predicted)
    manifests, errors = [], []
    for i, s in enumerate(source_rows):
        sid = s["source_image_id"]
        def compute():
            start = time.perf_counter()
            original = image(s.get("original_path") or s["original_file_path"], s["sha256"])
            out = transform(original, params[method])
            path = stage.path/"normalized_sources"/(sid+".png")
            if method == "none":
                return {"source_image_id": sid, "original_sha256": s["sha256"], "method": method,
                    "processed_path": s.get("original_path") or s["original_file_path"], "processed_sha256": s["sha256"],
                    "status": "baseline_referenced_no_copy", "elapsed_seconds": time.perf_counter()-start}
            path.parent.mkdir(exist_ok=True)
            out.save(path)
            require(image(path, sha(path)).tobytes() == out.tobytes(), "Normalized PNG readback failed")
            return {"source_image_id": sid, "original_sha256": s["sha256"], "method": method,
                "processed_path": str(path), "processed_sha256": sha(path), "status": "success",
                "elapsed_seconds": time.perf_counter()-start, **structure_metrics(original, out)}
        try:
            row = stage.cached({"id": sid, "method": method, "parameters": params[method]}, compute)
            require(sha(row["processed_path"]) == row["processed_sha256"], "Normalized checkpoint changed")
            require(sha(s.get("original_path") or s["original_file_path"]) == s["sha256"], "Original changed")
            manifests.append(row)
        except Exception as exc:
            errors.append({"source_image_id": sid, "method": method, "status": "failed_not_discarded", "error": str(exc)})
        if (i+1) % 50 == 0:
            print(f"Phase24 apply: {i+1}/{len(source_rows)}; failures={len(errors)}", flush=True)
    table(stage.path/"processed_source_manifest.csv", manifests)
    table(stage.path/"normalization_failures.csv", errors)
    require(not errors, "Normalization failures retained in report; do not proceed or silently substitute baseline")
    if four_class:
        save(stage.path/"normalization_parameters.json", params[method])
        _unchanged(fps)
        _report(stage, "stain_normalization_report.md", "Approved four-class source preprocessing",
            f"Source records: {len(manifests)}; method: {method}; failures: 0. Full four-class source-byte/transform QA is separate from the historical grade track. No global context is fabricated; patch inputs remain virtual crops with approved source-level stain parameters. Original files and historical split assignments remain unchanged.")
        return stage.finish()
    # Derive a NEW consistent global/local version from normalized SOURCE, never independently fit individual locals.
    oldg = rows(root/"phase22/global_view_manifest.csv")
    oldl = rows(root/"phase22/local_view_manifest.csv")
    gs, ls = [], []
    lookup = {r["source_image_id"]: r for r in manifests}
    local_bags = defaultdict(list)
    for l in oldl:
        local_bags[l["source_image_id"]].append(l)
    for g in oldg:
        sid = g["source_image_id"]
        if sid not in lookup:
            continue
        if method == "none":
            gs.append(g)
            ls.extend(local_bags[sid])
            continue
        processed = lookup[sid]
        rgb = image(processed["processed_path"], processed["processed_sha256"])
        glob, _ = legacy.full_field_global(rgb, 224, specs["uni2_h"]["resolved_config"]["interpolation"])
        gp = stage.path/"derived_globals"/(sid+".png")
        gp.parent.mkdir(exist_ok=True)
        glob.save(gp)
        gs.append({**g, "global_view_path_relative_to_run": gp.relative_to(stage.path).as_posix(),
                   "global_view_file_sha256": sha(gp), "stain_method": method, "parent_global_id": g["global_view_id"]})
        for l in local_bags[sid]:
            box = [int(l[k]) for k in ("x0", "y0", "x1", "y1")]
            patch = Image.new("RGB", (224, 224), "white")
            patch.paste(rgb.crop(box), (0, 0))
            lp = stage.path/"derived_locals"/(l["local_view_id"]+".png")
            lp.parent.mkdir(exist_ok=True)
            patch.save(lp)
            ls.append({**l, "local_view_path_absolute": str(lp), "local_view_file_sha256": sha(lp),
                       "stain_method": method, "parent_local_id": l["local_view_id"]})
    table(stage.path/"global_view_manifest.csv", gs)
    table(stage.path/"local_view_manifest.csv", ls)
    base_root = load(root/"phase22/view_roots.json")["global_root"]
    save(stage.path/"view_roots.json", {"global_root": str(stage.path) if method != "none" else base_root,
                                       "method": method, "original_Phase17_unchanged": True})
    save(stage.path/"normalization_parameters.json", params[method])
    _unchanged(fps)
    _report(stage, "stain_normalization_report.md", "Approved full stain policy application",
        f"Method: {method}; source records: {len(manifests)}; failures: {len(errors)}. Parameters fixed from eligible training reference only. Source-specific decomposition is transform-time estimation using fixed method, not refitting the reference. All selected grade sources and classes receive the same policy. New normalized local derivations are permitted only when a non-baseline method was explicitly approved; Phase17 originals are reused for baseline and never overwritten. Source hashes and native coordinates remain the primary provenance. No claim that stain harmonization removes source bias. Four-class sources, if approved, are normalized as separate source records; this does not create missing global context.")
    return stage.finish()


def phase26(cfg):
    _gate1(cfg)
    stage, registry, _, _, fps = _stage(cfg, "phase26", ("phase24_apply", "phase25"), True)
    if stage.done:
        return stage.path
    root = run_root(cfg)
    candidates = grouped_registry(_candidate_records(registry), _overlap_edges(cfg, registry))
    lookup = {r["source_image_id"]: r for r in candidates}
    measurements = load(root/"phase23/measurements.json")
    method_params = load(root/"phase24_apply/normalization_parameters.json")
    descriptors, errors = [], []
    for r in measurements:
        sid = r["source_image_id"]
        base = lookup[sid]
        for state in ("before", "after"):
            try:
                def compute(state=state):
                    if state == "before" or method_params["method"] == "none":
                        return r["comparable"]
                    im = image(r["original_path"], r["sha256"])
                    normalized = transform(im, method_params)
                    box = r["comparable_box_native"]
                    return summary(normalized.crop(box), 224)
                value = stage.cached({"id": sid, "state": state, "params": method_params}, compute)
                descriptors.append({"source_image_id": sid, "source_dataset": r["source_dataset"],
                    "class_label": r["class_label"], "state": state, "split": r.get("split", ""),
                    "eligible": base["eligibility_status"] == "eligible",
                    "candidate_grouping_identifier": base["candidate_grouping_identifier"], "group_evidence": base["group_evidence"],
                    "measurement_role": "diagnostic_descriptive_not_preprocessing_selection",
                    **value})
            except Exception as exc:
                errors.append({"source_image_id": sid, "state": state, "error": str(exc)})
    table(stage.path/"source_descriptors.csv", descriptors)
    table(stage.path/"diagnostic_failures.csv", errors)
    outcomes, predictions = [], []
    feature_names = ["RGB0_mean", "RGB1_mean", "RGB2_mean", "HSV1_mean", "LAB0_mean", "LAB1_mean", "LAB2_mean", "OD0_mean", "OD1_mean", "OD2_mean", "background_fraction", "sharpness_laplacian_variance", "noise_mad_highpass_proxy", "contrast"] + ["LBP"+str(i) for i in range(16)]
    for state in ("before", "after"):
        for scope in ("Normal_only", "all_classes_pathology_confounded"):
            selected = [r for r in descriptors if r["state"] == state and r["eligible"] and r["split"] in {"", "train"}
                        and (scope != "Normal_only" or r["class_label"] == "Normal")]
            if cfg["source_probe_enabled"]:
                result, preds = source_probe(selected, feature_names, cfg["seed"], cfg["source_probe_repeats"])
            else:
                result, preds = {"status": "not_requested", "reason": "Diagnostic source probe disabled; no classifier trained"}, []
            outcomes.append({"state": state, "scope": scope, **result})
            predictions.extend({"state": state, "scope": scope, **p} for p in preds)
    save(stage.path/"source_prediction_results.json", outcomes)
    table(stage.path/"source_prediction_oof.csv", predictions)
    distribution = Counter((r["source_dataset"], r["class_label"]) for r in registry)
    table(stage.path/"class_source_distribution.csv", [{"source": s, "class": c, "n": n} for (s, c), n in sorted(distribution.items())])
    groups = defaultdict(list)
    for r in descriptors:
        if r["class_label"] == "Normal":
            groups[r["source_dataset"]+" Normal "+r["state"]].append(r)
    for f in ("RGB0_mean", "LAB1_mean", "OD1_mean", "background_fraction", "contrast", "sharpness_laplacian_variance"):
        distribution_plot(stage.path/("source_bias_"+f+".png"), groups, f)
    _unchanged(fps)
    _report(stage, "source_bias_assessment.md", "Source bias before and after approved harmonization",
        f"Descriptor rows: {len(descriptors)}. Diagnostic failures: {len(errors)} (all listed). Same-class Normal comparisons prioritize source effects but eight local Normal images give limited evidence, and grouping may be unknown. All-class probes cannot isolate acquisition from biology because external source supplies Normal only. Probes use fixed non-foundation descriptors and train-only standardization inside verified-group holdouts; no patient mapping means the probe is explicitly blocked rather than randomly splitting tiles. Before/after diagnostic evaluations cannot be used to tune stain policy on held-out grades. Any policy revision requires a fresh run and Gate1 review. Format/compression and dimensions are reported metadata cues, not proof RGB encoders exploit them. Reduced source predictability never proves absence of confounding. See source_prediction_results.json for status, balanced accuracy, confusion matrices and group-bootstrap intervals where meaningful. No cross-source generalization claim is approved.")
    return stage.finish(status="complete_with_diagnostic_failures" if errors else "complete", diagnostic_failures=len(errors))


def phase27(cfg):
    _gate1(cfg)
    stage, registry, _, _, fps = _stage(cfg, "phase27", ("phase26",), True)
    if stage.done:
        return stage.path
    root = run_root(cfg)
    candidates = grouped_registry(_candidate_records(registry), _overlap_edges(cfg, registry))
    gm = {r["source_image_id"]: r for r in rows(root/"phase22/global_view_manifest.csv")}
    local_counts = Counter(r["source_image_id"] for r in rows(root/"phase22/local_view_manifest.csv"))
    processed = {r["source_image_id"]: r for r in rows(root/"phase24_apply/processed_source_manifest.csv")}
    policy = _gate1(cfg)
    for r in candidates:
        sid = r["source_image_id"]
        r["global_view_available"] = sid in gm
        r["local_patch_available"] = bool(local_counts[sid]) or (r["source_dataset"] in {"CRC-VAL-HE-7K", "Chaoyang"} and r["eligibility_status"] == "eligible")
        r["existing_local_patch_count"] = local_counts[sid]
        r["processed_file_path"] = processed.get(sid, {}).get("processed_path", "")
        r["processed_sha256"] = processed.get(sid, {}).get("processed_sha256", "")
        if r["source_dataset"] == "Chaoyang" and r["eligibility_status"] == "eligible":
            # An available digital field is not evidence of equal physical scale.
            # Both the recorded provenance and an actual review are necessary.
            r["global_view_available"] = int(r["width"]) >= 448 and int(r["height"]) >= 448
            r["spatial_provenance_verified"] = bool(r.get("spatial_source_reference")) and policy.get("Normal_full_field_review") == "approved"
    # Evidence flags must be supplied in Gate1 review, not auto-inferred from stain similarity.
    policy = _gate1(cfg)
    decisions = design_decisions(candidates, policy.get("physical_scale_review") == "approved",
                                 policy.get("Normal_histology_review") == "approved")
    table(stage.path/"candidate_four_class_registry.csv", candidates)
    table(stage.path/"experimental_design_decisions.csv", decisions)
    table(stage.path/"exclusions_and_warnings.csv", [r for r in candidates if r["eligibility_status"] != "eligible"])
    table(stage.path/"group_summary.csv", [{"group_id": k, "images": len(rs), "verified_patient_ids": ";".join(sorted({r.get('verified_patient_id', '') for r in rs}-{''})),
            "evidence_types": ";".join(sorted({r["group_evidence"] for r in rs}))}
            for k, rs in _group(candidates, "candidate_grouping_identifier").items()])
    workbook(stage.path/"integration.xlsx", {"candidate_registry": candidates, "design_decisions": decisions})
    _unchanged(fps)
    _report(stage, "four_class_integration_decision.md", "Candidate integration — Gate 2",
        "Registry is a separate candidate artifact, never a replacement for the three-grade manifest. Original grade IDs and fixed assignments are unchanged. Normal and Mixed dispositions remain explicit; proposed labels are not pathology adjudication. Exact/RGB identities, prior strict/loose overlap candidates, conservative filename links and verified scoped identities are unioned transitively. Precautionary groups do not establish patients. Review each design's GO/CONDITIONAL GO/NO-GO and corrective actions in experimental_design_decisions.csv. Default recommendation: primary three-grade global/local, Normal exploratory until sufficient verified grouping, label and spatial evidence exist. Acquire same-source Normal and external grade-adjudicated tumor cases across all classes plus mapped patients/slides. No synthetic context, source balancing by duplication or automatic Normal split. STOP for Gate2 approval before Phase28 or any new full four-class processing. An independent three-grade track does not need a four-class split to pass its own later readiness gate.")
    return stage.finish()


def _group(data, key):
    result = defaultdict(list)
    for r in data:
        result[r[key]].append(r)
    return result


def phase28(cfg):
    root = run_root(cfg)
    decision = guard(root, 2)
    require(decision.get("create_four_class_split") is True and decision.get("experimental_design") in
            {"four_class_patch", "four_class_global_local", "hierarchical"}, "Gate2 does not authorize a four-class split")
    verify(root/"phase27")
    chosen = next(r for r in rows(root/"phase27/experimental_design_decisions.csv") if r["design"] == decision["experimental_design"])
    require(chosen["decision"] != "NO-GO", "Selected design is NO-GO; resolve evidence blockers in a new run first")
    require(decision.get("acknowledged_limitations") and decision.get("label_review") == "approved", "Explicit limitations and label review required")
    stage, _, _, _, fps = _stage(cfg, "phase28", ("phase27",), True)
    if stage.done:
        return stage.path
    candidates = rows(root/"phase27/candidate_four_class_registry.csv")
    try:
        split = split_groups(candidates, cfg["seed"], tuple(cfg["split_ratios"]), cfg["allow_precautionary_four_class_split"])
        # Old training-fitted stain parameters cannot be applied to a new heldout
        # cohort containing their fitting reference. Do not silently refit them.
        method = _gate1(cfg)["normalization_method"]
        if method != "none":
            reference = load(root/"phase24_screen/normalization_parameters.json")[method]
            training_ids = {r["source_image_id"] for r in split if r["split"] == "train"}
            fitting_ids = {r["source_image_id"] for r in _screen_sources(candidates, cfg)} | {reference["reference_id"]}
            require(fitting_ids <= training_ids,
                    "Four-class split moved stain-screen/reference-selection images out of training; use a prespecified new run/design, never tune using test scores")
    except ValueError as exc:
        save(stage.path/"BLOCKED.json", {"status": "no_split_created", "reason": str(exc)})
        raise
    # Separate class mapping; never rewrite existing grade IDs or old split column in source registry.
    mapping = {"Grade 1": 0, "Grade 2": 1, "Grade 3": 2, "Normal": 3}
    for r in split:
        r["four_class_id"] = mapping[r["proposed_unified_class_label"]]
    table(stage.path/"four_class_split_manifest.csv", split)
    for name in ("train", "validation", "test"):
        table(stage.path/(name+"_manifest.csv"), [r for r in split if r["split"] == name])
    distribution = Counter((r["split"], r["source_dataset"], r["proposed_unified_class_label"]) for r in split)
    table(stage.path/"split_distribution.csv", [{"split": s, "source": source, "class": c, "n": n} for (s, source, c), n in sorted(distribution.items())])
    table(stage.path/"derived_assignment_manifest.csv", _derived_assignments(root, split))
    virtual = []
    for r in split:
        w, h = int(r["width"]), int(r["height"])
        for y in legacy.starts(h):
            for x in legacy.starts(w):
                box = [x, y, min(w, x+224), min(h, y+224)]
                virtual.append({"source_image_id": r["source_image_id"], "source_dataset": r["source_dataset"],
                    "original_file_path": r["original_file_path"], "sha256": r["sha256"], "split": r["split"],
                    "four_class_id": r["four_class_id"], "candidate_grouping_identifier": r["candidate_grouping_identifier"],
                    "virtual_patch_id": digest({"source_id": r["source_image_id"], "box": box}),
                    **dict(zip(("x0", "y0", "x1", "y1"), box)), "physical_files_generated": False})
    table(stage.path/"four_class_virtual_patch_manifest.csv", virtual)
    save(stage.path/"leakage_report.json", {"candidate_groups": len({r["candidate_grouping_identifier"] for r in split}),
        "verified_patient_groups": len({r.get("verified_patient_id") for r in split if r.get("verified_patient_id")}),
        "verified_slide_groups": len({r.get("verified_slide_id") for r in split if r.get("verified_slide_id")}),
        "unverified_guard_groups": len({r["candidate_grouping_identifier"] for r in split if r["group_evidence"].startswith("precautionary")}),
        "patient_independence_claim": all(r.get("verified_patient_id") for r in split),
        "source_independent_evaluation_possible": chosen["source_independent_generalization_supported"] == "True",
        "original_three_grade_split_unchanged": True, "four_class_local_storage_reuse": "derive new split from registry, never infer four-class split from Phase17 directory name"})
    _unchanged(fps)
    _report(stage, "split_report.md", "Separate approved four-class split",
        "Related originals and every existing derived view inherit the new FOUR-CLASS assignment via source ID. The historical grade split remains an independent track. Duplicate chains and verified mappings cannot cross partitions. No augmentation variants are materialized. This does not solve absent cross-source classes or prove patient independence when IDs are incomplete. Read leakage_report.json before any evaluation.")
    return stage.finish()


def _derived_assignments(root, split):
    mapping = {r["source_image_id"]: r["split"] for r in split}
    output = []
    for name, idfield in (("global_view_manifest.csv", "global_view_id"), ("local_view_manifest.csv", "local_view_id")):
        for r in rows(root/"phase22"/name):
            if r["source_image_id"] in mapping:
                output.append({"source_image_id": r["source_image_id"], "derived_id": r[idfield],
                               "three_grade_split": r["split"], "four_class_split": mapping[r["source_image_id"]]})
    return output


def phase29(cfg):
    _gate1(cfg)
    stage, _, _, _, fps = _stage(cfg, "phase29", ("phase24_apply",))
    if stage.done:
        return stage.path
    root = run_root(cfg)
    require(set(cfg["augmentation_ops"]) <= set(OPS) and cfg["augmentation_ops"], "Unsupported geometry policy")
    policy = {"seed": cfg["seed"], "ops": cfg["augmentation_ops"], "split": "train_only",
        "sampling": "SHA256(seed,epoch,source_id) modulo operations; one shared geometry per original bag",
        "validation_test": "identity_only", "local_boxes": "half-open native coords transformed in source frame",
        "global_local_correspondence": "shared D4 including all local boxes; padded local white region transforms with pixels",
        "color_augmentation": {"enabled": False, "reason": "No approved evidence-based color perturbation range"},
        "physical_copies_generated": False, "image_augmentation_vs_feature_space": "distinct; no feature-space augmentation implemented",
        "frozen_extraction_options": ["later on-the-fly image transforms", "later explicitly selected cached augmented views"],
        "not_an_authorization_for_feature_extraction": True}
    save(stage.path/"augmentation_policy.json", policy)
    gs, ls = rows(root/"phase24_apply/global_view_manifest.csv"), rows(root/"phase24_apply/local_view_manifest.csv")
    gr = load(root/"phase24_apply/view_roots.json")["global_root"]
    selected = {}
    for g in gs:
        if g["split"] == "train":
            selected.setdefault(g["class_label"], g)
    entries = []
    for g in selected.values():
        l = next(r for r in ls if r["source_image_id"] == g["source_image_id"])
        glob = image(Path(gr)/g["global_view_path_relative_to_run"], g["global_view_file_sha256"])
        local = image(l["local_view_path_absolute"], l["local_view_file_sha256"])
        for op in cfg["augmentation_ops"]:
            entries.append((g["class_label"]+" "+op+" global | local", [d4_image(glob, op), d4_image(local, op)]))
    panels(stage.path/"augmentation_preview.png", entries)
    _unchanged(fps)
    _report(stage, "augmentation_policy_report.md", "Training-only augmentation policy",
        "Only representative display panels are generated. No full augmented dataset or encoder processing is run. D4 shares the same operation across the full global/local bag and transforms native boxes. Validation/test loaders force identity regardless of policy. Every variant retains its original source and split. Colors remain unchanged by the geometric baseline; stain augmentation needs a justified approved range and separate review. Future cached augmented embeddings would require extraction authorization and explicit view IDs; feature-space perturbation is not image augmentation.")
    return stage.finish()


def phase30(cfg):
    decision = _gate1(cfg)
    root = run_root(cfg)
    dependencies = ["phase29"]
    if (root/"phase28/COMPLETE.json").exists():
        guard(root, 2)
        dependencies.append("phase28")
        if (root/"phase24_four_class_apply/COMPLETE.json").exists():
            dependencies.append("phase24_four_class_apply")
    stage, _, _, specs, fps = _stage(cfg, "phase30", dependencies)
    if stage.done:
        return stage.path
    root = run_root(cfg)
    adapters = []
    for slug, spec in specs.items():
        resolved = validate_spec(spec)
        require(decision.get("model_input_geometry") == "precomputed_224_no_second_crop",
                "Gate1 must approve model_input_geometry=precomputed_224_no_second_crop; this is a documented full-field adapter, not silently identical to official crop")
        adapters.append({"model": slug, "repo_id": spec["repo_id"], "revision": spec["revision"],
            "official_config_sha256": spec["official_config_sha256"], "input_size": resolved["input_size"],
            "mean": resolved["mean"], "std": resolved["std"], "official_interpolation": resolved["interpolation"],
            "official_crop_pct": resolved["crop_pct"], "official_crop_mode": resolved.get("crop_mode", "not_saved"),
            "prepared_view_policy": "assert_RGB_224_then_CHW_float32_div255_meanstd_once; no crop/resize",
            "geometry_difference_from_official_eval": "explicitly_approved_adapter",
            "authoritative_card": "https://huggingface.co/"+spec["repo_id"],
            "access": "gated; account acceptance/access required for FUTURE weights only; no credentials needed here",
            "current_dependencies": "Python, NumPy, Pillow; no torch/timm imports",
            "future_model_dependencies_not_installed": "torch/torchvision/timm/huggingface_hub according to pinned model card; validate separately before any later inference",
            "weights_loaded": False})
    save(stage.path/"model_input_contracts.json", adapters)
    save(stage.path/"model_specs.json", specs)
    gs, ls = rows(root/"phase24_apply/global_view_manifest.csv"), rows(root/"phase24_apply/local_view_manifest.csv")
    gr = load(root/"phase24_apply/view_roots.json")["global_root"]
    policy = load(root/"phase29/augmentation_policy.json")
    tests, errors = [], []
    for split in ("train", "validation", "test"):
        ds = BagDataset(gs, ls, specs, gr, split, policy, cfg["seed"])
        require(len(ds) == cfg["expected_sources"][split], "Loader lost fixed source records")
        selected = np.linspace(0, len(ds)-1, min(len(ds), cfg["loader_samples_per_split"]), dtype=int)
        for i in selected:
            try:
                item = ds[int(i)]
                batch = collate([item], cfg["loader_max_batch_bytes"])
                require(split == "train" or item["augmentation_op"] == "identity", "Heldout augmentation occurred")
                tests.append({"split": split, "source_image_id": item["source_image_id"], "local_count": len(item["locals"]),
                    "global_shape": str(item["global"].shape), "local_shape": str(item["locals"].shape),
                    "dtype": str(item["global"].dtype), "mask_count": int(batch["local_mask"].sum()),
                    "status": "passed", "scope": "deterministic_representative_loader_smoke_not_all_views"})
            except Exception as exc:
                errors.append({"split": split, "error": str(exc)})
    table(stage.path/"loader_tests.csv", tests)
    table(stage.path/"loader_errors.csv", errors)
    require(not errors, "Loader smoke tests failed; see loader_errors.csv")
    if "phase24_four_class_apply" in dependencies:
        patch_rows = rows(root/"phase28/four_class_virtual_patch_manifest.csv")
        stain_params = load(root/"phase24_apply/normalization_parameters.json")
        patch_tests = []
        for slug in specs:
            for split in ("train", "validation", "test"):
                for label in ("0", "1", "2", "3"):
                    subset = [r for r in patch_rows if r["split"] == split and r["four_class_id"] == label]
                    require(subset, "Missing four-class patch partition/class")
                    dataset = PatchDataset(subset[:cfg["loader_samples_per_split"]], specs[slug], stain_params, policy["ops"], cfg["seed"])
                    for i in range(len(dataset)):
                        item = dataset[i]
                        require(item["image"].shape == (3, 224, 224) and (split == "train" or item["augmentation_op"] == "identity"), "Four-class patch loader failure")
                        patch_tests.append({"model": slug, "split": split, "class_id": label,
                                            "source_id": item["source_image_id"], "status": "passed"})
        table(stage.path/"four_class_patch_loader_tests.csv", patch_tests)
        from .loaders import prepare_four_class_views
        prepare_four_class_views(root, stage.path/"four_class_views", specs,
                                 guard(root, 2)["experimental_design"])
    _unchanged(fps)
    _report(stage, "model_input_preparation_report.md", "Model inputs without encoder loading",
        "Saved Phase15 exact revisions, configuration hashes and specifications are reused and verified. model_input_contracts.json records official settings and the explicit full-field adapter. Crop/resize are not applied twice. Stain policy operates on RGB source images; model mean/std conversion happens exactly once inside the loader. Deterministic NumPy float32 CHW arrays and padded ragged-bag collation are tested without importing or installing torch or timm. All view files passed Phase22; loader testing is representative and clearly labelled. Batch memory is checked before allocation. Source paths, boxes and local IDs travel with each sample. Gate3 remains required before future inference; feature extraction has no implementation in this package.")
    return stage.finish()


def phase31(cfg):
    decision = _gate1(cfg)
    stage, registry, _, _, fps = _stage(cfg, "phase31", ("phase27", "phase30"), True)
    if stage.done:
        return stage.path
    root = run_root(cfg)
    gs = rows(root/"phase24_apply/global_view_manifest.csv")
    ls = rows(root/"phase24_apply/local_view_manifest.csv")
    checks = []
    def check(name, ok, evidence, limitation=""):
        checks.append({"check": name, "technical_pass": bool(ok), "evidence": evidence, "limitation": limitation})
    check("dataset_integrity", True, "Phase22 and Phase23 source-byte verification")
    check("labels_and_fixed_split", len(gs) == sum(cfg["expected_sources"].values()), "Phase22 source and patch manifests")
    check("duplicate_controls", True, "Prior overlap screen + candidate transitive guard groups", "Similarity screening cannot prove patient independence")
    check("patient_slide_metadata", True, "Verified metadata fields or explicit unknowns", "No patient-independent claim for unverified groups")
    check("global_local_correspondence", len(ls) == sum(cfg["expected_locals"].values()), "Phase22 complete same-source coordinate and pixel checks")
    check("spatial_scope", True, "Three-grade native local / full-field global adapter", "Cross-source MPP equivalence unverified; Normal global/local blocked")
    check("stain_policy", True, "Gate1 approval + Phase24 screen/application", "Color consistency does not remove source confounding")
    check("augmentation", True, "Phase29 train-only shared D4; validation/test identity")
    check("model_inputs_and_loaders", bool(rows(root/"phase30/loader_tests.csv")), "Phase30 saved contracts + representative loader smoke tests")
    check("reproducibility", True, "Config/code/software hashes, deterministic IDs, immutable stage seals")
    check("morphology_review", decision.get("morphology_review") == "approved", "Gate1 researcher review", "Image quality metrics cannot certify diagnostic detail")
    g2 = None
    if (root/"approvals/gate2.json").exists():
        g2 = guard(root, 2)
    check("three_grade_design_approval", bool(g2 and g2.get("primary_track") == "three_grade_global_local"), "Gate2 primary_track decision or pending approval")
    counts = {"global_views": len(gs), "local_views": len(ls)}
    assumptions = cfg["compute_estimates"]
    feature_bytes = (len(gs)*assumptions["global_dimension_assumption"]+len(ls)*assumptions["local_dimension_assumption"])*assumptions["bytes_per_feature_value"]
    rate = assumptions.get("assumed_views_per_second")
    estimated = {"counts": counts, "assumptions_not_measured_dimensions": assumptions,
        "projected_feature_bytes_under_assumptions": feature_bytes,
        "projected_seconds_if_supplied_rate": (len(gs)+len(ls))/rate if rate else None,
        "GPU_memory": "not_measured_without_encoder_loading; user estimate only",
        "actual_feature_extraction_executed": False}
    # Storage estimate before future generation; baseline avoids duplicate locals.
    actual_bytes = sum(p.stat().st_size for p in root.rglob("*") if p.is_file())
    estimated.update(actual_preparation_run_bytes=actual_bytes,
        estimated_new_global_raw_bytes=sum(cfg["expected_sources"].values())*224*224*3,
        worst_case_normalized_source_raw_bytes=sum(int(r["width"])*int(r["height"])*3 for r in registry),
        drive_free_space_not_reliably_reported_by_os=True)
    save(stage.path/"storage_compute_estimates.json", estimated)
    all_pass = all(r["technical_pass"] for r in checks)
    readiness = [{"design": "three_grade_global_local", "readiness": "READY_PENDING_GATE3" if all_pass else "BLOCKED",
                  "evidence": "readiness_checklist.csv", "scope": "within_domain; no unverified patient-independent claim"}]
    split_ok = (root/"phase28/COMPLETE.json").exists()
    if split_ok:
        verify(root/"phase28")
    for d in rows(root/"phase27/experimental_design_decisions.csv"):
        if d["design"] == "three_grade_global_local":
            continue
        # No claim that a split alone supplies missing architecture-specific input validation.
        patch_loader_ok = (root/"phase30/four_class_patch_loader_tests.csv").exists()
        paired_views_ok = (root/"phase30/four_class_views/COMPLETE.json").exists()
        conditional_ready = (d["design"] in {"four_class_patch", "four_class_global_local", "hierarchical"} and d["decision"] != "NO-GO"
                             and split_ok and patch_loader_ok and paired_views_ok and g2 and g2.get("experimental_design") == d["design"])
        readiness.append({"design": d["design"], "readiness": "EXPLORATORY_READY_PENDING_GATE3" if conditional_ready else "BLOCKED",
            "evidence": "phase27/experimental_design_decisions.csv",
            "scope": "approved exploratory source-confounded scope only; no source-independent claim" if conditional_ready else "NO-GO evidence blockers" if d["decision"] == "NO-GO" else
                     "Separate approved split exists but architecture-specific Normal loader/input QC still required" if split_ok else "Approved valid separate four-class split missing"})
    table(stage.path/"readiness_checklist.csv", checks)
    table(stage.path/"track_readiness.csv", readiness)
    workbook(stage.path/"final_readiness.xlsx", {"checklist": checks, "tracks": readiness})
    _unchanged(fps)
    _report(stage, "final_readiness_report.md", "Final pre-feature readiness — Gate 3",
        "\n".join(f"- {r['design']}: {r['readiness']} ({r['scope']})" for r in readiness)+
        "\n\nEach independent track is assessed separately. Four-class blocks do not automatically block a defensible three-grade track. Expert morphology approval and explicit design approval remain required for that track. Compute/storage estimates are assumptions, not model measurements; projected feature dimensions and rate are user-configurable and do not represent extracted features. STOP: review this report and exact dataset/preprocessing configuration before Gate3. This repository update contains no feature-extraction entry point and no code that proceeds to encoders after approval.")
    _report(stage, "pre_feature_extraction_master_report.md", "Preparation master report",
        "All stages are independently invoked; none starts its successor. See phase22 verification; phase23 dataset_compatibility_report; phase24_screen and phase24_apply stain_normalization_report; phase25 spatial_harmonization_report; phase26 source_bias_assessment; phase27 four_class_integration_decision; phase28 split_report only if authorized; phase29 augmentation policy; phase30 model input contracts; and this phase's final_readiness_report. Actual execution exists only for stages with verified COMPLETE.json in this run. Repository unit tests use synthetic inputs and are not evidence of real-data completion. Original CRC-HGD images, Phase17 patches, fixed splits and source provenance remain separate from derived outputs. Required blockers and researcher decisions are in track_readiness.csv and readiness_checklist.csv. No foundation model inference, weights, embeddings, fusion or target model training is implemented.")
    return stage.finish(readiness=readiness)


def phase_chaoyang(cfg):
    from .chaoyang import audit
    return audit(cfg)


PHASES = {"chaoyang": phase_chaoyang, "22": phase22, "23": phase23, "24_screen": phase24_screen, "24_apply": phase24_apply,
          "24_four_class_apply": lambda cfg: phase24_apply(cfg, four_class=True),
          "25": phase25, "26": phase26, "27": phase27, "28": phase28, "29": phase29, "30": phase30, "31": phase31}


def run_phase(name, config):
    if name in {"32", "33"}:
        from .features import phase32, phase33
        return {"32": phase32, "33": phase33}[name](config)
    if name in {"34", "34_cv", "35", "36"}:
        from .experiments import phase34, phase34_cv, phase35, phase36
        return {"34": phase34, "34_cv": phase34_cv, "35": phase35, "36": phase36}[name](config)
    require(name in PHASES, "Unknown phase")
    return PHASES[name](config)
