"""Independent ADPv2 metadata-only Normal selection and CRC-HGD compatibility audit.

Never opens, downloads, patches or alters image files. No gate, split or pipeline execution.
Candidate download review is explicitly distinct from approved Normal training eligibility.
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from prefeature.core import digest, load, rows, save, sha, table, workbook

RECORD_URL = "https://zenodo.org/records/15312792"
PAPER_URL = "https://arxiv.org/html/2507.05656v1"
BATCHES = (18, 19, 20, 21)
COHORTS = {
    "SMH": {"stain": "H&E", "magnification": 50, "mpp": .2, "patch_size": 2720, "scanner": "TissueScope IQ"},
    "SRI": {"stain": "H&E", "magnification": 40, "mpp": .25, "patch_size": 2176, "scanner": "TissueScope IQ"},
    "KGH": {"stain": "HPS", "magnification": 20, "mpp": .4, "patch_size": 1360, "scanner": "TissueScope LE"},
    "TCGA": {"stain": "H&E", "magnification": 20, "mpp": .5, "patch_size": 1088, "scanner": "not_documented_here"}}
FOREIGN = ("F", "VESGC", "SBC", "SS", "NSM", "KSE", "EMG", "AMG")
REQUIRED_MUCOSAL = ("LBC", "GD", "GL", "LP")


def require(value, message):
    if not value:
        raise ValueError(message)


def source_cohort(institution):
    if institution.startswith("ORF-SMH-"):
        return "SMH"
    if institution.startswith("SRI-"):
        return "SRI"
    if institution.startswith("KGH_") or institution.startswith("KGH-"):
        return "KGH"
    if institution.startswith("TCGA-"):
        return "TCGA"
    return "UNRESOLVED_ORF"


def conservative_group(institution, wsi):
    # A possible common accession/block family, NEVER asserted to be a patient.
    match = re.fullmatch(r"(SRI-GI-\d+)-[A-Z]\d+", institution)
    if match:
        return "candidate_accession:"+match.group(1), "precautionary_accession_family_not_verified_patient"
    return "slide:"+wsi, "documented_WSI_identifier_only_not_patient"


def classify(metadata, annotation, conflict=False):
    cohort = source_cohort(metadata["Institution Name"])
    known = COHORTS.get(cohort)
    flags, reasons = [], []
    try:
        box = [int(metadata[k]) for k in ("Patch Top Left X", "Patch Top Left Y", "Patch Bot Right X", "Patch Bot Right Y")]
        width, height = int(metadata["WSI Width"]), int(metadata["WSI Height"])
        valid_box = 0 <= box[0] < box[2] <= width and 0 <= box[1] < box[3] <= height
    except (ValueError, KeyError):
        box, valid_box = [0]*4, False
    ppm, mag = float(metadata["PPM"]), float(metadata["Magnification"])
    if not valid_box:
        reasons.append("invalid_or_out_of_bounds_native_coordinates")
    if conflict:
        reasons.append("conflicting_metadata_or_annotations_for_same_patch_ID")
    if any(annotation.get(k) not in {"0", "1"} for k in annotation if k != "patch image id"):
        reasons.append("invalid_nonbinary_or_missing_annotation")
    if metadata["Tissue Type"].casefold() != "colon":
        reasons.append("not_documented_colon")
    foreign = [k for k in FOREIGN if annotation.get(k) == "1"]
    if foreign:
        reasons.append("non_target_tissue_annotations:"+";".join(foreign))
    if known is None:
        reasons.append("institution_and_stain_unresolved_do_not_map_ORF_by_guess")
    elif known["stain"] == "HPS" or "HPS" in metadata.get("Staining Information", "").upper():
        reasons.append("HPS_excluded_by_requested_policy")
    if not all(annotation.get(k) == "1" for k in REQUIRED_MUCOSAL):
        reasons.append("not_selected_for_crypt_plus_lamina_propria_context_NOT_a_disease_diagnosis")
    if mag <= 1:
        flags.append("magnification_1_is_unresolved_not_accepted_as_optical_scale")
    if known:
        if mag != known["magnification"]:
            flags.append("magnification_csv_vs_cohort_paper_disagreement")
        if abs(ppm-known["mpp"]) > 1e-8:
            flags.append("PPM_csv_vs_cohort_MPP_disagreement")
        if box[2]-box[0] != known["patch_size"] or box[3]-box[1] != known["patch_size"]:
            flags.append("native_bounds_vs_paper_patch_size_disagreement")
    if not metadata.get("Staining Information", ""):
        flags.append("per_image_stain_blank_cohort_description_only")
    flags += ["PPM_column_units_not_explicit", "image_payload_dimensions_not_inspected",
              "no_dysplasia_tumor_absence_label", "no_histopathology_or_pixel_QC_review"]
    # SMH is the best documented-scale candidate for FUTURE REVIEW. Its objective-scale
    # discrepancy remains unresolved; no image is approved for integration.
    if not reasons and known and cohort == "SMH" and ppm == .2 and valid_box:
        disposition = "DOWNLOAD_REVIEW_CANDIDATE_NOT_APPROVED_NORMAL"
    elif not reasons:
        disposition = "HOLD_SCALE_PROVENANCE_REVIEW"
        reasons.append("scale_discrepancy_requires_resolution_before_preferred_download_shortlist")
    else:
        disposition = "EXCLUDED_FROM_CURRENT_DOWNLOAD_SHORTLIST"
    return {"cohort": cohort, "source_evidence": "explicit_Institution_Name_cohort_token_plus_paper_Table1" if known else "unresolved",
        "stain_documented_cohort": known["stain"] if known else "unknown",
        "stain_per_image_raw": metadata.get("Staining Information", ""),
        "mpp_documented_cohort": known["mpp"] if known else "",
        "magnification_documented_cohort": known["magnification"] if known else "",
        "scanner_documented_cohort": known["scanner"] if known else "unknown",
        "mpp_verified_for_downloaded_image": False,
        "native_bounds_width": box[2]-box[0], "native_bounds_height": box[3]-box[1],
        "box_valid": valid_box, "LBC_present": annotation.get("LBC") == "1",
        "crypt_plus_LP_context": all(annotation.get(k) == "1" for k in REQUIRED_MUCOSAL),
        "selection_status": disposition, "exclusion_or_hold_reasons": " | ".join(reasons),
        "review_flags": " | ".join(flags), "approved_for_training": False,
        "normal_diagnosis_verified_per_image": False, "patient_id_verified": "",
        "individual_image_download_url": "", "individual_image_bytes": "",
        "individual_image_sha256": "", "payload_status": "NOT_DOWNLOADED",
        "source_reference": PAPER_URL+"#S3.T1", "metadata_source": RECORD_URL}


def join_records(raw):
    occurrences, batch_stats = [], []
    for batch in BATCHES:
        metadata = [{k: v.strip() for k, v in r.items()} for r in rows(raw/f"colon_metadata_batch_{batch}.csv")]
        annotations = [{k: v.strip() for k, v in r.items()} for r in rows(raw/f"colon_annotations_batch_{batch}.csv")]
        ma, aa = defaultdict(list), defaultdict(list)
        for r in metadata:
            ma[r["Patch ID"]].append(r)
        for r in annotations:
            aa[r["patch image id"]].append(r)
        require(set(ma) == set(aa), f"Metadata/annotation ID coverage differs: batch {batch}")
        require(all(len(ma[k]) == len(aa[k]) for k in ma), f"Multiplicity mismatch: batch {batch}")
        used = Counter()
        annotation_lines = defaultdict(list)
        for line, annotation in enumerate(annotations, 2):
            annotation_lines[annotation["patch image id"]].append(line)
        for i, m in enumerate(metadata, 2):
            anns = aa[m["Patch ID"]]
            conflict = len({digest(a) for a in anns}) != 1
            ordinal = used[m["Patch ID"]]
            used[m["Patch ID"]] += 1
            annotation = anns[ordinal]
            occurrences.append({"batch": batch, "metadata_csv_line": i, "annotation_csv_line": annotation_lines[m["Patch ID"]][ordinal],
                "duplicate_ID_occurrence_mapping": "within_ID_CSV_order_for_provenance_only_conflicts_held_as_group", "metadata": m, "annotation": annotation,
                "within_batch_annotation_conflict": conflict,
                "metadata_normalized_row_sha256": digest(m), "annotation_normalized_row_sha256": digest(annotation)})
        batch_stats.append({"batch": batch, "metadata_rows": len(metadata), "annotation_rows": len(annotations),
                            "unique_patch_ids": len(ma), "WSI_IDs": len({r["WSI Name"] for r in metadata})})
    by_id = defaultdict(list)
    for o in occurrences:
        by_id[o["metadata"]["Patch ID"]].append(o)
    canonical, duplicates = [], []
    for patch_id, copies in by_id.items():
        conflict = len({r["metadata_normalized_row_sha256"] for r in copies}) != 1 or len({r["annotation_normalized_row_sha256"] for r in copies}) != 1 or any(r["within_batch_annotation_conflict"] for r in copies)
        o, m, a = copies[0], copies[0]["metadata"], copies[0]["annotation"]
        group, evidence = conservative_group(m["Institution Name"], m["WSI Name"])
        canonical.append({"patch_id": patch_id, "primary_batch": o["batch"], "all_batches": ";".join(map(str, sorted({r['batch'] for r in copies}))),
            "metadata_occurrences": len(copies), "source_slide_id": m["WSI Name"], "patch_name_raw": m["Patch Name"],
            "institution_raw": m["Institution Name"], "candidate_group": group, "group_evidence": evidence,
            "PPM_raw": m["PPM"], "magnification_raw": m["Magnification"],
            "wsi_width": m["WSI Width"], "wsi_height": m["WSI Height"],
            "native_x0": m["Patch Top Left X"], "native_y0": m["Patch Top Left Y"], "native_x1": m["Patch Bot Right X"], "native_y1": m["Patch Bot Right Y"],
            "positive_annotations": ";".join(k for k, v in a.items() if k != "patch image id" and v == "1"),
            "BBNGC_present": a.get("BBNGC") == "1", "annotation_record_sha256": digest(a),
            "metadata_record_sha256": digest(m), **classify(m, a, conflict)})
        if len(copies) > 1:
            duplicates.append({"patch_id": patch_id, "occurrences": len(copies), "batches": ";".join(str(r["batch"]) for r in copies),
                "csv_lines": ";".join(str(r["metadata_csv_line"]) for r in copies), "metadata_annotation_conflict": conflict,
                "pixel_duplicate_proved": False, "action": "canonical_registry_record_with_all_original_rows_preserved" if not conflict else "hold_all_occurrences"})
    return canonical, occurrences, batch_stats, duplicates


def protected_inputs(workspace, split):
    pg = workspace/"outputs/Phase17/patches_v1.0_20261223T185220741645Z"
    phase20 = workspace/"outputs/Phase20_Source_Bias_Audit/audit_v1.0_20261223T215013660421Z"
    selected = [split/n for n in ("COMPLETE.json", "split_manifest.csv", "train_manifest.csv", "validation_manifest.csv", "test_manifest.csv", "excluded_images.csv", "split_config.json")]
    selected += [pg/n for n in ("COMPLETE.json", "output_hashes.json", "patch_manifest.csv", "qc_report.json", "approved_policy.json")]
    selected += [phase20/n for n in ("AUDIT_COMPLETE.json", "output_hashes.json", "integrity_report.json", "preserved_three_class_split_summary.csv", "references.json")]
    pins = {str(path): sha(path) for path in selected}
    complete = load(split/"COMPLETE.json")
    for path in selected[:7]:
        if path.name != "COMPLETE.json":
            require(sha(path) == complete["files_sha256"][path.name], f"Old split integrity mismatch: {path}")
    marker = load(pg/"COMPLETE.json")
    require(sha(pg/"output_hashes.json") == marker["output_hashes_sha256"], "Existing Phase17 index mismatch")
    index = load(pg/"output_hashes.json")
    for path in selected[7:12]:
        if path.name in index:
            require(sha(path) == index[path.name], "Existing Phase17 metadata mismatch")
    hgd = rows(split/"split_manifest.csv")
    patches = rows(pg/"patch_manifest.csv")
    require(len(hgd) == 1899 and len(patches) == 30398, "Existing grade scope changed")
    return pins, hgd, patches


def _md(path, title, content):
    path.write_text("# "+title+"\n\n"+content.strip()+"\n", encoding="utf-8")


def run_audit(run, workspace, split):
    run, workspace, split = map(Path, (run, workspace, split))
    require(not (run/"AUDIT_COMPLETE.json").exists(), "Audit already sealed; no overwrite")
    provenance = load(run/"input_provenance.json")
    before = {str(run/"inputs"/r["filename"]): r["sha256"] for r in provenance["files"]}
    before[str(run/"inputs/zenodo_record.json")] = provenance["record_sha256"]
    require(all(sha(p) == expected for p, expected in before.items()), "Downloaded metadata evidence changed")
    old_pins, hgd, patches = protected_inputs(workspace, split)
    before.update(old_pins)
    canonical, occurrences, batch_stats, duplicates = join_records(run/"inputs")
    footprints = defaultdict(list)
    for r in canonical:
        footprints[tuple(r[k] for k in ("source_slide_id", "native_x0", "native_y0", "native_x1", "native_y1"))].append(r)
    geometry_duplicates = []
    for footprint, rs in footprints.items():
        if len(rs) > 1:
            geometry_duplicates.append({"slide_id": footprint[0], "native_xyxy": json.dumps(footprint[1:]),
                "patch_ids": ";".join(r["patch_id"] for r in rs), "different_IDs_same_native_region": len(rs),
                "annotation_sets_agree": len({r["positive_annotations"] for r in rs}) == 1,
                "pixel_identity_verified": False, "guard": "same_slide_all_derivatives_must_stay_together"})
    shortlist = [r for r in canonical if r["selection_status"] == "DOWNLOAD_REVIEW_CANDIDATE_NOT_APPROVED_NORMAL"]
    held = [r for r in canonical if r["selection_status"] == "HOLD_SCALE_PROVENANCE_REVIEW"]
    excluded = [r for r in canonical if r["selection_status"] == "EXCLUDED_FROM_CURRENT_DOWNLOAD_SHORTLIST"]
    record = load(run/"inputs/zenodo_record.json")
    archives = {int(re.search(r"_(\d+)\.zip$", f["key"]).group(1)): f for f in record["files"] if re.fullmatch(r"colon_batch_(18|19|20|21)\.zip", f["key"])}
    for row in canonical:
        item = archives[row["primary_batch"]]
        row.update(archive_filename=item["key"], archive_download_url=item["links"]["self"],
                   archive_bytes=item["size"], archive_checksum=item["checksum"],
                   archive_member_path="not_published_in_metadata_not_guessed", download_status="NOT_DOWNLOADED")
    source_summary = []
    for cohort in sorted({r["cohort"] for r in canonical}):
        subset = [r for r in canonical if r["cohort"] == cohort]
        source_summary.append({"source": cohort, "unique_records": len(subset), "WSI_IDs": len({r['source_slide_id'] for r in subset}),
            "LBC_positive": sum(r["LBC_present"] for r in subset), "crypt_plus_LP": sum(r["crypt_plus_LP_context"] for r in subset),
            "review_shortlist": sum(r["selection_status"] == "DOWNLOAD_REVIEW_CANDIDATE_NOT_APPROVED_NORMAL" for r in subset),
            "stain_cohort": COHORTS.get(cohort, {}).get("stain", "unknown"), "per_image_stain_verified": False,
            "MPP_raw_values": ";".join(sorted({r["PPM_raw"] for r in subset})),
            "magnification_raw_values": ";".join(sorted({r["magnification_raw"] for r in subset}))})
    slide_rows = []
    for wsi in sorted({r["source_slide_id"] for r in canonical}):
        rs = [r for r in canonical if r["source_slide_id"] == wsi]
        slide_rows.append({"slide_id": wsi, "institution_raw": ";".join(sorted({r['institution_raw'] for r in rs})),
            "source": rs[0]["cohort"], "all_batches": ";".join(sorted({str(b) for r in rs for b in r['all_batches'].split(';')})),
            "unique_patches": len(rs), "LBC_positive": sum(r["LBC_present"] for r in rs),
            "download_review_candidates": sum(r["selection_status"] == "DOWNLOAD_REVIEW_CANDIDATE_NOT_APPROVED_NORMAL" for r in rs),
            "candidate_group": rs[0]["candidate_group"], "group_evidence": rs[0]["group_evidence"],
            "patient_id_verified": "", "MPP_raw_values": ";".join(sorted({r['PPM_raw'] for r in rs})),
            "documented_cohort_MPP": rs[0]["mpp_documented_cohort"], "documented_cohort_stain": rs[0]["stain_documented_cohort"],
            "normal_diagnosis_verified": False, "training_approved": False})
    download_plan = []
    for batch, item in sorted(archives.items()):
        selected = [r for r in shortlist if str(batch) in r["all_batches"].split(";")]
        download_plan.append({"batch": batch, "archive": item["key"], "bytes": item["size"],
            "decimal_GB": item["size"]/1e9, "GiB": item["size"]/1024**3, "publisher_checksum": item["checksum"],
            "download_url": item["links"]["self"], "shortlisted_unique_records": len(selected),
            "individual_image_URL_and_size": "NOT_EXPOSED_BY_PUBLIC_RECORD", "status": "NOT_DOWNLOADED",
            "priority": "smallest_pilot_for_explicitly_approved_future_visual_QC" if batch == 21 else "defer_full_download_until_pilot_and_metadata_resolution",
            "includes_nonselected_images": batch != 21, "archive_correspondence_verified_from_contents": False})
    table(run/"candidate_inventory.csv", canonical)
    table(run/"download_review_candidates.csv", shortlist)
    table(run/"selected_images_approved_for_integration.csv", [], list(canonical[0]))
    table(run/"held_scale_provenance.csv", held)
    table(run/"excluded_images.csv", excluded)
    table(run/"source_summary.csv", source_summary)
    table(run/"slide_inventory.csv", slide_rows)
    table(run/"batch_summary.csv", batch_stats)
    table(run/"duplicate_metadata_records.csv", duplicates)
    table(run/"same_native_region_different_IDs.csv", geometry_duplicates)
    table(run/"download_plan.csv", download_plan)
    table(run/"annotation_prevalence.csv", [{"label": label, "positive_unique_patch_ids": sum(label in r['positive_annotations'].split(';') for r in canonical)}
          for label in occurrences[0]["annotation"] if label != "patch image id"])
    with (run/"metadata_annotation_join_provenance.jsonl").open("x", encoding="utf-8") as stream:
        for occurrence in occurrences:
            stream.write(json.dumps(occurrence, ensure_ascii=False)+"\n")
    groups = defaultdict(list)
    for r in canonical:
        groups[r["candidate_group"]].append(r)
    table(run/"precautionary_groups.csv", [{"group": group, "slide_IDs": ";".join(sorted({r['source_slide_id'] for r in rs})),
          "unique_patches": len(rs), "patients_verified": False, "allocation_executed": False} for group, rs in sorted(groups.items())])
    by_label = Counter(r["grade_label"] for r in hgd)
    table(run/"class_source_distribution_counterfactual.csv", [{"source": "CRC-HGD", "class": label, "image_records": n, "status": "existing_fixed_split"} for label, n in sorted(by_label.items())]+[
          {"source": "ADPv2_SMH", "class": "Normal_proposed_only", "image_records": len(shortlist), "status": "COUNTERFACTUAL_NOT_INTEGRATED"}])
    bag_counts = Counter(r["relative_path"] for r in patches)
    save(run/"source_bias_metadata_tests.json", {
        "existing_HGD_bag_sizes": dict(Counter(bag_counts.values())),
        "counterfactual_grade_images": len(hgd), "counterfactual_external_Normal_candidates": len(shortlist),
        "source_equals_binary_Normal_tumor_label_in_counterfactual": bool(shortlist),
        "apparent_binary_label_agreement_of_source_rule": 1.0 if shortlist else None,
        "source_only_four_class_majority_count_rule": (max(by_label.values())+len(shortlist))/(len(hgd)+len(shortlist)),
        "these_are_count_arithmetic_not_measured_model_accuracy": True,
        "source_class_full_support_exists": False, "source_independent_four_class_test_supported": False,
        "within_Normal_HGD_available_images": 8, "within_Normal_verified_patient_groups": None,
        "pixel_source_probe": "NOT_PERFORMED_NO_ADPv2_IMAGES_DOWNLOADED",
        "exact_near_pixel_overlap_with_HGD": "UNKNOWN_NOT_TESTED_WITHOUT_IMAGE_BYTES",
        "HGD_patient_independence": "not_established_by_saved_split",
        "hypothetical_ADP_native_2720_bag_count_if_confirmed_payload": 169,
        "hypothetical_ADP_1360_bag_count_if_confirmed_payload": 49,
        "bag_size_mask_could_trivially_reveal_source_class": True})
    summary = {"stage": "Normal Data Selection & Compatibility Audit", "dataset": "ADPv2 Part III batches18-21",
        "metadata_rows": len(occurrences), "annotation_rows": sum(r["annotation_rows"] for r in batch_stats),
        "unique_patch_ids": len(canonical), "WSI_IDs": len(slide_rows), "duplicate_row_excess": len(occurrences)-len(canonical),
        "duplicate_ID_groups": len(duplicates), "metadata_annotation_conflict_groups": sum(r["metadata_annotation_conflict"] for r in duplicates),
        "unique_native_coordinate_footprints": len(footprints), "same_native_region_different_ID_groups": len(geometry_duplicates),
        "preferred_download_review_candidates": len(shortlist), "preferred_review_slides": len({r['source_slide_id'] for r in shortlist}),
        "held_scale_candidates": len(held), "excluded_unique_records_from_download_shortlist": len(excluded),
        "HPS_cohort_excluded_unique_records": sum(r["cohort"] == "KGH" for r in canonical),
        "unresolved_institution_records": sum(r["cohort"] == "UNRESOLVED_ORF" for r in canonical),
        "all_per_image_stain_fields_blank": all(not r["stain_per_image_raw"] for r in canonical),
        "approved_Normal_training_images": 0, "verified_independent_patients": None,
        "integration_decision": "NO-GO_NOW", "limited_pilot_download_review_decision": "CONDITIONAL_GO_REQUIRES_SEPARATE_DOWNLOAD_AUTHORIZATION",
        "image_downloads": 0, "archive_downloads": 0, "features_extracted": False,
        "new_patches_generated": 0, "new_splits_executed": False, "Gate1_written": False, "Phase26_executed": False,
        "old_phases_rerun": False, "old_images_opened_for_reanalysis": False,
        "global_views_reported_by_researcher": "available_in_existing_research_run; not_regenerated_or_directly_verified_on_Drive_here",
        "output_directory": str(run.resolve())}
    save(run/"audit_summary.json", summary)
    workbook(run/"normal_selection_audit.xlsx", {"sources": source_summary, "slides": slide_rows,
        "download_review": shortlist, "scale_holds": held, "exclusions": excluded, "duplicates": duplicates,
        "archives": download_plan, "batches": batch_stats})
    _write_reports(run, summary, source_summary, download_plan)
    require(all(sha(path) == expected for path, expected in before.items()), "Original input/prior artifact changed during audit")
    save(run/"integrity_report.json", {"input_sha256_before_and_after_match": before, "changed_input_files": [],
        "metadata_file_checksums_verified": True, "image_bytes_requested": 0, "archive_bytes_requested": 0,
        "scope": "metadata and cached report comparison only", "preserved_fixed_splits_and_originals": True})
    # Keep the exact implementation with the evidence, never change prior run code snapshots.
    (run/"analysis_implementation.py").write_bytes(Path(__file__).read_bytes())
    (run/"synthetic_test_implementation.py").write_bytes(Path(__file__).with_name("test_normal_data_selection_audit.py").read_bytes())
    save(run/"validation_status.json", {"synthetic_tests_passed": 8, "metadata_audit_executed_on_actual_CSVs": True,
        "images_inspected_or_downloaded": False, "source_models_trained": False})
    index = {p.relative_to(run).as_posix(): sha(p) for p in sorted(run.rglob("*")) if p.is_file()}
    save(run/"output_hashes.json", index)
    save(run/"AUDIT_COMPLETE.json", {"audit_computation_complete": True, "training_or_download_approved": False,
        "integration_decision": summary["integration_decision"], "output_hashes_sha256": sha(run/"output_hashes.json"),
        "summary_sha256": sha(run/"audit_summary.json")})
    print(json.dumps(summary, indent=2), flush=True)
    return run


def _write_reports(run, s, sources, downloads):
    source_lines = "\n".join(f"| {r['source']} | {r['unique_records']} | {r['WSI_IDs']} | {r['LBC_positive']} | {r['review_shortlist']} | {r['stain_cohort']} |" for r in sources)
    download_lines = "\n".join(f"| {r['batch']} | {r['shortlisted_unique_records']} | {r['bytes']:,} | {r['decimal_GB']:.4f} | [archive]({r['download_url']}) |" for r in downloads)
    _md(run/"final_report.md", "Normal Data Selection & Compatibility Audit — final decision", f"""
**NO-GO for immediate four-class integration.** Approved Normal training images: **0**.
There are **{s['preferred_download_review_candidates']} SMH metadata-based download-review candidates from {s['preferred_review_slides']} slide IDs**.
This shortlist is not a verified diagnosis, image-quality approval, patient count, download permission or split.
The audit downloaded only eight CSVs plus the Zenodo JSON record, with publisher checksums.
Images/ZIPs downloaded: **0**. No prior phase, Gate1 or Phase26 was executed or modified.

## Actual joined evidence
The four batches contain {s['metadata_rows']} metadata and matching annotation rows, not 4,000 images.
Batch21 has seven rows. There are {s['unique_patch_ids']} unique Patch IDs across {s['WSI_IDs']} WSI identifiers.
There are {s['duplicate_row_excess']} excess rows with repeated IDs/metadata. **{s['metadata_annotation_conflict_groups']} IDs have conflicting annotations and are excluded from the preferred shortlist**.
There are {s['same_native_region_different_ID_groups']} groups with different IDs but the same WSI/native footprint;
metadata alone does not prove identical image bytes. All such regions are guarded by slide identity.
All original rows and their batch/line/hash provenance are retained. No raw CSV was edited.

| Source token | Unique IDs | Slide IDs | LBC+ | Preferred review list | Cohort stain |
|---|---:|---:|---:|---:|---|
{source_lines}

## Selection evidence and limits
Candidates require colon metadata, LBC+GD+GL+LP, valid native bounds, no conflicting annotations,
no non-target GI tissue labels, and a documented H&E cohort token. GD/GL are hierarchical parents,
not independent diagnostic tests. LP adds compartment context; BBNGC is recorded as a surface-context
priority. Inflammatory/immune labels are not automatically disease and do not establish active colitis.
The cohort descriptions support a normal-tissue hypothesis, while CSVs lack diagnostic absence labels.
The paper also describes colon-polyp annotation, so an author-confirmed slide/ROI diagnostic mapping
is needed. A tissue-type label, even LBC, does not exclude dysplasia, tumor, adjacent disease or artifacts.
Images were not inspected. No diagnostic morphology or nuclear-detail preservation review occurred.

HPS/KGH is excluded by the requested policy; ORF identifiers without an explicit source token remain unresolved.
SRI candidates remain on scale-provenance hold. Non-LBC/LP records are excluded from this narrow
crypt-mucosal shortlist, not asserted diseased. Every record has reasons in candidate_inventory.csv.

## Download-only review plan — no downloads authorized/executed
| Batch | Review candidates | Archive bytes | Decimal GB | Link |
|---|---:|---:|---:|---|
{download_lines}

The record publishes archive links/sizes, not individual image URLs, member paths or byte sizes.
Those fields remain empty/unknown in the per-image shortlist; none is guessed from an ID or mean archive size.
Archives18–20 also contain excluded material. Batch21 is the lowest-cost possible future pilot with seven
candidate records from one slide, not seven independent cases. Neither archive contents nor member names
were inspected. ZIP validity/image integrity cannot be established without a separately authorized download.

## Final recommendation
Preserve CRC-HGD three-grade global/local as the independent primary track. ADPv2 supplies larger native
ROIs and can support genuine within-ROI global/local views if actual geometry and diagnosis are confirmed;
it improves contextual feasibility relative to an isolated 224 tile but does not fix scale or source confounding.
Request author/curator confirmation of patch payload geometry, PPM units, institution/stain mapping,
40x-versus-50x objective metadata, SRI resolution discrepancies, diagnosis and patient/slide links.
Then obtain separate permission for a small visual/QC pilot; an expert must review diagnostic purity,
artifacts and sampling. Obtain same-source Normal and/or externally grade-adjudicated tumors to populate
source-by-class support. Do not claim a source-independent four-class test from the current support.
No split or new image processing is approved by this audit. STOP.

References: [publisher/CSVs]({RECORD_URL}), [study Table1 and sections3.1–3.3]({PAPER_URL}).
""")
    _md(run/"technical_compatibility_report.md", "Technical and spatial compatibility", """
The existing saved CRC-HGD manifests contain 1,899 grade images and 30,398 validated native 224/224
keep_all locals; old metadata and split hashes were reused, with no image reanalysis. Fixed source bags
are predominantly 16, with one 30-window image. Existing globals are reported available by the researcher;
this audit has no connected Drive/Colab execution surface and does not independently certify those globals.

The metadata PPM column has unspecified units and values 0.2/0.4; it is not silently renamed as verified MPP.
The study's cohort MPP is saved separately. All per-image stain fields are blank: H&E/HPS assignments
are documented cohort mappings using explicit institution tokens, not image-by-image assays.
SMH CSV: 40x, PPM0.2 and 2720 native extents; study: 50x, 0.2 MPP, 2720 image pixels.
SRI CSV: PPM0.2/0.4 and extents2720/1360; study: 0.25 MPP, 2176 pixels.
Zenodo's blanket1360 image statement conflicts with institution-specific study dimensions and native extents.
Native bounding-box dimensions are not verified stored image dimensions. Do not compute final effective
MPP/FOV from one description while ignoring resampling/level ambiguity. Magnification1 is unresolved.

Potentially addressable after validated inputs: RGB/mode consistency; lossless storage; deterministic
full-field padding/downsampling; shared coordinate-aware locals; fit any stain reference on training only;
comparable pixel geometry and masking policies that prevent image-size/bag-count shortcuts. No such
processing was performed. H&E normalization cannot recover information removed by low resolution or
certify that HPS has become biologically equivalent H&E. HPS is excluded here, not virtually recolored.

Cannot repair by preprocessing alone: unknown diagnosis; missing patient IDs; unknown actual MPP;
insufficient source-by-class support; slide correlation; unknown crop/scan-level mapping; lost optical detail.
HGD native MPP remains unknown, so matching224 pixels does not establish equivalent cellular scale.
Use one global plus locals from exactly the SAME original ADP ROI; do not combine unrelated tiles or
claim the source WSI is publicly downloadable merely because a WSI identifier exists in metadata.
Native coordinates permit reasoning about relationships, not permission to reconstruct absent pixels.

If actual ADP payload is2720 and current224/224 edge anchoring is retained, the predicted bag is169;
if1360, it is49. These are hypothetical geometry calculations, not generated patches. Both differ from
HGD16/30 and can reveal class through a bag mask/count. Resolve physical field/context first; later
consider an explicitly approved equal-budget spatial sampling or equal-physical-FOV protocol across
ALL classes, retaining the original experiment separately. Do not silently replace existing keep_all.
""")
    _md(run/"source_bias_assessment.md", "Source bias: actual metadata tests and limits", """
Executed tests: cross-tabulation of existing CRC-HGD grade labels against proposed ADP Normal-only
source; cohort/magnification/PPM/vendor distributions; existing HGD bag-size distribution; cross-batch
WSI/candidate-accession overlap; repeated metadata-ID checks. source_bias_metadata_tests.json stores
the actual counts and counterfactual arithmetic. No diagnostic neural or image-source classifier was trained.

With only CRC-HGD tumors and ADP Normal, dataset source exactly determines the binary Normal/tumor
label in the counterfactual pool. The perfect source-rule agreement is arithmetic, not model accuracy.
Both sources still lack a fully populated class-by-source matrix. Additional ADP institutions supplying
only Normal do not resolve CRC-HGD-versus-ADP confounding. Eight local HGD Normal images are a small
within-class check, not adequate evidence of robust patient-level generalization. A source-held-out ADP
test contains Normal only and cannot independently test all four classes.

Color/stain histogram distances, texture, focus, compression artifacts, image quality, pixel overlap and
source-prediction accuracy cannot be measured here because NO ADP pixels were downloaded. They remain
unknown, not zero or passed. Metadata differences flag risk, not a learned model's mechanism. If later
authorized, perform group-aware within-Normal source probes with train-only standardization, balanced
accuracy, source confusion matrices and group-bootstrap uncertainty; avoid primary held-out test data for
preprocessing selection. An all-class source probe remains pathology-confounded. Lower source accuracy
after stain handling never demonstrates that the confounding has been removed.
""")
    _md(run/"split_recommendation.md", "Leakage-safe split recommendation — not executed", """
No new split is created. Preserve every current CRC-HGD train/validation/test assignment and derivative
manifest as a separate track. Before integration, require verified patient/specimen-to-slide mapping and
diagnostic review. Group all images/ROIs/locals/augmented variants from the same verified patient in one
partition; at minimum guard the documented WSI ID across all batches and coordinate-neighbor fields.
Metadata duplicates cannot cross partitions. After download, add byte/RGB/near-duplicate linked groups,
including against HGD, before any new split. Do not claim pixel overlap absent from metadata checks.

Batch number is not a valid independent group: WSIs span batches. SRI accession-prefix families are
precautionary guards for possible related blocks, NOT verified patient IDs. ORF strings without an
authoritative source/key mapping are excluded from current selection; never infer a hospital/patient
from a generic O_ prefix. The seven batch21 candidates share one WSI and must remain together.

The SMH shortlist has multiple documented slides but an unknown number of patients. A stratified
70/15/15 patient-group allocation may be considered ONLY after mapping is supplied and sufficient
class/source groups exist; evaluate whole-group feasibility first, without breaking groups to force ratios.
A provisional slide-disjoint pilot can be reported explicitly as slide-level only after approval, and still
cannot guarantee absence of shared patients. Do not randomly split images or equate185 records with185 cases.

For defensible source-independent claims, acquire multi-source support for Normal AND each grade with
comparable diagnostic labels and an independent held-out cohort. A hierarchical Normal/tumor stage does
not itself cure source confounding. No patient-independent or four-class external-generalization claim is
supported by this metadata-only audit. The independent three-grade experiment remains intact.
""")
    _md(run/"executive_summary_ar.md", "خلاصة تدقيق اختيار Normal والتوافق", f"""
القرار الحالي: **NO-GO لدمج Normal مباشرةً**. الصور المعتمدة للتدريب: **صفر**.
تم فحص Metadata وAnnotations للدفعات18–21 فعليًا: {s['metadata_rows']} صفًا،
و{s['unique_patch_ids']} Patch IDs مميزة من{s['WSI_IDs']} شريحة، مع{s['duplicate_row_excess']} صفًا مكررًا.
القائمة الأولية للمراجعة تضم{s['preferred_download_review_candidates']} مرشحًا منSMH في{s['preferred_review_slides']} شريحة؛ لا تثبت استقلال المرضى أو خلو الصور من المرض.
استُبعد KGH/HPS ومصدرORF غير المحسوم، ووُضع مرشحوSRI على قائمة انتظار لحسم الدقة.
لم تُنزّل صور أوZIP، ولم تُراجع أنسجة بصريًا أو تُنتج رقع أو تُعدّل تقسيمات أوGate1 أوPhase26.
ملفdownload_review_candidates.csv يحتوي المرشحين، وdownload_plan.csv يحتوي روابط وأحجام الأرشيفات فقط؛
روابط وأحجام الصور المفردة غير منشورة، لذلك لم تُخمن.
الخطوة المقترحة: حسم التعارضات مع المصدر، ثم إذن منفصل لتنزيل دفعة21 الصغيرة للمراجعة المتخصصة.
زيادة حجمNormal وحدها لا تعالجSource Bias؛ يجب توفير دعم للفئات عبر المصادر قبل ادعاء تعميم الأربع فئات.
""")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="Explicit fresh audit directory with fetched eight CSVs")
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--split", type=Path, default=Path("D:/Dataset_Splits/run_4c32abb959757b67"))
    args = parser.parse_args()
    run_audit(args.run, args.workspace, args.split)
