"""Append independent Colab cells; preserve all earlier notebook cells and embed exact source bytes."""
import base64
import hashlib
import io
import json
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def build():
    notebook_path = ROOT/"ColonCancer_Implementation.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    notebook["cells"] = [c for c in notebook["cells"] if not c.get("metadata", {}).get("prefeature_generated")]
    files = [ROOT/"phase21_multiscale.py", ROOT/"audit_crc_val_norm.py", ROOT/"test_prefeature.py", *sorted((ROOT/"prefeature").glob("*.py"))]
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for path in files:
            info = zipfile.ZipInfo(path.relative_to(ROOT).as_posix(), date_time=(2026, 12, 24, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, path.read_bytes())
    data = buffer.getvalue()
    fingerprint = hashlib.sha256(data).hexdigest()
    encoded = base64.b64encode(data).decode()
    def add(kind, text, id_):
        cell = {"cell_type": kind, "id": "prefeature-"+id_, "metadata": {"prefeature_generated": True}, "source": text.splitlines(keepends=True)}
        if kind == "code":
            cell.update(execution_count=None, outputs=[])
        notebook["cells"].append(cell)
    add("markdown", """# Phases 22–31 — Complete pre-feature preparation

**Run section 1 to mount Drive, then these cells individually. Do not use Run all.**
All phase code is implemented; no real-data execution is claimed by this notebook update.
Independent three-grade and candidate four-class tracks remain separate. No model weights,
foundation inference, embeddings, fusion or final classifier exist in this section.

Sequence: setup → restore missing saved NORM reports if needed → preflight → 22 → 23 →
24 screening → 25 → **Gate 1 review/approval** → 24 application → 26 → 27 →
**Gate 2 review/approval** → 28 only if a valid four-class split was explicitly approved →
29 → 30 → 31 → **Gate 3 review/approval and STOP**.

Read `PREFEATURE_EXECUTION.md` in the repository. Each execution cell requires typing
its phase name, and all methodological gates are independently enforced in Python.
Approval examples are commented out: running the notebook cannot auto-approve anything.
""", "intro")
    add("code", f'''# CPU-only dependencies: reuse NumPy; Pillow must match the preserved saved configuration.
%pip -q install "Pillow==13.0.0"
import base64, hashlib, io, json, sys, zipfile
from pathlib import Path
import numpy as np
import PIL
assert PIL.__version__ == "13.0.0", "Restart runtime after changing Pillow, then run section 1 and this setup."
_PREP_BUNDLE = base64.b64decode("{encoded}")
assert hashlib.sha256(_PREP_BUNDLE).hexdigest() == "{fingerprint}"
PREP_CODE = Path("/content") / "crc_prefeature_{fingerprint[:16]}"
PREP_CODE.mkdir(exist_ok=True)
with zipfile.ZipFile(io.BytesIO(_PREP_BUNDLE)) as _archive:
    for _name in _archive.namelist():
        _target = (PREP_CODE / _name).resolve()
        assert PREP_CODE.resolve() in _target.parents
    _archive.extractall(PREP_CODE)
if str(PREP_CODE) not in sys.path:
    sys.path.insert(0, str(PREP_CODE))
for _name in list(sys.modules):
    if _name == "phase21_multiscale" or _name == "prefeature" or _name.startswith("prefeature."):
        del sys.modules[_name]
from prefeature.pipeline import default_config, preflight, run_phase, run_root, recover_norm_audit, restore_norm_audit
from prefeature.core import approve, guard
print("Preparation code loaded; no research images processed.", "NumPy", np.__version__, "Pillow", PIL.__version__)
''', "setup")
    add("code", '''# Edit every path BEFORE the first processing phase. No automatic latest-run search.
PREP_CFG = default_config("/content/drive/MyDrive/ColonCancer_Research", run_id="prep_v1_20261224_01")
# PREP_CFG["patch_root"] = "/content/drive/MyDrive/ColonCancer_Research/outputs/Phase17/patches_v1.0_20261223T185220741645Z"
# PREP_CFG["existing_phase21_run"] = "/content/drive/MyDrive/ColonCancer_Research/Results/Phase21_Preprocessing_Multiscale/EXACT_SUCCESSFUL_RUN"
# PREP_CFG["verified_metadata_csv"] = "/content/drive/MyDrive/ColonCancer_Research/verified_metadata.csv"
# Source probes are optional and still refuse insufficient/unverified grouping.
# PREP_CFG["source_probe_enabled"] = True
for _item in preflight(PREP_CFG):
    print(_item)

def execute_selected_phase(name):
    if input(f"Type RUN PHASE {name} to execute ONLY this stage: ").strip() != f"RUN PHASE {name}":
        raise RuntimeError("No phase executed.")
    result = run_phase(name, PREP_CFG)
    print("Stage output:", result)
    print("STOP. Review this phase's reports; run the next phase manually when permitted.")
    return result
''', "paths-and-preflight")
    add("markdown", """## Recover the missing NORM audit — fixes the Phase 21 missing AUDIT_COMPLETE error

This optional cell reuses saved reports at an **explicit accessible path**, verifying hashes.
Dataset inventories, TIFF metadata and QC images are not published by this update.
If no saved audit is accessible on Drive, an explicit optional rebuild uses the existing
audit implementation on Colab; it may take time and never runs automatically.
Rebuild before Phase22 so the actual newly timestamped audit path can be saved in config.
Phase22's grade scope is independent; Phase23 and external analyses require the audit.
""", "restore-explanation")
    add("code", '''# Prefer the explicit path of a previous accessible audit. No public dataset-report download.
SAVED_NORM_REPORTS = None  # e.g. "/content/drive/MyDrive/EXACT/previous/audit_run"
REBUILD_MISSING_NORM_AUDIT = False  # opt in only if saved reports are unavailable
if not (Path(PREP_CFG["norm_audit_root"])/"AUDIT_COMPLETE.json").exists():
    _confirmation = input("Type REBUILD MISSING NORM AUDIT if explicitly opting in: ").strip() if REBUILD_MISSING_NORM_AUDIT else ""
    _recovered = recover_norm_audit(PREP_CFG, SAVED_NORM_REPORTS, REBUILD_MISSING_NORM_AUDIT, _confirmation)
    print("Verified audit path:", _recovered)
else:
    print("Audit marker exists; processing phases will verify all report hashes.")
''', "restore-norm-audit")
    add("code", '''# Optional synthetic tests only. Does not execute on the research dataset.
import subprocess
subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", str(PREP_CODE), "-p", "test_prefeature.py", "-v"], check=True)
''', "synthetic-tests")
    details = {
        "22": ("Verify/complete grade-only Phase21 views", "One full-field global per fixed original; all existing locals checked and reused. Resume uses per-source checkpoints. Review phase22_verification_report.md, errors.csv, global_local_qc.png, visual_review.csv."),
        "23": ("Cross-dataset compatibility", "Read all source records with provenance; reuse duplicate audit. New RGB/HSV/LAB/OD, quality and non-neural texture summaries. Review dataset_compatibility_report.md, compatibility.xlsx and Normal-source panels."),
        "24_screen": ("Preliminary training-reference stain screening", "Training-only reference selection; no validation/test fitting. Unassigned Normal previews are descriptive only. Vahadane is reported unavailable if its optional backend is absent. Review stain_normalization_report.md, normalization.xlsx, before_after_stain.png and method_availability.csv."),
        "25": ("Spatial/multiscale feasibility", "No invented global context, physical MPP or patient mapping. Review spatial_harmonization_report.md and design_comparison.csv. STOP at Gate1."),
        "24_apply": ("Apply the approved stain policy", "Requires Gate1. Baseline references existing source/local files; an approved non-baseline creates separate normalized sources and derived global/local files, preserving Phase17. Storage is estimated before generation. Review normalization_failures.csv and processed_source_manifest.csv."),
        "26": ("Source-bias diagnostics", "Requires Gate1. Before/after descriptor comparisons; optional diagnostic source probes only with sufficient verified groups. No random tile-level pseudo-independence. Review source_bias_assessment.md and source_prediction_results.json."),
        "27": ("Candidate registry and design decision", "Separate proposed registry, transitive duplicate/group safeguards, explicit per-design decisions. Review four_class_integration_decision.md and integration.xlsx. STOP at Gate2."),
        "28": ("Separate four-class split — conditional", "Requires explicit Gate2 permission AND a non-NO-GO design, labels and grouping. Preserves old grade split. Produces separate source/derived/virtual-patch assignments, not physical patch copies. A three-grade-only decision skips this phase."),
        "29": ("Training-only augmentation policy", "Shared global/local D4 and coordinate transforms; representative previews only. Validation/test identity. No full augmented dataset."),
        "30": ("Model input contracts and deterministic loaders", "Saved exact model configs; no weights or inference. RGB→float32 CHW→mean/std once. Ragged-bag collation and optional approved four-class virtual patch loaders. Review model_input_contracts.json and loader_tests.csv."),
        "31": ("Final independent-track quality gates", "Readiness checklist, master report, storage/compute assumptions; each track assessed separately. Review final_readiness_report.md, final_readiness.xlsx and pre_feature_extraction_master_report.md. STOP at Gate3; no extraction code follows.")}
    for phase in ("22", "23", "24_screen", "25", "24_apply", "26", "27", "28", "29", "30", "31"):
        title, detail = details[phase]
        add("markdown", f"## Phase {phase.replace('_', ' ')} — {title}\n\n{detail}\n", "description-"+phase.replace("_", "-"))
        if phase == "28":
            text = '''_g2 = guard(run_root(PREP_CFG), 2)
if _g2.get("create_four_class_split"):
    P28_RUN = execute_selected_phase("28")
else:
    print("Phase28 SKIPPED: no four-class split was approved; three-grade track is preserved.")
'''
        else:
            text = f'P{phase.upper()}_RUN = execute_selected_phase("{phase}")\n'
        add("code", text, "run-"+phase.replace("_", "-"))
        if phase == "28":
            add("markdown", "### Optional Phase24 application/QA for an approved four-class track\n\nThis separate substage runs only after a valid separate split and explicit Gate2 permission for full four-class preprocessing. Grade-only preparation does not depend on it. No missing Normal global context is invented.\n", "four-class-application-description")
            add("code", '''_g2 = guard(run_root(PREP_CFG), 2)
if _g2.get("create_four_class_split") and _g2.get("full_four_class_preprocessing"):
    P24_FOUR_CLASS_RUN = execute_selected_phase("24_four_class_apply")
else:
    print("Four-class full preprocessing SKIPPED: not authorized. Continue the independent grade track.")
''', "four-class-application")
        gate = {"25": 1, "27": 2, "31": 3}.get(phase)
        if gate:
            add("markdown", f"## Gate {gate} — STOP and review\n\nApproval is a researcher decision bound to the completed report hashes. The following cell is a commented example. Edit and deliberately execute it only after review/approval. Do not invent an approval merely to pass a guard.\n", "gate-"+str(gate))
            if gate == 1:
                text = '''# EXAMPLE ONLY — choose a screened policy after review; do not treat this as approval.
# approve(run_root(PREP_CFG), 1, reviewer="YOUR NAME",
#     decision={"normalization_method": "none",
#               "global_geometry": "full_field_square_pad_no_crop",
#               "model_input_geometry": "precomputed_224_no_second_crop",
#               "morphology_review": "approved",  # only after actual image review
#               "physical_scale_review": "pending", "Normal_histology_review": "pending",
#               "rationale": "WRITE THE EVIDENCE-BASED DECISION"},
#     confirmation="I APPROVE GATE 1")
'''
            elif gate == 2:
                text = '''# EXAMPLE: retain the independent three-grade primary track; no four-class split.
# approve(run_root(PREP_CFG), 2, reviewer="YOUR NAME",
#     decision={"primary_track": "three_grade_global_local", "create_four_class_split": False,
#               "rationale": "WRITE THE DESIGN DECISION AND LIMITATIONS"},
#     confirmation="I APPROVE GATE 2")
# For a genuinely feasible reviewed four-class design, additionally specify:
# experimental_design, create_four_class_split=True, label_review="approved",
# acknowledged_limitations, and full_four_class_preprocessing only if authorized.
# NO-GO evidence blockers cannot be bypassed by approval.
'''
            else:
                text = '''# Only tracks with a passed readiness status can be approved.
# approve(run_root(PREP_CFG), 3, reviewer="YOUR NAME",
#     decision={"tracks": ["three_grade_global_local"], "rationale": "WRITE FINAL REVIEW"},
#     confirmation="I APPROVE GATE 3")
print("STOP. No model weights, feature extraction, fusion or final classifier is implemented.")
'''
            add("code", text, "approval-example-"+str(gate))
    notebook_path.write_text(json.dumps(notebook, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    print(f"Notebook: {len(notebook['cells'])} cells; embedded bundle SHA256 {fingerprint}")


if __name__ == "__main__":
    build()
