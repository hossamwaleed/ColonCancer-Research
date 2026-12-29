# Phases 22–31: execution and approval guide

Current extension: [RESEARCH_EXECUTION.md](RESEARCH_EXECUTION.md) covers Chaoyang
and manual Phases32–36. The default source is now Chaoyang; CRC-VAL audit recovery
is only for the historical adapter. Existing gate requirements remain in force.
Statements below that extraction code is absent describe the earlier release.

Open [the existing notebook in Colab](https://colab.research.google.com/github/hossamwaleed/ColonCancer-Research/blob/main/ColonCancer_Implementation.ipynb).
Run section 1 to mount Drive, then the new **Phases 22–31** section at the end,
one cell at a time. **Do not use Run all, rerun old splits, or regenerate Phase17.**

This update implements preparation code. It does not certify that any new phase
has run on research data. Only the user's sequential Colab execution creates
real-data stage reports. Local automated checks use generated synthetic images.

## Start and recover the missing Phase21 dependency

1. Run the new setup cell. It expands the exact embedded reusable modules and
   tests; the bundle has a SHA256 check. It imports NumPy and installs only the
   Pillow version required by saved preprocessing. Restart the runtime if an
   already imported Pillow differs. No GPU or Hugging Face token is required.
2. Edit `PREP_CFG` paths before processing. `Dataset/CRC-VAL-HE-7K-NORM` is the
   proposed external source location; the saved audit path is under `Results`.
   Existing Phase17 may instead be under `outputs/Phase17`: point `patch_root`
   to its **exact** run. The output root defaults to `outputs/PreFeature_Preparation`.
   Preflight displays missing paths; it never selects the newest folder.
3. If the saved NORM audit is missing, run **Recover the missing NORM audit**.
   Set `SAVED_NORM_REPORTS` to an explicitly accessible previous report folder
   on Drive to reuse it with verified hashes. No inventories or review images
   are publicly published or fetched from GitHub by this update.
   If no saved reports are available, set `REBUILD_MISSING_NORM_AUDIT=True` and
   type `REBUILD MISSING NORM AUDIT` to explicitly run the existing focused audit
   on Colab. This is the expensive fallback, not an automatic repeat. It creates
   a genuinely new timestamped audit, records pending visual review, and updates
   `PREP_CFG["norm_audit_root"]` before processing. Run recovery BEFORE Phase22.
   Identical partial report copies can resume; differing files are rejected.
4. Run preflight again. Phase22 can run on grades even if the external audit is
   unavailable. Phase23 onward requires the restored audit and external originals.

This addresses the reported `Missing ... NORM ... AUDIT_COMPLETE.json` error.
If returning to the historical Phase21 cells, set `P21_NORM_AUDIT` to the verified
actual recovered audit path and rerun its updated implementation. Prefer Phase22: it completes
the same grade scope without making Normal approval a prerequisite. Do not run
both generation paths unnecessarily.

## Sequential cells

Each execution cell requires typing `RUN PHASE <name>`; no phase starts another.
All affected Python entry points also enforce approval records, including local
execution. The approval examples are commented out and cannot self-approve.

| Stage | Operation and outputs | Stop/requirement |
| --- | --- | --- |
| 22 | One full-field global per fixed grade source; verify/reuse every Phase17 local, pair provenance, representative visual QC | 1,899 globals and 30,398 locals are expected counts, not new measured results |
| 23 | Acquisition metadata, RGB/HSV/LAB/OD/H/E estimates, native quality and comparable central digital tiles; CSV/Excel/plots | Physical equivalence is not inferred from pixel size |
| 24 screening | Training-reference medoid or explicit eligible training reference; baseline/Reinhard/Macenko/optional Vahadane screen | No full normalized dataset; unassigned Normal previews cannot select parameters |
| 25 | Spatial evidence, public artifact availability, alternatives A–D | **Gate1 STOP** |
| 24 application | Approved grade-source stain policy, failure log, source and derived view manifests | Gate1 approval; baseline references original files; non-baseline saves separate derived files |
| 26 | Before/after non-foundation source descriptors and optional verified-group source probes | Gate1; probes refuse unknown or insufficient groups |
| 27 | Candidate registry, duplicate/group reconciliation, design decisions and corrective actions | **Gate2 STOP** |
| 28 | Separate four-class split and virtual patch/derived assignments | Explicit Gate2 split permission, non-NO-GO design, adequate groups and labels; otherwise skip/block |
| 24 four-class application | Separate approved four-class source normalization/QA | Only after Phase28 and explicit `full_four_class_preprocessing` approval; otherwise skip |
| 29 | Training-only D4 policy, shared bag geometry/native coordinates, preview panels | No full augmented copies; validation/test identity |
| 30 | Saved model contracts; deterministic float32 CHW loaders; masked variable-bag collation | Explicit full-field adapter approval; no model imports/weights/inference |
| 31 | Per-track readiness, master report, checklist/Excel, storage/compute assumptions | **Gate3 STOP**; no extraction code follows |

An independent grade track can pass while four-class tracks remain blocked.
Four-class patch inputs use the same patch-item interface for every class;
they never expose missing-global flags or class-dependent bag counts as inputs.
Hierarchical readiness is exploratory preparation readiness for the patch-level
Normal/tumor stage plus the independent grading track, not trained-model results.
Four-class global/local is NO-GO without larger registered Normal fields.

## Reports to review and record at each gate

| Gate | Required review artifacts | Decision to record |
| --- | --- | --- |
| 1 | `phase23/dataset_compatibility_report.md`, `compatibility.xlsx`, Normal-source panels; `phase24_screen/stain_normalization_report.md`, `normalization.xlsx`, `before_after_stain.png`, method availability/failures; `phase25/spatial_harmonization_report.md`, `design_comparison.csv` | Method, rationale, full-field geometry, no-second-crop model adapter, actual morphology review; separate Normal/physical-scale review statuses |
| 2 | `phase26/source_bias_assessment.md`, `source_prediction_results.json`, descriptor plots/failures; `phase27/four_class_integration_decision.md`, `integration.xlsx`, candidate registry/groups/exclusions | Primary independent track; any approved exploratory four-class design and limitations; explicit split/full-preprocessing permissions if appropriate |
| 3 | `phase31/final_readiness_report.md`, `pre_feature_extraction_master_report.md`, `final_readiness.xlsx`, `storage_compute_estimates.json`; Phase30 contracts/tests | Only individually ready tracks and final dataset/preprocessing configuration; future extraction remains outside this code |

`approve(root, gate, reviewer, decision, confirmation)` requires the exact phrase
`I APPROVE GATE N`. Named decisions are bound to sealed report hashes and code
fingerprints. Missing approval, changed evidence/code, or an infeasible design
blocks execution. These are reproducibility guards for researcher workflow, not
an authentication system against a person editing their own files.

For Gate1, explicitly record `normalization_method`, `rationale`,
`global_geometry="full_field_square_pad_no_crop"` and
`model_input_geometry="precomputed_224_no_second_crop"`.
`morphology_review="approved"` means actual expert review, never a synthetic
test result or SSIM threshold. Non-baseline application requires that review.
The final grade gate also requires morphology review for the unnormalized views.

For a grade-only Gate2 decision, set
`primary_track="three_grade_global_local", create_four_class_split=False`.
The notebook then skips Phase28 and four-class application. A four-class choice
must name `experimental_design`, set `create_four_class_split=True`, acknowledge
limitations, record approved label review, and separately authorize full-scale
four-class preprocessing if wanted. NO-GO conditions cannot be waived by a flag.

Gate3 can record only tracks with passed readiness status. No function in this
package executes feature extraction, including after Gate3 approval.

## Resume, configuration and storage

Every run has an explicit immutable `run_id` and configuration. Every stage has
input/config/code/software fingerprints and a `COMPLETE.json` seal. Per-source
checkpoint payloads have checksums; interrupted source work is rebuilt only in
that stage's own generated item directory. Completed valid stages are reused.
Failure logs persist and completion is withheld after technical failure.

Do not edit inputs or successful outputs to clear errors. Correct path/config
choices before the first stage. A changed configuration or decision requires a
new run ID; an existing successful view run may be reused through the explicit
`existing_phase21_run` path. Do not silently rewrite an approval. Validation of
prior results may reread hashes; expensive old duplicate comparisons are reused.

Storage planning is written before full image generation and compared with a
configurable byte budget and filesystem free space. Drive quota is not reliably
reported by the Colab filesystem: check the account's free quota too. Baseline
avoids duplicate source/local image copies. A non-baseline creates distinct
normalized source and view versions; it never overwrites Phase17 patches.

Stain estimation failures, insufficient tissue, unstable OD decompositions and
unavailable optional methods are explicit. Failed full transformations stop the
stage; they are never silently dropped or replaced by baseline.

## Scientific limits and optional dependencies

The core uses NumPy, Pillow and the Python standard library. Excel files are
OOXML generated without extra packages. Reinhard uses tissue-masked CIE LAB;
Macenko uses OD PCA/angular percentiles, exact two-stain nonnegative least squares
and training-reference concentration percentiles. Vahadane uses the optional
StainTools/SPAMS backend. It is not installed automatically; absent backend is
reported as unavailable, and its real backend was not exercised by the local
test environment. No replacement algorithm is labelled Vahadane.

SSIM is a documented non-overlapping 8×8 block supporting metric; gradient and
tissue-mask measures do not certify diagnostic morphology. H/E concentrations
are estimates, not histological ground truth. Noise and sharpness are proxies.
Metadata cues are distinguished from descriptors on RGB pixels. Source probes
use balanced centroids, train-only standardization and verified-group holdouts,
with group-bootstrap uncertainty. Fixed grade validation/test images are not
used for fitting these probes. All-class probes remain pathology-confounded.
Unknown external patient grouping results in a blocked probe, not a random tile
split. Reduced source prediction does not prove that source bias is absent.

Authoritative context: [CRC-VAL record](https://zenodo.org/records/1214456),
[UNI2-h card](https://huggingface.co/MahmoodLab/UNI2-h),
[Virchow2 card](https://huggingface.co/paige-ai/Virchow2),
[normalization methods](https://staintools.readthedocs.io/en/latest/normalization.html).
Exact saved Phase15 revisions/config hashes take precedence over current `main`
model files. The full-field adapter is explicitly different from an automatic
official center-crop recipe; its approval is recorded and no second crop occurs.

## Local use and synthetic tests

The new package supports explicit local paths as well as Colab. Its reusable
cores do not weaken the historical Phase21 Colab-only production wrapper.

```python
from prefeature.pipeline import default_config, preflight, run_phase
cfg = default_config("/explicit/project", "new_versioned_run")
# Set the explicit roots and inspect preflight(cfg) before processing.
# Run exactly one selected stage after the applicable approvals:
result = run_phase("22", cfg)
```

```text
python -m unittest discover -s . -p "test_*.py" -v
```

Tests create temporary synthetic inputs. They exercise numerical conversions,
training-only reference restrictions, normalization failures, D4 coordinate
correspondence, leakage grouping, conditional splitting, gate/evidence guards,
cached checkpoints, variable bags, input normalization, report restoration and
the independent stage workflow. They do not measure research-dataset outcomes.
