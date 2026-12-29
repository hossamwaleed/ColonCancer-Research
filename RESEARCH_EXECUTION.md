# Manual CRC research execution and change log

This update modifies the existing project. No research-data processing, encoder
inference, target training, experimental evaluation or real gate approval was
executed during implementation. Local checks use temporary synthetic fixtures.

## Exact Colab order

Use `ColonCancer_Implementation.ipynb`; do not use Run all or rerun historical
splitting/Phase17. All new stages are separately invoked through
`prefeature.pipeline.run_phase`. No stage launches its successor.

1. Mount Drive in section 1. Run the existing preparation setup to unpack the
   synchronized source bundle into `/content`. Set all explicit input paths and
   a NEW preparation `run_id`. Inspect preflight. The default Normal adapter is
   Chaoyang; set `normal_source="CRC-VAL"` only for the historical adapter.
2. Manually run `chaoyang`. Inspect its audit reports and the local README/JSONs.
   The strict official schema is a list of objects with root-relative `name`
   (including `train/` or `test/`) and integer `label`. The adapter preserves all
   annotation fields and original partitions; only label 0 enters the candidate
   registry. Labels 1/2/3 are never mapped to CRC-HGD grades.
3. Run 22, 23, 24_screen, 25 separately. Reuse verified existing Phase21/17
   artifacts through their explicit paths. Review compatibility, native quality,
   stain-method failures, morphology and physical-scale evidence.
4. STOP at Gate1. Record the actual named researcher decision using existing
   `approve(..., confirmation="I APPROVE GATE 1")`. Examples remain commented.
5. Run 24_apply, 26, 27. For a source-identification diagnostic, explicitly set
   `source_probe_enabled=True` BEFORE creating the preparation run. The probe
   refuses absent/insufficient verified groups. Descriptive source differences
   and source/class support are reported even when the probe is blocked.
6. STOP at Gate2. The independent `three_grade_global_local` track is the primary
   fallback. Four-class splitting requires a non-NO-GO design, verified groups,
   label review, acknowledged limitations and explicit split permission.
7. Run 28 only if approved; run 24_four_class_apply only with separate explicit
   full-preprocessing permission. Existing grade IDs/splits/files are preserved.
   Four-class IDs remain G1=0, G2=1, G3=2, Normal=3, matching existing conventions.
   Non-baseline stain screening/reference-selection images must remain training
   in the separate split; otherwise the stage blocks instead of leaking evidence.
8. Run 29, 30, 31. Review actual per-track readiness. Phase30 materializes approved
   four-class native patches using Phase17 geometry and separately validates
   model inputs. STOP at Gate3; approve only ready tracks.
9. Run the notebook experiment dependency/configuration cell. Set a NEW experiment
   `run_id`, exact approved preparation root, track and checkpoint contracts.
   Keep outputs on Drive; `/content` is temporary code/runtime storage.
10. Manually run 32 (extraction), 33 (fusion), 34 (training/model selection),
    35 (heldout evaluation), 36 (final reports), reviewing each output first.
    These cells WILL execute research computation when YOU deliberately run them.
11. Optional `34_cv` uses verified groups in the training partition only. Five
    folds require at least five independent groups per class and every class in
    every fold. Early-stopping fold scores are descriptive robustness scores,
    not unbiased nested-CV generalization estimates.
12. Prespecify patch-selection/stain sensitivity before inspecting test results.
    Use separate immutable experiment/preparation configurations and
    `sensitivity_comparison` on identical sealed test cohorts. That function
    compares results and cannot select or refit a model.

## Inputs and model access

Default project: `/content/drive/MyDrive/ColonCancer_Research`. Configure exact
`dataset_root`, `split_root`, `patch_root`, `preprocess_root`, `review_root`, and
`chaoyang_root` (containing train/, test/, train.json, test.json, README.md).
CRC-VAL audit recovery is skipped for Chaoyang. No dataset download is implemented.

For `chaoyang_identity_csv`, provide `relative_path`, `source_sha256`,
`verification_status=verified`, `identity_namespace`, `source_reference` and
`verified_patient_id` and/or `verified_slide_id`. The adapter never interprets a
filename as a patient. For combined acquisition/spatial evidence use existing
`verified_metadata_csv`, keyed by `source_image_id`, with the same verification
fields, optional `mpp_x`, `mpp_y`, `scanner`, `magnification_documented` and
`spatial_source_reference`. Identity namespaces must identify the source cohort.

Obtain authorized local model snapshots yourself after accepting each gated
repository's terms. Match the **exact saved Phase15 revision**, not current main:
[UNI2-h](https://huggingface.co/MahmoodLab/UNI2-h) and
[Virchow2](https://huggingface.co/paige-ai/Virchow2).
Weights are never downloaded by the implementation. HF credentials are needed
only for your separately authorized acquisition; extraction reads local files
and does not accept or save a token.

Each checkpoint directory must contain config.json, exactly one official
model.safetensors or pytorch_model.bin, and snapshot.json:

```json
{
  "repo_id": "MahmoodLab/UNI2-h",
  "revision": "EXACT_40_CHARACTER_SAVED_REVISION",
  "files": {"config.json": "SHA256", "model.safetensors": "SHA256"}
}
```

Set `EXPERIMENT_CFG["checkpoints"][slug]` to
`{"directory": "EXACT_DIRECTORY", "snapshot_sha256": "HASH_OF_SNAPSHOT_JSON"}`.
Use slug `uni2_h` or `virchow2`. Config hashes must equal the saved official
configuration. Architecture and model_args come from that config; SwiGLUPacked
and SiLU follow the official cards. Loading is strict. UNI2-h's documented
1536-wide output and Virchow2's 261x1280 tokens/CLS plus mean patch-token
2560-wide embedding are checked at runtime. Four Virchow2 register tokens are
excluded. Actual checkpoint loading remains unverified until your manual run.

Preparation uses NumPy and Pillow 13.0.0. Experiments additionally need a matching
torch/torchvision installation, timm, safetensors and scikit-learn. The notebook
installs the additional lightweight dependencies only when that cell is run;
select CUDA-compatible torch/torchvision for your Colab runtime. Record actual
runtime versions in the generated reports. Optional Vahadane needs its existing
StainTools/SPAMS backend and is never silently substituted.

## Scientific decisions and blockers

Chaoyang annotation definitions and label mapping were checked against the
[official repository](https://github.com/bupt-ai-cz/HSA-NRL) and its
[loader](https://github.com/bupt-ai-cz/HSA-NRL/blob/main/data/chaoyang.py).
The local train/test JSONs were not found in the accessible dataset/project tree
during this session. Their actual schemas, image correspondence and counts are
therefore checked by the explicit Colab audit, not claimed as already verified.

No independent patient count is inferred from image uniqueness. Verified mapping,
histological review and physical-scale review remain researcher responsibilities.
Near matches are precautionary transitive links, not confirmed biological matches;
dHash/thumbnail screening may miss cropped, rotated or stain-altered duplicates.
Raw annotation fields are retained; absent independent annotator ratings cannot
support an inter-rater agreement estimate or automatic label correction.

Normal/source and target are confounded: Chaoyang contributes Normal and CRC-HGD
contributes grades. Source prediction/stain matching cannot establish independent
histological effects. Obtain cross-source class support for generalization claims.
Retain independent within-CRC-HGD grading as primary when four-class evidence is
inadequate. Four-class experiments are explicitly exploratory even if approved.

For Chaoyang full-field global/local feasibility, Gate1 must record actual
`Normal_full_field_review="approved"`, `physical_scale_review="approved"` and
`Normal_histology_review="approved"`; per-image `spatial_source_reference` is
also required. Availability of a >=448px field alone is insufficient. A 512px
field remains smaller than CRC-HGD; no MPP or tissue information is invented.

For `four_class_patch`, UNI and Virchow2 both encode the same selected native
patches and are pooled per original image. The configuration name `global` then
means **pooled UNI patch features**, not whole-field globals; this difference is
saved in extraction_report.json. The true whole-field multiscale experiment uses
`three_grade_global_local` or the separately reviewed `four_class_global_local`.
Hierarchical preparation is preserved, but no trained hierarchical architecture
is claimed; the downstream runner requires one of the three explicit tracks.

Gate records are preserved. Existing evidence/code fingerprints cannot silently
approve changed code. Use a new run and actual review for revised configurations;
do not edit old approval hashes. Existing successful Phase21 output may be reused
explicitly. No approval is supplied by this update.

## Outputs, memory and resumption

Preparation remains under `outputs/PreFeature_Preparation/<run_id>`. Experiments
default to sibling `outputs/Experiments/<run_id>`. Source data and checkpoints
must not overlap output directories. Each phase has config/input/code fingerprints
and a COMPLETE.json seal. Failed stages have no valid completion seal.

Phase32 saves per-view float32 arrays, checksummed metadata, patch QC/selection,
feature manifests, ordered image manifest, pooled global/local matrices and
runtime contracts. Cached views resume after interruption; mismatches stop.
Phase33 saves four aligned representations. Phase34 saves last/best classifier
and optimizer/RNG checkpoints, training logs and validation-selected models.
Phase35 saves probabilities, metrics, per-source/per-class support, cluster
confidence intervals or blockers and image-level errors. Phase36 saves ablations,
fusion score differences, source support, bias limitations and final_report.md.

Start T4 at encoder batches 1–4, fp16. L4/A100 can use bf16 only after capability
checks. Encoders are loaded sequentially, frozen, evaluated without gradients,
then released. No GPU memory capacity has been measured here. OOM errors stop;
choose a new immutable configuration with smaller batches. There is no silent
precision fallback. CPU execution requires device=cpu and precision=fp32.

Plan raw feature space as `4*(1536*N_global + 2560*N_patches)` bytes plus pooled
matrices, four fusion matrices, checkpoints and filesystem overhead. Four-class
Phase30 derived PNGs need additional image storage; check Drive quota separately.
Baseline grade preparation reuses existing Phase17 patches. Identity-only cached
extraction is used; Phase29's D4 policy is preserved but no cached augmentation
is silently introduced. Class weighting acts only in training. Feature scaling
is fitted on training only. Test data never select models or sensitivity winners.

## Precise change log and verification

Existing files modified: `prefeature/pipeline.py` (Chaoyang adapter selection,
audited provenance/groups, scientific checks, phases 32–36 dispatch),
`prefeature/loaders.py` (approved four-class views reusing Phase17 geometry),
`tools/embed_prefeature.py` and `ColonCancer_Implementation.ipynb` (same notebook,
source bundle and separate manual cells), `test_prefeature.py` (isolate synthetic
split test from the newly required stain gate), `README.md`,
`PREFEATURE_EXECUTION.md` (current workflow references).

New files: `prefeature/chaoyang.py`, `prefeature/features.py`,
`prefeature/experiments.py`, `test_research_extension.py`,
`tools/validate_research_code.py`, this guide.

Reused components: Phase17 boxes/make_patch, Phase21 RGB decoding/full-field
adapter, core immutable Stage/cache/seals and all three approval gates, existing
group reconciliation/split_groups/source_probe, Phase24 normalization and
training-reference controls, saved model specs and NumPy tensor normalization.

Corrected gaps: external source hardcoding; missing encoder/fusion/training/
evaluation phases; potential stain-reference selection leakage when splitting a
separate four-class cohort; missing RGB/group contamination checks at experiment
boundaries; absent approved four-class paired-view materialization. Original
datasets, existing artifacts and pre-existing untracked audit files are preserved.

Validation: 26 Python source files and 27 generated notebook code cells parsed
successfully; all 15 bundled sources match their files byte-for-byte. The full
isolated suite passed 79 synthetic tests. The affected preparation/extension
tests were also rerun after the final implementation changes.
No torch/timm installation, real model loading or target training was performed.
The final handoff records any subsequent check results. Production checkpoint
compatibility, Drive paths, dataset identity evidence and GPU behavior still need
your manual Colab verification; passing synthetic tests does not establish them.
