# ColonCancer-Research

The current code extends the existing preparation workflow through **Phases
32–36**: frozen UNI2-h/Virchow2 extraction, fusion, classifier training,
evaluation and reporting. Chaoyang Normal is the default external candidate
adapter. Follow [manual execution and the precise change log](RESEARCH_EXECUTION.md).
No real-data computation or real gate approval was performed in this update.
The earlier preparation-only instructions below describe the preserved stages;
the new guide supersedes their statements that downstream code is absent.

[Open the notebook in Google Colab](https://colab.research.google.com/github/hossamwaleed/ColonCancer-Research/blob/main/ColonCancer_Implementation.ipynb)

The active preparation workflow is **Phases 22–31**, implemented in the existing
notebook and the `prefeature/` modules. Follow
[the sequential execution and approval guide](PREFEATURE_EXECUTION.md).
All code is available; real research-data execution is left to sequential Colab
cells. Gates restrict execution and decisions, not availability of later code.
The recovery cell reuses explicitly located NORM audit reports with hashes or
offers an explicit Colab rebuild if they are unavailable. Dataset-derived audit
inventories and images are excluded from this code push.
No encoders, weights, embeddings, fusion or target classifier
are included. Earlier validated outputs remain unchanged.

The following Phase21 section is preserved as historical context. The new
Phase22 wrapper can complete or verify its grade-only scope independently.

The earlier implementation is **Phase 21: preprocessing and paired multiscale
views**, with unresolved Normal-source scientific constraints. Read
[Phase 21 execution instructions](PHASE21_EXECUTION.md), then run section 1
and **Phase 21** at the end of the notebook only. Do not use Run all. Real
generation is Colab-only; local tests are synthetic. The section generates
full-field globals for the existing fixed-split grades and reuses their
verified Phase 17 locals. It does not allocate unassigned Normal images,
load encoders, normalize stains or claim a validated four-class dataset.

The earlier [four-class audit plan](FOUR_CLASS_EXPANSION.md) remains available
as historical context. Do not rerun that audit to execute Phase 21. Existing
Normal identity/grouping and source-bias limitations remain unresolved.

The following Phase 17 instructions describe the preserved **historical
three-class experiment**, not a completed four-class dataset.

The Colab notebook contains the completed analysis code and an independent
Phase 17 section for the patch policy explicitly approved on 2026-12-23.
Run section 1 to mount Drive, then section 17 only. Do not use **Run all**.
The new section does not require rerunning preprocessing or comparisons.

Phase 17 uses native 224 × 224 RGB patches, stride 224, `keep_all`, and an
edge-anchored final window. Only source dimensions below 224 receive white
padding, placed on the right/bottom. Patches are lossless PNGs without resizing,
augmentation, EXIF rotation or color normalization.

The standalone implementation requires Python and `Pillow==13.0.0`:

```powershell
python phase17_patches.py --dataset '<original dataset root>' --split 'D:\Dataset_Splits\run_4c32abb959757b67' --review 'D:\Patch_Policy_Review\review_v1.0_20261223T175037484602Z' --output-root 'outputs\Phase17'
```

Each invocation creates a new run directory. Fixed split artifacts are verified
against Phase 16 fingerprints and snapshotted without modifying the inputs.
Every original source column remains in `patch_manifest.csv`; `relative_path`
and `sha256` refer to the **original image**. `patch_relative_path`,
`patch_file_sha256` and `patch_rgb_sha256` identify the generated patch. Patch
paths are relative to the run directory, including in model manifests.

UNI2-h and Virchow2 share the physical PNGs and have byte-identical manifests
under `models/`. No encoder preprocessing or inference occurs in Phase 17.

Quality control reopens every PNG, compares all valid source pixels and white
padding, and reconstructs every original image exactly. It checks complete
frame coverage, edge overlap, IDs, source provenance, fixed split membership,
class/magnification counts, Phase 16 training counts, original integrity after
generation and immutable input fingerprints. Identical pixel groups are
reported without deleting patches or changing splits.

Inspect `qc_report.md`, `qc_report.json`, `source_qc.csv`,
`split_class_magnification_summary.csv`, `duplicate_pixel_groups.csv` and
`errors.csv`. `output_hashes.json` fingerprints all outputs. `COMPLETE.json`
appears only when all generation and QC checks pass. An interrupted or failed
run must not be treated as complete. Nothing starts subsequent phases.

Synthetic checks cover anchoring, coverage gaps, padding, color conversion,
unsafe paths, deterministic IDs, full generation/readback, corruption detection,
manifest tampering and withholding completion after a QC failure:

```powershell
python -m unittest discover -s . -p test_phase17_patches.py -v
```

After changing `phase17_patches.py`, run `node tools/embed_phase17.cjs` to keep
the notebook's independent Phase 17 implementation synchronized.

The completed local Phase 17 run generated **30,398 PNG patches** from all
1,899 fixed-split sources: 21,278 training, 4,560 validation and 4,560 test.
All patches passed pixel readback and all sources passed exact reconstruction;
the QC report contains zero errors. Evidence is under
[`reports/phase17/patches_v1.0_20261223T185220741645Z`](reports/phase17/patches_v1.0_20261223T185220741645Z).
This records a local execution; the notebook's Colab section writes to Drive
when explicitly run there. Large generated images remain outside Git history.
