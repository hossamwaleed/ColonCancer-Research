# Completed Phase 17 local execution

These files are exact copies of evidence from the completed local run
`patches_v1.0_20261223T185220741645Z`. This is not a claim of execution on Colab.

| Fixed partition | Original sources | Generated patches |
| --- | ---: | ---: |
| Train | 1,329 | 21,278 |
| Validation | 285 | 4,560 |
| Test | 285 | 4,560 |
| Total | 1,899 | 30,398 |

Policy: native 224 × 224, stride 224, keep_all, edge anchoring, white padding
only for source dimensions below 224. No actual source required padding.
All 30,398 PNGs passed exhaustive readback/pixel QC, and all 1,899 sources
passed exact full-frame reconstruction. Zero errors or cross-split identical
pixel groups were found. UNI2-h and Virchow2 manifests are byte identical.

`source_qc.csv` records actual local and saved modification times separately.
1,013 local-copy timestamps differ from the earlier saved timestamps. Every
source byte hash matches the fixed manifest, and original bytes and local
metadata remained unchanged during generation.

The full run directory contains PNGs, patch/model manifests, original input
snapshots, the output hash index and its COMPLETE.json marker. Those large
generated artifacts remain outside Git; this directory contains the small
QC evidence only. Paths inside the copied reports refer to the full run.

No encoder weights, feature extraction, classifier training or later phases
were executed. To run on Drive, open the updated notebook in Colab and execute
section 1 followed by section 17 only; avoid Run all.
