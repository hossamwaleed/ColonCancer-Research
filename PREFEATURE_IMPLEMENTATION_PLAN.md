# Focused implementation inventory

The existing notebook and modules were inspected before adding code. Earlier
audit/split/Phase14–16 cells and Phase17/A1 implementations are retained.
The original Phase17 output remains immutable. No old analyses or real image
generation were executed to implement this update.

| Existing work | Reuse / minimum addition |
| --- | --- |
| Audit, fixed three-grade manifests, saved Phase15 model specs, Phase16 policy review | Verify fingerprints and retain labels, IDs, assignments and provenance |
| Phase17 native 224/224 keep_all windows | Reference existing PNGs and metadata; full native pixel/coordinate verification |
| Phase21 global geometry and pair checks | Reuse validated functions in a resumable Phase22 wrapper; decouple grade execution from missing Normal reports |
| Existing external NORM audit | Reuse an explicit accessible report path with hashes; if unavailable, offer an explicit Colab audit rebuild; preserve recorded review holds |
| Phase20 source-confounding findings | Preserve their scientific caution; add explicit source descriptors, stain/spatial screening and per-design decisions |
| Missing Phases22–31 | Add reusable core, descriptors, stain, grouping/design, loaders and independent orchestration modules; guarded approval records; CSV/Excel/visual reporting and synthetic tests |

The reported Phase21 failure was a missing artifact, not failed image integrity:
`Results/CRC_VAL_NORM_Audit/audit_v1.0_20261223T213357030367Z/AUDIT_COMPLETE.json`
did not exist on Drive. The recovery cell reuses an explicit accessible audit,
or offers an explicitly confirmed rebuild when no previous report is available.
It does not assume a completion marker exists or invent a historical completion.
Inventories, TIFF metadata and QC images are excluded from the public push.
Current image locations remain
explicit configuration; historical audit paths are preserved as provenance.

Implementation status is separate from execution status. All new phase entry
points are code; their real-data status is **not executed in this update**.
Automated tests use synthetic temporary data. Vahadane's optional SPAMS backend
is conditional and was not installed or exercised locally. Actual diagnostic
source fitting is blocked when verified groups are unavailable. Four-class
global/local integration remains scientifically blocked by the current spatial
evidence; implementing its assessment does not fabricate missing Normal context.

See PREFEATURE_EXECUTION.md for independent Colab cells, outputs, gates and
limitations. No foundation weights, embedding extraction or target-model code
is introduced.
