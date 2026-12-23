# Phase 17 generation and exhaustive QC

Status: **complete**. Errors: 0.
Approved policy: native 224 x 224, stride 224, keep_all, edge anchoring.
Padding: white RGB (255,255,255), right/bottom only when a source dimension is below 224.

Fixed source counts: {'test': 285, 'train': 1329, 'validation': 285}.
Actual patch counts: {'test': 4560, 'train': 21278, 'validation': 4560}; total 30398.
Source images passing pixel reconstruction and complete frame coverage: 1899/1899.
PNG files reopened and checked against source pixels: 30398.
Padded patches: 0.
Shared UNI2-h/Virchow2 manifests byte identical: True.

Every source column, including original class IDs, recorded magnification and split, is retained verbatim.
Patch IDs use the full SHA-256 of canonical approved geometry plus source path/hash and native coordinates.
One physical lossless PNG is shared by both encoders. Model manifests reference paths relative to this run root.
No resize, stain/color normalization, EXIF transpose, tissue rejection or augmentation is performed.
Permitted mode conversions are documented per patch; unsupported alpha/modes fail explicitly.
ICC profiles are recorded by hash without applying a color transform; source metadata is not copied to PNGs.
Original bytes and filesystem metadata are checked after generation; saved artifact hashes are rechecked.
Relocation-related saved-mtime differences: 1013.
Saved source mtime stays unchanged in manifests; actual local mtime is separately reported.

See source_qc.csv for counts, full-frame coverage, exact reconstruction, padding and repeated-pixel work.
See patch_manifest.csv for all source provenance, coordinates, edge overlap, file/RGB hashes and padding.
See split_class_magnification_summary.csv for complete output strata and errors.csv for all failures.
Duplicate RGB groups: 0; cross-split groups: 0.
These may reflect identical background/overlapping content; no patch or source is removed or reassigned.
Exact source hashes and saved leakage/patient/sample groups are checked for cross-split overlap.
No patient-independent claim or biological tissue detection validation is made.
Held-out images undergo only this already fixed geometry and technical QC, without policy tuning.

COMPLETE.json is written only after all checks pass. Failed runs remain separate and receive no completion marker.
No model weights, encoder inference, features, classifiers or subsequent phases are executed.
