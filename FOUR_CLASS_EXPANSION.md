# Four-class CRC expansion: audit before a new split

The active task is now **Normal / Grade 1 / Grade 2 / Grade 3**. Phase 18 is
deferred. Historical three-class artifacts and their configurations remain
unchanged. New real-data execution belongs in Colab with Drive mounted.

Open the existing notebook in Colab, run section 1 to mount Drive, then run
only **Four-class expansion — A1** at the end. Do not use Run all. The section
embeds the standalone implementation; no repository checkout or local data
upload is needed when the saved files are already on Drive.

## Existing evidence and the immediate blocker

The completed three-class split's `source_audit_report.md` and
`excluded_images.csv` establish the following **previously measured** counts:

| Folder | Sources | Previous primary class ID |
| --- | ---: | ---: |
| CRC_Grade__1__Well_Diff | 860 | 0 |
| CRC_Grade__2__Mod_Diff | 712 | 1 |
| CRC_Grade__3__Poorly_Diff | 327 | 2 |
| Normal_Colon | 8 | Not assigned; new registry reserves 3 |
| Mixed_Normal_Tumoral_Colon | 7 | Outside the four-class task |

Thus 1,907 source records are four-class **candidates**, including the eight
unapproved Normal records. Candidate counts are not approved eligibility.
The previous audit found all eight Normal sources to be RGB JPEGs, 800×800,
with two sources at each of 4x, 10x, 20x and 40x. A read-only local folder
enumeration also found eight files; no new real-data decoding was run locally.

Their saved `candidate_key` values are `01_Normal__1` and `02_Normal__1`, each
with four magnifications. These are unverified filename groups, not confirmed
patients/specimens. Conservatively keeping each group together leaves only
two Normal groups. Those two groups cannot populate train, validation and
test with Normal represented in each partition. Breaking them to force
70/15/15 would not resolve this problem scientifically.

No authoritative patient/sample map was present in the prior audit. A new
split requires resolving Normal labels/tissue purity and specimen identity,
reviewing similarity candidates, and establishing enough defensible groups.
Extra Normal images are useful only when their provenance and independence
are established; arbitrary additional patches cannot add independent sources.

These facts do **not** claim completion of the new near-duplicate audit.
Current near-duplicate, approved-eligibility, new split and new patch counts
remain unknown until the corresponding Drive stages actually execute.

## A1 implementation

`four_class_registry_audit.py` reads the exact saved audit, split, Phase 16,
preprocessing and Phase 17 artifacts. It checks their saved fingerprints,
enumerates registered source folders, checks current image byte hashes, and
records additions, missing files, unsupported modes and technical warnings.
It preserves saved magnification labels and original class labels/IDs.
Normal is derived from its explicit registered folder, never image appearance.
Mixed remains outside the task and is retained in the uncertainty report.

New screening compares Normal against other Normal sources and every other
registered image, including Mixed as an out-of-scope reference. It records
byte/RGB exact matches and near candidates from dHash plus 32×32 RGB RMSE
under eight audit-only orientations. It does not prove shared specimens and
can miss cropped, stained or spatially related views. Candidates require
human review. No image is relabeled, deleted or moved.

The provisional registry separates technical eligibility from eligibility for
a new split. Verified identity tokens are scoped by an explicit namespace;
sample-to-patient conflicts are blockers. Exact matches, verified IDs,
unverified filename guards and pending similarity pairs are connected
transitively to report conservative grouping feasibility. These groups are
not called verified independent patients.

Results go to a new directory:

```text
/content/drive/MyDrive/ColonCancer_Research/Results/Four_Class_Expansion/
    registry_audit_v1.0_<UTC>/
```

The principal files are `audit_report.md`, `stage_status.json`,
`four_class_registry.csv`, `class_distribution.csv`, `image_integrity.csv`,
`exact_normal_overlap.csv`, `near_duplicate_candidates.csv`,
`label_consistency.csv`, `source_provenance.csv`,
`exclusions_uncertainties.csv`, `three_partition_feasibility.csv`,
`verified_metadata_template.csv` and `output_hashes.json`.

`AUDIT_COMPLETE.json` certifies only successful audit computation; it does
not approve Normal or authorize a split. No four-class `COMPLETE.json`,
split, patches, embeddings, classifiers or interpretability are produced.

## Authoritative evidence

If available, set `FC_VERIFIED_METADATA` to the Drive path of a verified CSV:

```text
relative_path,verified_label,verified_sample_id,verified_patient_id,identifier_namespace,verification_status,source_reference
```

Supplied evidence must have `verification_status=verified` and a real source
reference. Any supplied ID needs an explicit namespace to prevent accidental
collisions across institutions or registries. A conflicting verified label is
reported for human adjudication and never assigned automatically. A blank
generated template is not verification or approval.

## Subsequent stages, in order

1. Complete A1 on Drive and resolve its blockers using authoritative evidence.
2. Create a separately versioned four-class image/specimen split. Maintain
   all related sources in one partition; do not reuse the old split as final.
3. Reassess deterministic model preprocessing from the pinned saved specs
   and the approved patch policy using the new training subset only.
4. Generate four-class patches in a new directory only after validation.
5. Start frozen extraction only under a later authorized Phase 18 task.

This change implements step 1's audit and provisional registry only because
the existing evidence already exposes an unresolved split-feasibility and
identity decision. It intentionally contains no speculative downstream code.
Cross-attention, image-level aggregation, four-class classifiers and their
evaluation remain later work. Evaluation must use original source images as
the statistical unit and patient/specimen groups wherever verified.

## Synthetic verification

```text
python -m unittest discover -s . -p test_four_class_registry_audit.py -v
node tools/embed_four_class.cjs
```

Tests use generated fixtures only. The production entry point refuses a local
environment. No real images are audited locally and no encoder is loaded.
