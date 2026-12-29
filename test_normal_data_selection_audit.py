"""Synthetic metadata-only tests; never download or open histopathology images."""
import tempfile
import unittest
from pathlib import Path

import normal_data_selection_audit as a
from prefeature.core import table


def metadata():
    return {"Patch ID": "1", "Patch Name": "cell_a", "WSI Name": "slide1", "Institution Name": "ORF-SMH-123",
        "Patch Top Left X": "0", "Patch Top Left Y": "0", "Patch Bot Right X": "2720", "Patch Bot Right Y": "2720",
        "WSI Width": "10000", "WSI Height": "10000", "PPM": "0.2", "Magnification": "40",
        "Staining Information": "", "Tissue Type": "colon"}


def annotations():
    return {"patch image id": "1", "LBC": "1", "GD": "1", "GL": "1", "LP": "1", "BBNGC": "1",
            **{k: "0" for k in a.FOREIGN}}


class MetadataSelectionTests(unittest.TestCase):
    def test_candidate_is_never_diagnosed_normal_or_training_approved(self):
        result = a.classify(metadata(), annotations())
        self.assertEqual(result["selection_status"], "DOWNLOAD_REVIEW_CANDIDATE_NOT_APPROVED_NORMAL")
        self.assertFalse(result["approved_for_training"])
        self.assertFalse(result["normal_diagnosis_verified_per_image"])
        self.assertIn("magnification_csv_vs_cohort", result["review_flags"])
        self.assertEqual(result["individual_image_download_url"], "")

    def test_LBC_alone_is_insufficient_for_shortlist(self):
        result = a.classify(metadata(), {**annotations(), "LP": "0"})
        self.assertIn("not_selected_for_crypt", result["exclusion_or_hold_reasons"])

    def test_HPS_and_unknown_source_excluded(self):
        for institution, expected in (("KGH_ORF_COLON_5_1_Slide01", "HPS"), ("ORF_COLON_3_1_1_Slide07", "unresolved")):
            result = a.classify({**metadata(), "Institution Name": institution}, annotations())
            self.assertEqual(result["selection_status"], "EXCLUDED_FROM_CURRENT_DOWNLOAD_SHORTLIST")
            self.assertIn(expected, result["exclusion_or_hold_reasons"])
        self.assertEqual(a.source_cohort("O_2024_unknown"), "UNRESOLVED_ORF")

    def test_SRI_scale_hold_and_unresolved_PPM_units(self):
        result = a.classify({**metadata(), "Institution Name": "SRI-GI-745-A1"}, annotations())
        self.assertEqual(result["selection_status"], "HOLD_SCALE_PROVENANCE_REVIEW")
        self.assertIn("PPM_csv_vs", result["review_flags"])
        self.assertEqual(result["mpp_documented_cohort"], .25)
        self.assertFalse(result["mpp_verified_for_downloaded_image"])

    def test_foreign_tissue_invalid_box_and_conflicts_hold(self):
        for m, ann, conflict in ((metadata(), {**annotations(), "SBC": "1"}, False),
                                ({**metadata(), "Patch Bot Right X": "20000"}, annotations(), False),
                                (metadata(), annotations(), True)):
            result = a.classify(m, ann, conflict)
            self.assertEqual(result["selection_status"], "EXCLUDED_FROM_CURRENT_DOWNLOAD_SHORTLIST")

    def test_accession_family_is_precautionary_not_patient(self):
        g1, evidence = a.conservative_group("SRI-GI-745-A1", "w1")
        g2, _ = a.conservative_group("SRI-GI-745-A2", "w2")
        self.assertEqual(g1, g2)
        self.assertIn("not_verified_patient", evidence)
        self.assertNotEqual(a.conservative_group("ORF-SMH-123", "w3")[0], g1)

    def test_duplicate_join_preserves_occurrences_and_detects_changed_annotation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for batch in a.BATCHES:
                m, ann = metadata(), annotations()
                if batch == 21:
                    ann["LP"] = "0"
                table(root/f"colon_metadata_batch_{batch}.csv", [m, m] if batch == 18 else [m])
                table(root/f"colon_annotations_batch_{batch}.csv", [ann, ann] if batch == 18 else [ann])
            canonical, occurrences, _, duplicates = a.join_records(root)
            self.assertEqual(len(occurrences), 5)
            self.assertEqual(len(canonical), 1)
            self.assertTrue(duplicates[0]["metadata_annotation_conflict"])
            self.assertFalse(canonical[0]["approved_for_training"])
            self.assertIn("conflicting_metadata", canonical[0]["exclusion_or_hold_reasons"])

    def test_join_refuses_missing_annotation_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for batch in a.BATCHES:
                table(root/f"colon_metadata_batch_{batch}.csv", [metadata()])
                table(root/f"colon_annotations_batch_{batch}.csv", [annotations()] if batch != 20 else [], list(annotations()))
            with self.assertRaisesRegex(ValueError, "coverage"):
                a.join_records(root)


if __name__ == "__main__":
    unittest.main()
