"""Synthetic tests for the focused audit, without real dataset processing."""
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
sys.path.insert(0,str(Path(__file__).resolve().parent))
import audit_crc_val_norm as audit


class FocusedAuditTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        self.root=Path(self.temp.name)
        self.rgb=Image.fromarray(np.random.default_rng(2026).integers(0,256,(224,224,3),dtype=np.uint8))

    def tearDown(self):
        self.temp.cleanup()

    def inspect(self,name,dataset='CRC-VAL-HE-7K'):
        row,view,_=audit.inspect(self.root/name,dataset,name)
        row['key']=dataset+'/'+name
        return row,view

    def test_exact_pixels_across_formats_and_full_provenance(self):
        self.rgb.save(self.root/'a.tif')
        self.rgb.save(self.root/'b.png')
        a,av=self.inspect('a.tif')
        b,bv=self.inspect('b.png')
        self.assertNotEqual(a['sha256'],b['sha256'])
        self.assertEqual(a['rgb_sha256'],b['rgb_sha256'])
        result=audit.audit_pairs([a,b],[],{a['key']:av,b['key']:bv})
        self.assertEqual(len(result['exact_within']),1)
        self.assertEqual(result['within_comparisons'],1)
        self.assertEqual(result['exact_within'][0]['evidence'],'decoded_RGB')
        self.assertEqual(a['width'],224)
        self.assertTrue(a['absolute_path'].endswith('a.tif'))

    def test_jpeg_reencoding_is_review_candidate_not_proven_identity(self):
        self.rgb.save(self.root/'a.tif')
        self.rgb.save(self.root/'b.jpg',quality=98,subsampling=0)
        a,av=self.inspect('a.tif')
        b,bv=self.inspect('b.jpg')
        result=audit.audit_pairs([a,b],[],{a['key']:av,b['key']:bv})
        self.assertFalse(result['exact_within'])
        self.assertEqual(len(result['near_within']),1)
        self.assertEqual(result['near_within'][0]['review_decision'],'')
        self.assertEqual(result['near_within'][0]['evidence'],'unverified_similarity_candidate')

    def test_cross_dataset_overlap_preserves_dataset_and_split(self):
        self.rgb.save(self.root/'norm.tif')
        self.rgb.save(self.root/'crc.png')
        a,av=self.inspect('norm.tif')
        b,bv=self.inspect('crc.png','CRC-HGD-v1')
        b.update(existing_split='test',class_folder='Normal_Colon')
        result=audit.audit_pairs([a],[b],{a['key']:av,b['key']:bv})
        self.assertEqual(result['cross_comparisons'],1)
        self.assertEqual(len(result['exact_cross']),1)
        self.assertEqual(result['exact_cross'][0]['other_existing_split'],'test')
        self.assertEqual(len(result['nearest_cross']),1)

    def test_corrupt_and_low_contrast_do_not_become_approved_normal(self):
        (self.root/'bad.tif').write_bytes(b'invalid image')
        bad,view=self.inspect('bad.tif')
        self.assertNotEqual(bad['status'],'decoded_RGB_single_frame')
        self.assertIsNone(view)
        self.assertTrue(bad['error'])
        Image.new('RGB',(224,224),'white').save(self.root/'blank.tif')
        blank,_=self.inspect('blank.tif')
        self.assertIn('pale_or_background_dominated_review',blank['quality_flags'])
        self.assertEqual(blank['histological_label_review'],'not_individually_adjudicated')
        self.assertEqual(blank['verified_patient_id'],'')

    def test_grouping_is_transitive_and_read_only_scan_stays_in_norm(self):
        groups=audit.components(['a','b','c'],[{'left_key':'a','right_key':'b'},
                                           {'left_key':'b','right_key':'c'}])
        self.assertEqual(len(set(groups.values())),1)
        norm=self.root/'NORM'
        norm.mkdir()
        self.rgb.save(norm/'one.tif')
        sibling=self.root/'TUM'
        sibling.mkdir()
        self.rgb.save(sibling/'unrelated.tif')
        before=audit.file_sha(norm/'one.tif')
        files,links=audit.enumerate_files(norm)
        self.assertEqual(files,['one.tif'])
        self.assertFalse(links)
        audit.inspect(norm/'one.tif','CRC-VAL-HE-7K','one.tif')
        self.assertEqual(audit.file_sha(norm/'one.tif'),before)
        self.assertEqual(sorted(p.name for p in norm.iterdir()),['one.tif'])


if __name__=='__main__':
    unittest.main()
