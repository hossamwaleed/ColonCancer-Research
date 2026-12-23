"""Synthetic tests only; never inspect the user's dataset or load any model."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
sys.path.insert(0, str(Path(__file__).resolve().parent))
import four_class_registry_audit as a


def row(path, **kwargs):
    return {"relative_path": path, "class_folder": path.split('/')[0],
            "sha256": a.digest_bytes(path.encode()), "pixel_sha256": "",
            "candidate_key": "", "identifier_namespace": "", "verified_sample_id": "",
            "verified_patient_id": "", "class_label": "Normal", "class_id": "3",
            "in_four_class_scope": True, "source_matches_saved_hash": True,
            "technical_status": "decoded_single_frame_supported_mode", **kwargs}


class RegistryTests(unittest.TestCase):
    def test_existing_grade_ids_unchanged_and_normal_id_added(self):
        mapping = a.class_definitions([{"class_folder": f"G{i}", "grade_label": f"Grade {i}",
                                        "class_id": str(i-1)} for i in (1, 2, 3)])
        self.assertEqual(mapping['G1']['class_id'], '0')
        self.assertEqual(mapping['G3']['label'], 'Grade 3')
        self.assertEqual(mapping[a.NORMAL_FOLDER]['class_id'], '3')
        self.assertNotIn(a.MIXED_FOLDER, mapping)

    def test_normal_label_never_approved_from_folder_or_pixels(self):
        r = row('Normal_Colon/4x/01_Normal_4x_1.jpg')
        result = a.eligibility(r, {}, set(), set())
        self.assertTrue(result['technically_eligible'])
        self.assertFalse(result['eligible_for_new_split'])
        self.assertIn('confirmation_pending', result['eligibility_reasons'])
        approved = a.eligibility(r, {'verified_label': 'Normal', 'verified_patient_id': 'P1'}, set(), set())
        self.assertTrue(approved['eligible_for_new_split'])
        conflict = a.eligibility(r, {'verified_label': 'Grade 1', 'verified_patient_id': 'P1'}, set(), set())
        self.assertFalse(conflict['eligible_for_new_split'])
        self.assertEqual(r['class_label'], 'Normal')

    def test_two_filename_groups_cannot_populate_three_partitions(self):
        records = []
        for number in (1, 2):
            for mag in ('4x', '10x', '20x', '40x'):
                path=f'Normal_Colon/{mag}/{number:02d}_Normal_{mag}_1.jpg'
                r=row(path, **a.name_evidence(path))
                r.update(technically_eligible=True, eligible_for_new_split=False)
                records.append(r)
        groups=a.conservative_groups(records)
        for r in records:
            r['conservative_leakage_group']=groups[r['relative_path']]
        self.assertEqual(len(set(groups.values())), 2)
        report=a.group_feasibility(records)[0]
        self.assertFalse(report['three_partition_representation_possible_under_guard'])
        self.assertFalse(report['groups_are_verified_patients'])

    def test_transitive_duplicate_and_scoped_specimen_grouping(self):
        records=[row('A/a.png',sha256='a'*64), row('B/b.png',sha256='a'*64,
                 identifier_namespace='hospital1',verified_sample_id='S1'),
                 row('B/c.png',identifier_namespace='hospital1',verified_sample_id='S1'),
                 row('C/d.png',identifier_namespace='hospital2',verified_sample_id='S1')]
        groups=a.conservative_groups(records)
        self.assertEqual(groups['A/a.png'],groups['B/c.png'])
        self.assertNotEqual(groups['B/c.png'],groups['C/d.png'])
        self.assertEqual(groups,a.conservative_groups(list(reversed(records))))

    def test_changed_source_is_not_eligible(self):
        result=a.eligibility(row('Normal_Colon/x.png',source_matches_saved_hash=False),
                             {'verified_label':'Normal','verified_patient_id':'P'},set(),set())
        self.assertFalse(result['technically_eligible'])
        self.assertFalse(result['eligible_for_new_split'])

    def test_near_duplicate_screen_detects_orientation_without_relabeling(self):
        rng=np.random.default_rng(2026)
        image=Image.fromarray(rng.integers(0,256,(64,64,3),dtype=np.uint8))
        rotated=image.transpose(Image.Transpose.ROTATE_90)
        left=row('Normal_Colon/a.png',pixel_sha256='p1')
        right=row('G1/b.png',class_label='Grade 1',pixel_sha256='p2')
        views={left['relative_path']:a.compact_view(image),right['relative_path']:a.compact_view(rotated)}
        variants={left['relative_path']:a.normal_views(image)}
        exact,near,count=a.normal_pair_audit([left,right],views,variants,0,0.0)
        self.assertEqual(count,1)
        self.assertEqual(len(exact),0)
        self.assertEqual(len(near),1)
        self.assertTrue(near[0]['cross_folder'])
        self.assertEqual(near[0]['review_decision'],'')
        self.assertEqual(left['class_label'],'Normal')

    def test_exact_decoded_cross_class_overlap_and_pending_pair_guard(self):
        image=Image.new('RGB',(24,24),(150,30,60))
        left=row('Normal_Colon/a.png',pixel_sha256='same-pixels')
        right=row('G1/b.png',class_label='Grade 1',pixel_sha256='same-pixels')
        views={r['relative_path']:a.compact_view(image) for r in (left,right)}
        exact,near,_=a.normal_pair_audit([left,right],views,{left['relative_path']:a.normal_views(image)})
        self.assertEqual(len(exact),1)
        self.assertEqual(exact[0]['evidence'],'exact_decoded_RGB')
        self.assertFalse(near)
        result=a.eligibility(left,{},set(),{left['relative_path'],right['relative_path']})
        self.assertFalse(result['technically_eligible'])
        # A review-only pair guards both sources without declaring shared identity.
        x,y=row('Normal_Colon/x.png'),row('G1/y.png')
        guarded=a.conservative_groups([x,y],[(x['relative_path'],y['relative_path'])])
        self.assertEqual(guarded[x['relative_path']],guarded[y['relative_path']])

    def test_corrupt_image_reports_error_without_modifying_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            source=Path(temp)/'bad.jpg'
            source.write_bytes(b'not an image')
            digest=a.digest_file(source)
            result,view,variants=a.inspect_source(source,{'sha256':digest},normal=True)
            self.assertEqual(result['technical_status'],'needs_review')
            self.assertTrue(result['error'])
            self.assertIsNone(view)
            self.assertIsNone(variants)
            self.assertEqual(a.digest_file(source),digest)

    def test_invalid_verified_metadata_and_conflicting_patient_ids(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'verified.csv'
            records=[{'relative_path':'N/a.png','verified_label':'Normal','verified_sample_id':'S',
                      'verified_patient_id':'P1','identifier_namespace':'site','verification_status':'verified',
                      'source_reference':'curator-register'},
                     {'relative_path':'N/b.png','verified_label':'Normal','verified_sample_id':'S',
                      'verified_patient_id':'P2','identifier_namespace':'site','verification_status':'verified',
                      'source_reference':'curator-register'}]
            a.write_csv(path,records,a.IDENTITY_COLUMNS)
            _,conflicts=a.verified_evidence(path,{'N/a.png','N/b.png'})
            self.assertEqual(len(conflicts),1)
            with self.assertRaisesRegex(ValueError,'unknown source'):
                a.verified_evidence(path,{'N/a.png'})

    def test_real_execution_refuses_local_environment(self):
        with self.assertRaises((RuntimeError,ValueError)):
            a.assert_colab_drive(Path.cwd())


class AuditIntegrationTests(unittest.TestCase):
    def test_integrity_failure_never_certifies_audit(self):
        with tempfile.TemporaryDirectory() as temp:
            project=Path(temp)
            dataset=project/'Dataset'
            baseline=[]
            previous=[]
            for i,folder in enumerate(('G1','G2','G3',a.NORMAL_FOLDER)):
                path=dataset/folder/'a.png'
                path.parent.mkdir(parents=True)
                if folder==a.NORMAL_FOLDER:
                    path.write_bytes(b'corrupt image')
                else:
                    Image.new('RGB',(12,12),(i*50,20,30)).save(path)
                r={'relative_path':path.relative_to(dataset).as_posix(),'class_folder':folder,
                   'sha256':a.digest_file(path),'grade_label':f'Grade {i+1}' if i<3 else '',
                   'magnification':'unknown','candidate_key':''}
                baseline.append(r)
                if i<3:
                    previous.append({**r,'class_id':str(i),'split':'train'})
            context=(dataset,baseline,previous,a.class_definitions(previous),{}, {})
            with patch.object(a,'assert_colab_drive'),patch.object(a,'load_saved_context',return_value=context):
                run=a.run_registry_audit(project)
            self.assertFalse(a.read_json(run/'stage_status.json')['audit_execution_complete'])
            self.assertFalse((run/'AUDIT_COMPLETE.json').exists())
            self.assertFalse((run/'COMPLETE.json').exists())

    def test_synthetic_audit_stops_without_split_or_patches(self):
        with tempfile.TemporaryDirectory() as temp:
            project=Path(temp)
            dataset=project/'Dataset'
            baseline=[]
            previous=[]
            for index,folder in enumerate(['G1','G2','G3',a.NORMAL_FOLDER,a.MIXED_FOLDER]):
                for number in range(8 if folder==a.NORMAL_FOLDER else 1):
                    if folder==a.NORMAL_FOLDER:
                        mag=('4x','10x','20x','40x')[number%4]
                        name=f'{number//4+1:02d}_Normal_{mag}_1.png'
                    else:
                        mag,name='4x','one_4x.png'
                    path=dataset/folder/mag/name
                    path.parent.mkdir(parents=True,exist_ok=True)
                    rgb=Image.fromarray(np.random.default_rng(index*100+number).integers(0,256,(64,64,3),dtype=np.uint8))
                    rgb.save(path)
                    relative=path.relative_to(dataset).as_posix()
                    baseline.append({'relative_path':relative,'class_folder':folder,'sha256':a.digest_file(path),
                                     'grade_label':f'Grade {index+1}' if index<3 else '',
                                     **a.name_evidence(relative)})
                    if index<3:
                        previous.append({**baseline[-1],'class_id':str(index),'split':'train'})
            originals={p:a.digest_file(p) for p in dataset.rglob('*.png')}
            context=(dataset,baseline,previous,a.class_definitions(previous),{}, {})
            with patch.object(a,'assert_colab_drive'),patch.object(a,'load_saved_context',return_value=context):
                run=a.run_registry_audit(project,hamming_limit=0,rmse_limit=0.0)
            status=a.read_json(run/'stage_status.json')
            self.assertEqual(status['normal_images_present'],8)
            self.assertEqual(status['registry_status'],'provisional_pending_review')
            self.assertFalse(status['split_created'])
            self.assertFalse(status['patches_generated'])
            self.assertFalse((run/'COMPLETE.json').exists())
            self.assertTrue((run/'AUDIT_COMPLETE.json').exists())
            self.assertFalse(a.read_json(run/'AUDIT_COMPLETE.json')['split_authorized'])
            registry,_=a.read_csv(run/'four_class_registry.csv')
            self.assertEqual(len(registry),11)
            self.assertEqual({r['class_id'] for r in registry if r['class_folder']==a.NORMAL_FOLDER},{'3'})
            self.assertTrue(all(r['new_split']=='' for r in registry))
            feasibility,_=a.read_csv(run/'three_partition_feasibility.csv')
            normal=next(r for r in feasibility if r['class_folder']==a.NORMAL_FOLDER)
            self.assertEqual(normal['conservative_groups'],'2')
            for source,digest in originals.items():
                self.assertEqual(a.digest_file(source),digest)
            for name,digest in a.read_json(run/'output_hashes.json').items():
                self.assertEqual(a.digest_file(run/name),digest)


if __name__=='__main__':
    unittest.main()
