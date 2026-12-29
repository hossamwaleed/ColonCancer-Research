"""Read-only report preparation from existing audit measurements.

No new image descriptors, embeddings, stain decomposition, models, splits or
patches. Image decoding is limited to display-only review of 8 Normal and 7
Mixed originals; no biological labels are inferred from their appearance.
"""
import csv
import hashlib
import json
import math
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def digest(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for part in iter(lambda:stream.read(1024*1024),b''):
            value.update(part)
    return value.hexdigest()


def load_csv(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        return list(csv.DictReader(stream))


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8-sig'))


def save_json(path,value):
    with Path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)
        stream.write('\n')


def save_csv(path,rows,fields=None):
    fields=fields or list(dict.fromkeys(k for row in rows for k in row))
    with Path(path).open('x',encoding='utf-8',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def prepare(workspace):
    workspace=Path(workspace).resolve()
    prior=workspace/'outputs/CRC_VAL_NORM_Audit/audit_v1.0_20261223T213357030367Z'
    patches=workspace/'outputs/Phase17/patches_v1.0_20261223T185220741645Z'
    split=Path('D:/Dataset_Splits/run_4c32abb959757b67')
    review=Path('D:/Patch_Policy_Review/review_v1.0_20261223T175037484602Z')
    inputs={}
    def pin(path,expected=None):
        actual=digest(path)
        if expected is not None and actual!=expected:
            raise ValueError(f'Saved input fingerprint mismatch: {path}')
        inputs[str(path.resolve())]=actual
    # Reuse completed audits; no original dataset-wide scan or image QC replay.
    pin(prior/'AUDIT_COMPLETE.json')
    marker=load_json(prior/'AUDIT_COMPLETE.json')
    pin(prior/'output_hashes.json',marker['output_hashes_sha256'])
    for name,value in load_json(prior/'output_hashes.json').items():
        pin(prior/name,value)
    review_hashes=load_json(review/'output_hashes.json')
    pin(review/'output_hashes.json')
    for name in ('integrity_report.json','recommended_patch_policy.json','overall_policy_review.csv'):
        pin(review/name,review_hashes[name])
    rv=load_json(review/'integrity_report.json')
    expected=[v for k,v in rv['input_fingerprints_sha256'].items()
              if k.endswith('/Dataset_Splits/run_4c32abb959757b67/COMPLETE.json')]
    if len(expected)!=1:
        raise ValueError('Review does not uniquely pin the preserved split')
    pin(split/'COMPLETE.json',expected[0])
    for name,value in load_json(split/'COMPLETE.json')['files_sha256'].items():
        pin(split/name,value)
    pin(patches/'COMPLETE.json')
    pg_marker=load_json(patches/'COMPLETE.json')
    pin(patches/'output_hashes.json',pg_marker['output_hashes_sha256'])
    pg_hashes=load_json(patches/'output_hashes.json')
    for name in ('qc_report.json','source_qc.csv','approved_policy.json','patch_manifest.csv',
                 'models/uni2_h/patch_manifest.csv','models/virchow2/patch_manifest.csv',
                 'models/uni2_h/train_manifest.csv','models/uni2_h/validation_manifest.csv',
                 'models/uni2_h/test_manifest.csv','models/virchow2/train_manifest.csv',
                 'models/virchow2/validation_manifest.csv','models/virchow2/test_manifest.csv'):
        pin(patches/name,pg_hashes[name])
    if load_json(prior/'audit_summary.json')['audit_status']!='complete':
        raise ValueError('Previous NORM audit incomplete')
    external=load_csv(prior/'norm_inventory.csv')
    hgd=load_csv(prior/'crc_hgd_reference_inventory.csv')
    fixed=load_csv(split/'split_manifest.csv')
    excluded=load_csv(split/'excluded_images.csv')
    if len(hgd)!=1914 or len(external)!=741 or len(fixed)!=1899:
        raise ValueError('Saved source populations changed')
    eligible=[r for r in external if r['automated_disposition']=='technical_candidate_pending_histological_review']
    held=[r for r in external if r not in eligible]
    if len(eligible)!=740 or len(held)!=1:
        raise ValueError('Conditional eligible set differs from completed audit')
    target=workspace/'outputs/Phase20_Source_Bias_Audit'
    run=target/('audit_v1.0_'+datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ'))
    run.mkdir(parents=True,exist_ok=False)
    metrics=['gray_mean','gray_std','mean_saturation','pale_fraction','dark_fraction',
             'laplacian_variance','clipped_channel_fraction']
    groups={
        'CRC_HGD_all_1914':hgd,
        'CRC_HGD_tumor_grades_1899':[r for r in hgd if r['class_folder'].startswith('CRC_Grade')],
        'CRC_HGD_Normal_8':[r for r in hgd if r['class_folder']=='Normal_Colon'],
        'CRC_HGD_Mixed_7_separate':[r for r in hgd if r['class_folder']=='Mixed_Normal_Tumoral_Colon'],
        'CRC_VAL_NORM_all_741':external,'CRC_VAL_NORM_conditional_740':eligible,
        'CRC_VAL_NORM_sharpness_hold_1':held}
    for grade in (1,2,3):
        groups[f'CRC_HGD_Grade_{grade}']=[r for r in hgd if r.get('existing_class_label')==f'Grade {grade}']
    quality=[]
    for group,rows in groups.items():
        sizes=Counter(f"{r['width']}x{r['height']}" for r in rows)
        formats=Counter(r['format'] for r in rows)
        for metric in metrics:
            values=np.array([float(r[metric]) for r in rows],dtype=np.float64)
            quality.append({'group':group,'metric':metric,'unit':'unit_interval' if metric!='laplacian_variance'
                            else 'native_resolution_normalized_gray_Laplacian_variance',
                'n_image_records':len(rows),'minimum':float(values.min()),'q25':float(np.quantile(values,.25)),
                'median':float(np.median(values)),'q75':float(np.quantile(values,.75)),
                'maximum':float(values.max()),'mean':float(values.mean()),
                'source_dimensions':json.dumps(dict(sizes)), 'source_formats':json.dumps(dict(formats)),
                'measurement_status':'reaggregated_existing_audit_measurement; no_new_image_descriptor_extraction',
                'interpretation_limit':'class_mix_FOV_resolution_encoding_confounded; descriptive_not_inferential'})
    save_csv(run/'image_quality_comparison.csv',quality)
    # Within-source magnification summaries stay descriptive; no physical-scale equivalence assumed.
    by_mag=defaultdict(list)
    for row in hgd:
        by_mag[(row['class_folder'],row.get('magnification','unknown'))].append(row)
    mag_rows=[]
    for (folder,mag),rows in sorted(by_mag.items()):
        mag_rows.append({'source':'CRC-HGD','class_folder':folder,'magnification':mag,'images':len(rows),
                        'gray_mean_median':float(np.median([float(r['gray_mean']) for r in rows])),
                        'saturation_median':float(np.median([float(r['mean_saturation']) for r in rows])),
                        'physical_microns_per_pixel':'unknown_in_local_manifests'})
    mag_rows.append({'source':'CRC-VAL-HE-7K/NORM','class_folder':'NORM','magnification':'not_locally_documented',
                     'images':len(eligible),'gray_mean_median':float(np.median([float(r['gray_mean']) for r in eligible])),
                     'saturation_median':float(np.median([float(r['mean_saturation']) for r in eligible])),
                     'physical_microns_per_pixel':'0.5_publisher_description_not_per_file_verified'})
    save_csv(run/'magnification_context.csv',mag_rows)
    class_rows=[]
    folders=[('Normal','Normal_Colon'),('Grade 1','CRC_Grade__1__Well_Diff'),
             ('Grade 2','CRC_Grade__2__Mod_Diff'),('Grade 3','CRC_Grade__3__Poorly_Diff')]
    for label,folder in folders:
        count=sum(r['class_folder']==folder for r in hgd)
        class_rows.append({'source':'A_CRC_HGD','class_label':label,'available_image_records':count,
            'conditional_technical_candidates':count,'held_for_technical_review':0,
            'counterfactual_pooled_count_if_labels_approved':count,'verified_patient_mapping':'unavailable',
            'status':'dataset_labels_retained; Normal_requires_purity_and_identity_confirmation' if label=='Normal'
                     else 'preserved_existing_three_grade_records'})
        class_rows.append({'source':'B_CRC_VAL_HE_7K_audited_NORM_subset','class_label':label,
            'available_image_records':len(external) if label=='Normal' else 0,
            'conditional_technical_candidates':len(eligible) if label=='Normal' else 0,
            'held_for_technical_review':len(held) if label=='Normal' else 0,
            'counterfactual_pooled_count_if_labels_approved':len(eligible) if label=='Normal' else 0,
            'verified_patient_mapping':'unavailable',
            'status':'conditional_technical_only; not_histopathology_approved' if label=='Normal'
                     else 'no_graded_tumor_records_in_the_audited_subset; other_CRC_VAL_folders_not_examined'})
    class_rows.append({'source':'A_CRC_HGD','class_label':'Mixed_separate_not_pure_Normal',
        'available_image_records':7,'conditional_technical_candidates':7,'held_for_technical_review':0,
        'counterfactual_pooled_count_if_labels_approved':0,'verified_patient_mapping':'unavailable',
        'status':'excluded_from_four_class_pool; do_not_relabel_or_count_as_Normal'})
    save_csv(run/'class_source_distribution.csv',class_rows)
    normal_a=len(groups['CRC_HGD_Normal_8']);normal_b=len(eligible)
    tumors=len(groups['CRC_HGD_tumor_grades_1899'])
    total=tumors+normal_a+normal_b
    calculation={'status':'counterfactual_count_arithmetic_only; no_model_trained_or_evaluated',
        'assumption':'all_8_HGD_Normal_and_740_external_candidates_were_accepted_as_Normal; not_actual_integration',
        'total_candidate_records':total,'normal_records':normal_a+normal_b,
        'P_external_source_given_Normal':normal_b/(normal_a+normal_b),
        'P_Normal_given_external_audited_subset':1.0,
        'P_tumor_given_CRC_HGD_four_class_subset':tumors/(tumors+normal_a),
        'source_only_binary_rule_correct_records':tumors+normal_b,
        'source_only_binary_rule_errors':normal_a,
        'source_only_binary_rule_apparent_accuracy':(tumors+normal_b)/total,
        'source_only_binary_rule':'A->tumor, B->Normal; no distinction among tumor grades',
        'source_only_four_class_majority_lookup_correct_records':860+normal_b,
        'source_only_four_class_majority_lookup_apparent_accuracy':(860+normal_b)/total,
        'source_only_four_class_lookup':'A->Grade_1, B->Normal; labels used only for illustrative table counts',
        'observed_raw_file_format_source_rule':'JPEG->A; TIFF->B',
        'observed_raw_format_source_rule_fraction_correct':sum(r['format']=='JPEG' for r in hgd)+sum(r['format']=='TIFF' for r in eligible),
        'observed_raw_format_source_rule_n':len(hgd)+len(eligible),
        'within_Normal_raw_format_rule_fraction_correct':(sum(r['format']=='JPEG' for r in groups['CRC_HGD_Normal_8'])
                                                          +sum(r['format']=='TIFF' for r in eligible))/(normal_a+normal_b),
        'pixel_only_source_classifier_accuracy':None,
        'statistical_independence_established':False,
        'all_evaluation_scores_are_unmeasured':True}
    calculation['observed_raw_format_source_rule_fraction_correct']/=calculation['observed_raw_format_source_rule_n']
    assert (total,normal_a+normal_b,tumors+normal_b)==(2647,748,2639)
    save_json(run/'source_class_confounding_arithmetic.json',calculation)
    pairs=defaultdict(list)
    for row in excluded:
        if row['class_folder']=='Normal_Colon':
            pairs[row['candidate_key']].append(row['relative_path'])
    save_json(run/'same_source_normal_filename_evidence.json',{'status':'unverified_filename_groups_not_patient_identity',
        'groups':dict(pairs),'group_count':len(pairs),'can_populate_three_partitions_without_breaking_guards':len(pairs)>=3,
        'verified_independent_group_count':None})
    all_sources=[]
    eligible_names={r['relative_path'] for r in eligible}
    for r in hgd+external:
        all_sources.append({'dataset':r['dataset'],'relative_path':r['relative_path'],
            'absolute_path':r['absolute_path'],'sha256':r['sha256'],'rgb_sha256':r['rgb_sha256'],
            'size_bytes':r['size_bytes'],'mtime_ns':r['mtime_ns'],'class_folder':r['class_folder'],
            'candidate_status':('conditional_external_candidate' if r['relative_path'] in eligible_names
                                else 'external_sharpness_hold') if r['dataset']=='CRC-VAL-HE-7K' else 'preserved_HGD_record',
            'source_hash_evidence':'reused_from_completed_NORM_audit; not_a_new_full_image_audit'})
    save_csv(run/'evidence_source_records.csv',all_sources)
    pg_rows=load_csv(patches/'source_qc.csv')
    split_counts=Counter((r['grade_label'],r['split']) for r in fixed)
    patch_counts=Counter()
    for row in pg_rows:
        patch_counts[(row['grade_label'],row['split'])]+=int(row['generated_patches'])
    save_csv(run/'preserved_three_class_split_summary.csv',[
        {'grade_label':g,'existing_split':s,'original_image_records':n,'preserved_Phase17_patches':patch_counts[(g,s)],
         'patient_independent_split_verified':False,'new_split_created':False}
        for (g,s),n in sorted(split_counts.items())])
    visual_records=[]
    directly_read={}
    for folder in ('Normal_Colon','Mixed_Normal_Tumoral_Colon'):
        rows=sorted((r for r in hgd if r['class_folder']==folder),key=lambda r:r['relative_path'])
        contact=Image.new('RGB',(4*328,math.ceil(len(rows)/4)*350),'white')
        draw=ImageDraw.Draw(contact)
        for index,row in enumerate(rows):
            path=Path(row['absolute_path'])
            before=path.stat()
            if digest(path)!=row['sha256']:
                raise ValueError(f'Source changed since cached audit: {path}')
            with Image.open(path) as image:
                image.load()
                view=image.copy()
                view.thumbnail((320,320))
            x,y=(index%4)*328,(index//4)*350
            contact.paste(view,(x,y))
            draw.text((x,y+322),path.name[:45],fill='black')
            draw.text((x,y+336),row.get('magnification','unknown'),fill='black')
            directly_read[str(path)]= {'sha256':row['sha256'],'size_bytes':before.st_size,'mtime_ns':before.st_mtime_ns}
            visual_records.append({'panel':index,'dataset':'CRC-HGD-v1','class_folder':folder,
                'relative_path':row['relative_path'],'sha256':row['sha256'],
                'review_scope':'display_only_technical_context; no_new_histopathological_label',
                'histological_approval':'not_adjudicated'})
        contact.save(run/f'{folder}_visual_review.png')
    save_csv(run/'visual_review_manifest.csv',visual_records)
    summary={'run_directory':str(run),'input_hashes_before':inputs,'directly_read_originals':directly_read,
             'cached_HGD_record_count':len(hgd),'cached_NORM_record_count':len(external),
             'conditional_external_records_reviewed_in_saved_tables':len(eligible),
             'external_images_individually_visually_adjudicated':False,
             'cached_external_visual_review':str(prior/'visual_assessment.json'),
             'prior_NORM_audit':str(prior),'prior_Phase17_run':str(patches),
             'no_new_feature_extraction':True,'no_models_or_training':True,
             'no_new_split_or_patches':True,'analysis_scope':'descriptive_audit_and_counterfactual_design_only'}
    save_json(run/'analysis_context.json',summary)
    print(run)
    print(json.dumps(calculation,indent=2))
    return run


if __name__=='__main__':
    prepare(Path.cwd())
