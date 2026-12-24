"""Read-only focused CRC-VAL-HE-7K/NORM audit; comparison-only CRC-HGD references.

Does not augment, split, mix, generate patches, normalize source images, load
models or make histopathological diagnoses. Outputs are separate audit reports.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
import platform
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import PIL
from PIL import Image, ImageDraw, ImageFile, ImageOps

ImageFile.LOAD_TRUNCATED_IMAGES = False
VERSION = "1.0"
PUBLISHER_URL = "https://zenodo.org/records/1214456"
RULES = {"near_phash_max": 8, "near_dhash_max": 10, "near_gray_ncc_min": 0.97,
         "near_rgb_rmse_max": 0.15, "loose_phash_max": 14, "loose_dhash_max": 16,
         "loose_gray_ncc_min": 0.90, "pale_fraction_review": 0.80,
         "dark_fraction_review": 0.80, "low_gray_std_review": 0.025,
         "low_laplacian_variance_review": 0.0003}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024*1024), b""):
            value.update(chunk)
    return value.hexdigest()


def load_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_csv(path, rows, fields=None):
    fields = fields or list(dict.fromkeys(k for r in rows for k in r)) or ["status"]
    with Path(path).open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path, value):
    with Path(path).open("x", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")


def safe_path(root, relative):
    require(relative and ":" not in relative and "\\" not in relative
            and all(v not in {"", ".", ".."} for v in relative.split("/")), "Unsafe relative path")
    path = (Path(root) / relative).resolve()
    require(Path(root).resolve() in path.parents, "Source path escapes declared root")
    return path


def enumerate_files(root):
    files, links = [], []
    require(root.is_dir() and not root.is_symlink(), f"Missing/linked source root: {root}")
    for folder, subdirs, names in os.walk(root, followlinks=False):
        for name in list(subdirs):
            path = Path(folder) / name
            if path.is_symlink():
                subdirs.remove(name)
                links.append(path.relative_to(root).as_posix())
        for name in names:
            path = Path(folder) / name
            if path.is_symlink():
                links.append(path.relative_to(root).as_posix())
            else:
                files.append(path.relative_to(root).as_posix())
    return sorted(files), sorted(links)


def bits_to_int(bits):
    return int.from_bytes(np.packbits(np.asarray(bits, dtype=bool).ravel()).tobytes(), "big")


def fingerprints(rgb):
    # Analytical downsampling for comparisons only; never saved as training data.
    gray_image = ImageOps.grayscale(rgb)
    gray32 = np.asarray(gray_image.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float64)
    grid = np.arange(32)
    cosines = np.cos(math.pi * (2*grid[None, :]+1) * grid[:8, None] / 64)
    dct = cosines @ gray32 @ cosines.T
    ac = dct.ravel()[1:]
    phash = bits_to_int(ac > np.median(ac))  # 63 AC bits; DC excluded.
    dh = np.asarray(gray_image.resize((9, 8), Image.Resampling.LANCZOS))
    dhash = bits_to_int(dh[:, 1:] > dh[:, :-1])
    thumb = np.asarray(rgb.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32) / 255
    flat = (gray32 / 255).ravel().astype(np.float32)
    centered = flat-flat.mean()
    norm = float(np.linalg.norm(centered))
    unit = centered / norm if norm > 1e-8 else np.zeros_like(centered)
    return {"phash": phash, "dhash": dhash, "thumbnail": thumb,
            "gray_unit": unit, "constant_thumbnail": norm <= 1e-8}


def metadata_value(value):
    if isinstance(value, bytes):
        return {"byte_length": len(value), "sha256": sha(value)}
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, (tuple, list)):
        return [metadata_value(v) for v in value]
    return str(value)


def inspect(path, dataset_name, relative, expected=None):
    before = path.stat()
    data = path.read_bytes()
    row = {"dataset": dataset_name, "relative_path": relative, "absolute_path": str(path.resolve()),
           "sha256": sha(data), "size_bytes": len(data), "mtime_ns": before.st_mtime_ns,
           "class_folder": "NORM" if dataset_name == "CRC-VAL-HE-7K" else relative.split('/')[0],
           "is_target_norm": dataset_name == "CRC-VAL-HE-7K", "status": "needs_review",
           "width": "", "height": "", "format": "", "mode": "", "frames": "",
           "rgb_sha256": "", "phash63": "", "dhash64": "", "quality_flags": "",
           "error": "", "source_matches_existing_manifest": "not_applicable" if expected is None else False,
           "verified_patient_id": "", "verified_specimen_id": "",
           "identity_status": "unavailable; filename suffix is not an inferred patient ID",
           "histological_label_review": "not_individually_adjudicated"}
    if expected is not None:
        row["source_matches_existing_manifest"] = (row["sha256"] == expected["sha256"])
        row["existing_split"] = expected.get("split", "outside_previous_primary_task")
        row["existing_class_label"] = expected.get("grade_label", "")
        row["magnification"] = expected.get("magnification", "unknown")
    view, metadata = None, {}
    try:
        with Image.open(io.BytesIO(data)) as image:
            row.update(width=image.width, height=image.height, mode=image.mode,
                       format=image.format, frames=getattr(image, "n_frames", 1),
                       exif_orientation=str(image.getexif().get(274, "")))
            tags = getattr(image, "tag_v2", {})
            metadata = {str(k): metadata_value(v) for k, v in tags.items()}
            row["metadata_sha256"] = sha(json.dumps(metadata, sort_keys=True).encode())
            require(row["frames"] == 1, "Multi-frame source requires explicit interpretation")
            image.load()
            require(image.mode == "RGB", "Non-RGB source held for explicit color-policy review")
            rgb = image.copy()
            row["rgb_sha256"] = sha(f"RGB|{rgb.width}|{rgb.height}|".encode()+rgb.tobytes())
            values = np.asarray(rgb, dtype=np.float32) / 255
            gray = np.asarray(ImageOps.grayscale(rgb), dtype=np.float32) / 255
            maximum, minimum = values.max(axis=2), values.min(axis=2)
            saturation = (maximum-minimum)/np.maximum(maximum, 1/255)
            pale = (values.mean(axis=2) >= 0.92) & (saturation < 0.12)
            dark = maximum <= 0.05
            laplace = (gray[:-2, 1:-1]+gray[2:, 1:-1]+gray[1:-1, :-2]
                       +gray[1:-1, 2:]-4*gray[1:-1, 1:-1])
            row.update(gray_mean=float(gray.mean()), gray_std=float(gray.std()),
                       laplacian_variance=float(laplace.var()) if laplace.size else 0.,
                       pale_fraction=float(pale.mean()), dark_fraction=float(dark.mean()),
                       mean_saturation=float(saturation.mean()),
                       clipped_channel_fraction=float(((values <= 2/255) | (values >= 253/255)).mean()))
            flags = []
            if rgb.size != (224, 224) and row["is_target_norm"]:
                flags.append("unexpected_dimensions_review")
            if row["pale_fraction"] > RULES["pale_fraction_review"]:
                flags.append("pale_or_background_dominated_review")
            if row["dark_fraction"] > RULES["dark_fraction_review"]:
                flags.append("dark_dominated_review")
            if row["gray_std"] < RULES["low_gray_std_review"]:
                flags.append("low_contrast_review")
            if row["laplacian_variance"] < RULES["low_laplacian_variance_review"]:
                flags.append("low_sharpness_proxy_review")
            row["quality_flags"] = ";".join(flags)
            view = fingerprints(rgb)
            row.update(phash63=f"{view['phash']:016x}", dhash64=f"{view['dhash']:016x}", status="decoded_RGB_single_frame")
    except Exception as error:
        row["error"] = f"{type(error).__name__}: {error}"
    after = path.stat()
    require((before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns),
            f"Source changed during audit: {path}")
    return row, view, metadata


def score(left, right):
    p = (left["phash"] ^ right["phash"]).bit_count()
    d = (left["dhash"] ^ right["dhash"]).bit_count()
    ncc = float(np.clip(np.dot(left["gray_unit"], right["gray_unit"]), -1, 1))
    rmse = float(np.sqrt(np.mean((left["thumbnail"]-right["thumbnail"])**2)))
    return p, d, ncc, rmse


def audit_pairs(targets, references, views):
    exact_within, near_within, related_within = [], [], []
    exact_cross, near_cross, related_cross, nearest = [], [], [], []
    checked_within = checked_cross = 0
    for i, left in enumerate(targets):
        if left["key"] not in views:
            continue
        closest = None
        pairs = [(r, True) for r in targets[i+1:] if r["key"] in views]
        pairs += [(r, False) for r in references if r["key"] in views]
        for right, within in pairs:
            checked_within += within
            checked_cross += not within
            lview, rview = views[left["key"]], views[right["key"]]
            p = (lview["phash"] ^ rview["phash"]).bit_count()
            d = (lview["dhash"] ^ rview["dhash"]).bit_count()
            exact_kind = "file_bytes" if left["sha256"] == right["sha256"] else (
                "decoded_RGB" if left["rgb_sha256"] == right["rgb_sha256"] else "")
            rank = (p+d, p, d, right["relative_path"])
            if not within and (closest is None or rank < closest[0]):
                closest = (rank, right)
            if not exact_kind and (p > RULES["loose_phash_max"] or d > RULES["loose_dhash_max"]):
                continue
            p, d, ncc, rmse = score(lview, rview)
            record = {"left_key": left["key"], "right_key": right["key"],
                      "norm_relative_path": left["relative_path"], "other_relative_path": right["relative_path"],
                      "other_dataset": right["dataset"], "other_class_folder": right["class_folder"],
                      "other_existing_split": right.get("existing_split", ""),
                      "left_sha256": left["sha256"], "right_sha256": right["sha256"],
                      "phash_hamming": p, "dhash_hamming": d, "gray_ncc": ncc, "rgb_rmse": rmse,
                      "evidence": exact_kind or "unverified_similarity_candidate", "review_decision": ""}
            if exact_kind:
                (exact_within if within else exact_cross).append(record)
            elif (p <= RULES["near_phash_max"] and d <= RULES["near_dhash_max"]
                  and ncc >= RULES["near_gray_ncc_min"] and rmse <= RULES["near_rgb_rmse_max"]):
                (near_within if within else near_cross).append(record)
            elif ncc >= RULES["loose_gray_ncc_min"]:
                (related_within if within else related_cross).append(record)
        if closest is not None:
            right = closest[1]
            p,d,ncc,rmse = score(views[left["key"]],views[right["key"]])
            nearest.append({"norm_relative_path": left["relative_path"],
                            "crc_hgd_relative_path": right["relative_path"], "phash_hamming": p,
                            "dhash_hamming": d, "gray_ncc": ncc, "rgb_rmse": rmse,
                            "interpretation": "nearest_screening_neighbor_not_confirmed_overlap"})
        if (i+1) % 100 == 0:
            print(f"Similarity audit: {i+1}/{len(targets)} NORM sources", flush=True)
    return {"exact_within": exact_within, "near_within": near_within, "related_within": related_within,
            "exact_cross": exact_cross, "near_cross": near_cross, "related_cross": related_cross,
            "nearest_cross": nearest, "within_comparisons": checked_within, "cross_comparisons": checked_cross}


def components(keys, pairs):
    parent = {k:k for k in sorted(keys)}
    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    for pair in pairs:
        l,r=pair['left_key'],pair['right_key']
        if l in parent and r in parent:
            a,b=find(l),find(r)
            parent[max(a,b)]=min(a,b)
    return {k:find(k) for k in parent}


PAIR_FIELDS = ["left_key","right_key","norm_relative_path","other_relative_path","other_dataset",
               "other_class_folder","other_existing_split","left_sha256","right_sha256",
               "phash_hamming","dhash_hamming","gray_ncc","rgb_rmse","evidence","review_decision"]


def visual_sheet(run, targets, rows):
    good = [r for r in targets if r['status']=='decoded_RGB_single_frame']
    if not good:
        return
    selected = []
    for order in (sorted(good,key=lambda r:r['laplacian_variance']),
                  sorted(good,key=lambda r:-r['pale_fraction']),
                  sorted(good,key=lambda r:sha(r['relative_path'].encode()))):
        for row in order[:6]:
            if row['key'] not in {r['key'] for r in selected}:
                selected.append(row)
    selected=selected[:16]
    sheet=Image.new('RGB',(4*232, math.ceil(len(selected)/4)*258),'white')
    draw=ImageDraw.Draw(sheet)
    for i,row in enumerate(selected):
        with Image.open(row['absolute_path']) as image:
            image.load()
            # Native images shown intact; thumbnail applies only if dimensions are unexpected.
            preview=image.copy()
            preview.thumbnail((224,224))
        x,y=(i%4)*232,(i//4)*258
        sheet.paste(preview,(x,y))
        draw.text((x,y+225),row['relative_path'][-29:],fill='black')
        draw.text((x,y+239),f"sharp={row['laplacian_variance']:.4f} pale={row['pale_fraction']:.2f}",fill='black')
        rows.append({'panel':i,'key':row['key'],'relative_path':row['relative_path'],
                     'sha256':row['sha256'],'review_decision':'','notes':''})
    sheet.save(run/'visual_quality_review.png')


def run_audit(norm, crc, split, output):
    norm,crc,split,output=map(lambda p:Path(p).resolve(),(norm,crc,split,output))
    require(norm.name in {'NORM', 'CRC-VAL-HE-7K-NORM'}, 'Target must be the explicit NORM-only folder, not the dataset parent')
    require(norm not in output.parents and output!=norm, 'Output overlaps NORM')
    for folder in ('CRC_Grade__1__Well_Diff','CRC_Grade__2__Mod_Diff','CRC_Grade__3__Poorly_Diff',
                   'Normal_Colon','Mixed_Normal_Tumoral_Colon'):
        require((crc/folder) not in output.parents and (crc/folder)!=output,'Output overlaps CRC-HGD images')
    norm_files,links=enumerate_files(norm)
    require(norm_files,'No NORM source files found')
    completion=json.loads((split/'COMPLETE.json').read_text(encoding='utf-8'))
    source_inputs={}
    for name in ('split_manifest.csv','excluded_images.csv','split_config.json','source_audit_report.md'):
        value=file_sha(split/name)
        require(value==completion['files_sha256'][name],f'Existing split artifact changed: {name}')
        source_inputs[str(split/name)]=value
    source_inputs[str(split/'COMPLETE.json')]=file_sha(split/'COMPLETE.json')
    existing=load_csv(split/'split_manifest.csv')+load_csv(split/'excluded_images.csv')
    require(len({r['relative_path'] for r in existing})==len(existing),'Reference paths duplicated')
    found=set()
    for folder in sorted({r['class_folder'] for r in existing}):
        names,reference_links=enumerate_files(crc/folder)
        require(not reference_links,'Reference symlinks require explicit review')
        found.update(folder+'/'+p for p in names)
    require(found=={r['relative_path'] for r in existing},'CRC-HGD inventory differs from saved provenance')
    timestamp=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    run=output/f'audit_v{VERSION}_{timestamp}'
    run.mkdir(parents=True,exist_ok=False)
    save_json(run/'configuration.json',{'version':VERSION,'norm_root':str(norm),'reference_crc_hgd_root':str(crc),
        'reference_split_root':str(split),'input_fingerprints_sha256':source_inputs,'screening_rules':RULES,
        'near_comparison':'full-frame original orientation only; no rotation, flips, augmentation or local crop search',
        'publisher_source':PUBLISHER_URL,'statistical_unit':'independence not inferred from filenames or similarity',
        'software':{'Python':platform.python_version(),'Pillow':PIL.__version__,'numpy':np.__version__}})
    targets,references,views,metadata=[],[],{},[]
    print('AUDIT OUTPUT:',run,flush=True)
    for index,relative in enumerate(norm_files,1):
        row,view,tags=inspect(safe_path(norm,relative),'CRC-VAL-HE-7K',relative)
        row['key']='NORM/'+relative
        targets.append(row)
        metadata.append({'key':row['key'],'tiff_tags':tags})
        if view is not None:
            views[row['key']]=view
        if index%100==0:
            print(f'NORM integrity: {index}/{len(norm_files)}',flush=True)
    for index,prior in enumerate(sorted(existing,key=lambda r:r['relative_path']),1):
        row,view,_=inspect(safe_path(crc,prior['relative_path']),'CRC-HGD-v1',prior['relative_path'],prior)
        row['key']='CRC-HGD/'+row['relative_path']
        references.append(row)
        if view is not None:
            views[row['key']]=view
        if index%250==0:
            print(f'Comparison references: {index}/{len(existing)}',flush=True)
    matches=audit_pairs(targets,references,views)
    valid=[r for r in targets if r['status']=='decoded_RGB_single_frame']
    keys=[r['key'] for r in valid]
    exact_groups=components(keys,matches['exact_within'])
    similarity_groups=components(keys,matches['exact_within']+matches['near_within'])
    copies={k for k,v in exact_groups.items() if k!=v}
    cross_exact={p['left_key'] for p in matches['exact_cross']}
    review_near={p[k] for p in matches['near_within']+matches['related_within'] for k in ('left_key','right_key')}
    review_near.update(p['left_key'] for p in matches['near_cross']+matches['related_cross'])
    dispositions=[]
    for row in targets:
        reasons=[]
        if row['status']!='decoded_RGB_single_frame':
            reasons.append('technical_exclusion:'+row['error'])
        if row['key'] in copies:
            reasons.append('exact_duplicate_copy; canonical='+exact_groups[row['key']])
        if row['key'] in cross_exact:
            reasons.append('confirmed_exact_overlap_with_CRC_HGD; hold_before_any_reuse')
        if row['quality_flags']:
            reasons.append('technical_quality_review:'+row['quality_flags'])
        if row['key'] in review_near:
            reasons.append('unverified_similarity_requires_review')
        row.update(exact_image_group=exact_groups.get(row['key'],''),
                   conservative_visual_group=similarity_groups.get(row['key'],''),
                   automated_disposition='hold_or_candidate_exclusion' if reasons else 'technical_candidate_pending_histological_review',
                   disposition_reasons=';'.join(reasons))
        if reasons:
            dispositions.append({k:row[k] for k in ('key','relative_path','sha256','automated_disposition','disposition_reasons')})
    changed=[]
    for row in targets+references:
        path=Path(row['absolute_path'])
        stat=path.stat()
        if (stat.st_size,stat.st_mtime_ns)!=(row['size_bytes'],row['mtime_ns']) or file_sha(path)!=row['sha256']:
            changed.append(row['key'])
    for path,value in source_inputs.items():
        if file_sha(path)!=value:
            changed.append(path)
    reference_errors=[r['key'] for r in references if r['status']!='decoded_RGB_single_frame'
                      or r['source_matches_existing_manifest'] is not True]
    good_candidates=[r for r in valid if r['key'] not in copies and r['key'] not in cross_exact
                     and r['key'] not in review_near and not r['quality_flags']]
    conservative_candidate_groups={similarity_groups[r['key']] for r in good_candidates}
    summary={'audit_status':'complete' if not changed and not reference_errors and not links else 'needs_review',
        'scope':'CRC-VAL-HE-7K/NORM only; CRC-HGD reference-only comparison',
        'total_norm_files':len(targets),'decoded_single_frame_RGB_images':len(valid),
        'dimensions':dict(Counter(f"{r['width']}x{r['height']}" for r in targets)),
        'formats':dict(Counter(r['format'] for r in targets)),'modes':dict(Counter(r['mode'] for r in targets)),
        'technical_exclusions':len(targets)-len(valid),'quality_review_flagged_images':sum(bool(r['quality_flags']) for r in targets),
        'exact_duplicate_pairs_within_norm':len(matches['exact_within']),
        'exact_duplicate_excess_copies':len(copies),'unique_exact_image_records':len(set(exact_groups.values())),
        'near_duplicate_candidates_within_norm':len(matches['near_within']),
        'looser_related_candidates_within_norm':len(matches['related_within']),
        'CRC_HGD_reference_images':len(references),'CRC_HGD_class_counts':dict(Counter(r['class_folder'] for r in references)),
        'within_norm_pairs_compared':matches['within_comparisons'],'cross_dataset_pairs_compared':matches['cross_comparisons'],
        'exact_cross_dataset_overlap_pairs':len(matches['exact_cross']),
        'near_cross_dataset_overlap_candidates':len(matches['near_cross']),
        'looser_cross_dataset_related_candidates':len(matches['related_cross']),
        'technical_quality_passed_exact_unique_no_detected_overlap_candidates':len(good_candidates),
        'conservative_visual_groups_among_those_records':len(conservative_candidate_groups),
        'estimated_usable_unique_tile_records_before_histological_review':len(good_candidates),
        'verified_independent_patient_or_specimen_count':None,
        'patient_independence_established':False,
        'independence_interpretation':'Unique tile records/visual groups are operational estimates, not independent patients, specimens or WSI fields.',
        'publisher_full_CRC_VAL_cohort_patients':50,'NORM_subset_patient_count':None,
        'published_cohort_count_not_verified_by_local_patient_mapping':True,
        'all_NORM_images_individually_histologically_approved':False,
        'skipped_symlinks':links,'source_changes_detected':changed,'reference_integrity_issues':reference_errors,
        'datasets_mixed':False,'splits_changed':False,'augmentation_performed':False,
        'patches_generated':False,'originals_modified':False,'output_directory':str(run),
        'finished_utc':datetime.now(timezone.utc).isoformat()}
    save_csv(run/'norm_inventory.csv',targets)
    save_csv(run/'crc_hgd_reference_inventory.csv',references)
    for name in ('exact_within','near_within','related_within','exact_cross','near_cross','related_cross'):
        save_csv(run/f'{name}.csv',matches[name],PAIR_FIELDS)
    save_csv(run/'nearest_crc_hgd_neighbors.csv',matches['nearest_cross'])
    save_csv(run/'exclusions_and_review_holds.csv',dispositions,
             ['key','relative_path','sha256','automated_disposition','disposition_reasons'])
    with (run/'tiff_metadata.jsonl').open('x',encoding='utf-8') as stream:
        for item in metadata:
            stream.write(json.dumps(item,ensure_ascii=False)+'\n')
    sample_rows=[]
    visual_sheet(run,targets,sample_rows)
    save_csv(run/'visual_review_manifest.csv',sample_rows,
             ['panel','key','relative_path','sha256','review_decision','notes'])
    save_json(run/'audit_summary.json',summary)
    save_json(run/'independence_assessment.json',{k:v for k,v in summary.items() if
        any(t in k for t in ('independen','patient','specimen','unique','visual_group','estimated_usable'))})
    report=f"""# Focused NORM audit — CRC-VAL-HE-7K

Status: {summary['audit_status']}.
Target: {norm}. Reference-only comparison: {crc}.
Files: {len(targets)}; decoded single-frame RGB: {len(valid)}.
Dimensions: {summary['dimensions']}; formats: {summary['formats']}; modes: {summary['modes']}.
Technical exclusions: {summary['technical_exclusions']}; quality review flags: {summary['quality_review_flagged_images']}.
Exact within-NORM pairs: {len(matches['exact_within'])}; excess exact copies: {len(copies)}.
Near within-NORM candidates: {len(matches['near_within'])}; looser related candidates: {len(matches['related_within'])}.
CRC-HGD reference images compared: {len(references)}; pairwise cross-dataset comparisons: {matches['cross_comparisons']}.
Exact cross-dataset overlaps: {len(matches['exact_cross'])}; near candidates: {len(matches['near_cross'])}; looser candidates: {len(matches['related_cross'])}.

Estimated technically usable exact-unique tile records with no detected overlap candidates, before histological adjudication: {len(good_candidates)}.
Conservative visual groups among these records: {len(conservative_candidate_groups)}.
Independent patient/specimen count: UNKNOWN. Unique pixels or visually dissimilar tiles do not prove independence.

## Provenance and interpretation
The publisher describes NORM as normal colon mucosa, and the complete CRC-VAL-HE-7K
collection as 7,180 existing 224x224 tiles at 0.5 MPP from 50 patients.
Source: {PUBLISHER_URL}. Those are dataset-level descriptions, not a verified
patient mapping for these local NORM files. Random-looking TCGA-prefixed names
are not assumed to be patient identifiers. Local TIFF tags are preserved in
tiff_metadata.jsonl; no patient/specimen IDs are invented from them.

Technical pass is conditional suitability for research image processing, not
per-image certification of normal histology, tissue purity, anatomical source
or freedom from artifacts. Human histopathological review remains required.
Inspect the quality-extreme and deterministic samples in visual_quality_review.png
and record decisions in visual_review_manifest.csv; no decision is auto-filled.
All automated exclusions, duplicate-copy candidates and review holds are recorded
in exclusions_and_review_holds.csv. No source is physically removed.

## Similarity method and limits
File SHA256 and decoded RGB SHA256 identify exact copies. Original-orientation
63-AC-bit DCT pHash, 64-bit dHash, 32x32 grayscale correlation and RGB RMSE screen
all available NORM-vs-NORM and NORM-vs-CRC-HGD full-frame pairs. Strict and loose
thresholds are fixed in configuration.json; candidates are not confirmed matches.
There are no rotations, flips, augmentation, local crop/template searches,
stain normalization or neural encoders. Cropped, rotated, stain-altered or
neighboring WSI fields may evade this screen. A zero overlap count is not proof
of patient independence or absence of shared source slides.

## Suitability relative to CRC-HGD
CRC-VAL files are pre-existing digital tiles, whereas CRC-HGD contains microscope
fields with several recorded magnifications and different borders/context.
The archives have different acquisition and published preprocessing provenance.
No physical scale equivalence with CRC-HGD is established. Using only this
external source for the Normal class could confound dataset origin with class.
This audit does not approve dataset mixing, label transfer or a new split.

## Integrity and stopping point
Sources rehashed after analysis. Changed sources/artifacts: {len(changed)}.
Reference integrity issues: {len(reference_errors)}; skipped target symlinks: {len(links)}.
Original files, old manifests and splits remain read-only. Only reports and a
display-only contact sheet were written to this new output directory.
No augmentation, new patches, dataset merging, splitting, encoder inference or
classification was performed. STOP after this audit.
"""
    with (run/'audit_report.md').open('x',encoding='utf-8') as stream:
        stream.write(report)
    save_json(run/'visual_assessment.json', {'status':'pending_manual_review',
        'histological_suitability_approved':False, 'patient_independence_verified':False,
        'note':'Generated review panels are not a completed expert review.'})
    hashes={p.name:file_sha(p) for p in run.iterdir() if p.is_file()}
    save_json(run/'output_hashes.json',hashes)
    if summary['audit_status']=='complete':
        save_json(run/'AUDIT_COMPLETE.json',{'stage':'focused_NORM_audit_only','summary_sha256':file_sha(run/'audit_summary.json'),
                                           'output_hashes_sha256':file_sha(run/'output_hashes.json'),
                                           'histological_suitability_approved':False,'independence_verified':False})
    print(json.dumps(summary,indent=2),flush=True)
    print('STOP — focused audit only.',flush=True)
    return run


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--norm',type=Path,required=True)
    parser.add_argument('--crc-hgd',type=Path,required=True)
    parser.add_argument('--split',type=Path,required=True)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    run_audit(args.norm,args.crc_hgd,args.split,args.output)
