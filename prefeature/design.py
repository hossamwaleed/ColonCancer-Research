"""Grouping, conditional design decisions and diagnostic source prediction."""
from collections import Counter, defaultdict
import numpy as np
from .core import digest, require


def grouped_registry(records, overlap_edges=()):
    """Union all documented links, including transitive cross-field duplicate chains."""
    out = [dict(r) for r in records]
    parent = {r["source_image_id"]: r["source_image_id"] for r in out}
    def find(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k
    def union(a, b):
        require(a in parent and b in parent, "Overlap endpoint not in registry")
        parent[find(b)] = find(a)
    seen = {}
    for row in out:
        sid = row["source_image_id"]
        for field in ("sha256", "rgb_sha256", "duplicate_group", "near_duplicate_group", "leakage_group_id",
                      "candidate_key", "verified_patient_id", "verified_slide_id", "verified_sample_id"):
            value = row.get(field, "")
            if not value:
                continue
            # Verified identities and filename keys are scoped to their source namespace.
            scope = "GLOBAL" if field in {"sha256", "rgb_sha256", "duplicate_group", "near_duplicate_group"} else row["source_dataset"]
            key = (field, scope, value)
            if key in seen:
                union(sid, seen[key])
            seen[key] = sid
    for a, b in overlap_edges:
        union(a, b)
    members = defaultdict(list)
    for r in out:
        members[find(r["source_image_id"])].append(r["source_image_id"])
    for r in out:
        r["candidate_grouping_identifier"] = "guard_" + digest(sorted(members[find(r["source_image_id"])]))[:24]
        r["group_evidence"] = "verified_patient" if r.get("verified_patient_id") else "verified_slide" if r.get("verified_slide_id") else "precautionary_only_not_patient_independence"
    return out


def design_decisions(registry, physical_review=False, normal_histology_review=False):
    eligible = [r for r in registry if r["eligibility_status"] == "eligible"]
    normal = [r for r in eligible if r["proposed_unified_class_label"] == "Normal"]
    verified = bool(normal) and all(r.get("verified_patient_id") or r.get("verified_slide_id") for r in normal)
    support = Counter((r["source_dataset"], r["proposed_unified_class_label"]) for r in eligible)
    classes = {"Normal", "Grade 1", "Grade 2", "Grade 3"}
    sources = {r["source_dataset"] for r in eligible}
    balanced = len(sources) >= 2 and all(support[s, c] > 0 for s in sources for c in classes)
    normals_global = bool(normal) and all(r.get("global_view_available") is True and r.get("spatial_provenance_verified") is True for r in normal)
    base = {"source_class_support_complete": balanced, "normal_verified_group_mapping": verified,
            "source_independent_generalization_supported": False,
            "limitations": "Source/class effects are not identifiable from external-Normal-only support; image uniqueness is not patient independence."}
    return [
        {**base, "design": "three_grade_global_local", "decision": "CONDITIONAL GO",
         "required_actions": "Verify Phase22, training-only preprocessing, loaders and final gate; retain within-domain grouping limitations."},
        {**base, "design": "four_class_patch", "decision": "CONDITIONAL GO" if verified and normal_histology_review and physical_review else "NO-GO",
         "required_actions": "Obtain verified Normal groups, expert label review, physical-scale assessment and explicitly approve exploratory source-confounded scope. Acquire all-class multi-source test data for generalization."},
        {**base, "design": "four_class_global_local", "decision": "CONDITIONAL GO" if verified and normals_global and normal_histology_review and physical_review else "NO-GO",
         "required_actions": "Obtain larger registered Normal fields and verified tile coordinates; prevent missing-view/bag-size shortcuts; satisfy patch design controls."},
        {**base, "design": "hierarchical", "decision": "CONDITIONAL GO" if verified and normal_histology_review and physical_review else "NO-GO",
         "required_actions": "Normal-vs-tumor stage needs cross-source class support and group-aware evaluation; preserve independent three-grade stage."}]


def split_groups(registry, seed=2026, ratios=(.7, .15, .15), allow_precautionary=False):
    require(len(ratios) == 3 and all(x > 0 for x in ratios) and abs(sum(ratios)-1) < 1e-8, "Invalid split ratios")
    eligible = [dict(r) for r in registry if r["eligibility_status"] == "eligible"]
    require({r["proposed_unified_class_label"] for r in eligible} == {"Normal", "Grade 1", "Grade 2", "Grade 3"}, "Four classes required")
    if not allow_precautionary:
        require(all(r.get("verified_patient_id") or r.get("verified_slide_id") for r in eligible), "Verified grouping incomplete; no random image split")
    groups = defaultdict(list)
    for row in eligible:
        groups[row["candidate_grouping_identifier"]].append(row)
    for field in ("sha256", "rgb_sha256"):
        labels = defaultdict(set)
        for row in eligible:
            if row.get(field):
                labels[row[field]].add(row["proposed_unified_class_label"])
        require(all(len(v) == 1 for v in labels.values()), "Exact-image label conflict requires adjudication before splitting")
    rng = np.random.default_rng(seed)
    assignments, counts = {}, Counter()
    classes = sorted({r["proposed_unified_class_label"] for r in eligible})
    totals = Counter(r["proposed_unified_class_label"] for r in eligible)
    keys = list(groups)
    rng.shuffle(keys)
    keys.sort(key=lambda k: -len(groups[k]))
    splits = ("train", "validation", "test")
    for key in keys:
        gs = Counter(r["proposed_unified_class_label"] for r in groups[key])
        # Minimize change in normalized squared class-size deficits.
        def cost(s):
            return sum(((counts[s, c]+gs[c]-ratios[splits.index(s)]*totals[c])**2-
                        (counts[s, c]-ratios[splits.index(s)]*totals[c])**2)/max(1, totals[c]) for c in classes)
        chosen = min(splits, key=cost)
        assignments[key] = chosen
        for c, n in gs.items():
            counts[chosen, c] += n
    require(all(counts[s, c] > 0 for s in splits for c in classes), "Insufficient groups to populate every class in every partition; no split written")
    for row in eligible:
        row["split"] = assignments[row["candidate_grouping_identifier"]]
        row["patient_independence_claim"] = all(r.get("verified_patient_id") for r in eligible)
    return eligible


def source_probe(records, feature_names, seed=2026, repeats=20, min_groups=4):
    """Repeated stratified group holdouts, balanced nearest centroids, train-only scaling.

    Run only with verified groups; refuses singleton-image pseudo groups.
    No foundation or target-label model. CIs use a group bootstrap of aggregated OOF predictions.
    """
    if not records or any(r.get("group_evidence") not in {"verified_patient", "verified_slide"} for r in records):
        return {"status": "blocked", "reason": "Verified patient/slide groups unavailable; descriptive source differences only"}, []
    source_names = sorted({r["source_dataset"] for r in records})
    if len(source_names) != 2:
        return {"status": "blocked", "reason": "Exactly two source labels required"}, []
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[row["candidate_grouping_identifier"]].append(i)
    per_source = defaultdict(list)
    for group, indices in groups.items():
        ss = {records[i]["source_dataset"] for i in indices}
        if len(ss) != 1:
            return {"status": "blocked", "reason": "Cross-source linked groups need a separate leakage-safe evaluation protocol"}, []
        per_source[next(iter(ss))].append(group)
    if any(len(per_source[s]) < min_groups for s in source_names):
        return {"status": "blocked", "reason": "Too few independent groups per source for diagnostic holdouts"}, []
    x = np.array([[float(r[k]) for k in feature_names] for r in records])
    require(np.isfinite(x).all(), "Source probe has missing/nonfinite descriptors")
    y = np.array([source_names.index(r["source_dataset"]) for r in records])
    rng = np.random.default_rng(seed)
    predictions = defaultdict(list)
    for repeat in range(repeats):
        held = set()
        for s in source_names:
            order = rng.permutation(per_source[s])
            held.update(order[:max(1, len(order)//3)])
        test = np.array([r["candidate_grouping_identifier"] in held for r in records])
        mu, sd = x[~test].mean(0), x[~test].std(0)
        sd[sd < 1e-8] = 1
        train, val = (x[~test]-mu)/sd, (x[test]-mu)/sd
        centers = np.array([train[y[~test] == label].mean(0) for label in range(2)])
        pred = ((val[:, None]-centers)**2).sum(-1).argmin(1)
        for i, p in zip(np.where(test)[0], pred):
            predictions[i].append(int(p))
    output = [{"source_image_id": records[i]["source_image_id"], "group": records[i]["candidate_grouping_identifier"],
               "true_source": int(y[i]), "predicted_source": int(np.mean(p) >= .5), "heldout_repeats": len(p)} for i, p in predictions.items()]
    def evaluate(rs):
        cm = np.zeros((2, 2), dtype=int)
        for r in rs:
            cm[r["true_source"], r["predicted_source"]] += 1
        return float(np.mean(np.diag(cm)/np.maximum(cm.sum(1), 1))), cm.tolist()
    ba, cm = evaluate(output)
    bygroup = defaultdict(list)
    for r in output:
        bygroup[r["group"]].append(r)
    bs = []
    for _ in range(500):
        sample = []
        for s in range(2):
            keys = [g for g, rs in bygroup.items() if rs[0]["true_source"] == s]
            for g in rng.choice(keys, len(keys), replace=True):
                sample.extend(bygroup[g])
        bs.append(evaluate(sample)[0])
    return {"status": "executed_diagnostic_only", "balanced_accuracy": ba, "confusion_matrix": cm,
            "source_order": source_names, "group_bootstrap_95_interval": np.quantile(bs, [.025, .975]).tolist(),
            "descriptor_names": feature_names, "model": "balanced_nearest_centroid_train_only_standardization",
            "warning": "All-class source prediction is pathology-confounded. Low source accuracy does not establish absence of bias; repeated holdouts are not independent trials."}, output
