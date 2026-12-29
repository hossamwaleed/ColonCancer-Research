"""Manual Phases 34–36: validation-selected classifiers, evaluation and reports.

Nothing executes on import. Test labels are accessed for evaluation only after
Phase34 has sealed the selected checkpoint. All scaling is fitted on training.
"""
from collections import Counter, defaultdict
from itertools import product
from pathlib import Path
import random

import numpy as np

from .core import digest, load, require, rows, save, sha, table, verify
from .features import atomic_array, check_partitions, experiment_root, stage


def metrics(y: np.ndarray, probability: np.ndarray, labels: list[int]) -> dict:
    from sklearn.metrics import (accuracy_score, balanced_accuracy_score, confusion_matrix,
                                 f1_score, precision_recall_fscore_support, roc_auc_score)
    y, probability = np.asarray(y), np.asarray(probability)
    require(probability.shape == (len(y), len(labels)) and len(y) > 0 and np.isfinite(probability).all(), "Invalid predictions")
    require(np.all(probability >= 0) and np.allclose(probability.sum(1), 1, atol=1e-5), "Probabilities must sum to one")
    require(set(y) <= set(labels), "Unknown evaluation label")
    predicted = np.asarray(labels)[probability.argmax(1)]
    precision, recall, f1, support = precision_recall_fscore_support(y, predicted, labels=labels, zero_division=0)
    output = {"accuracy": float(accuracy_score(y, predicted)),
              "balanced_accuracy": float(balanced_accuracy_score(y, predicted)),
              "macro_f1": float(f1_score(y, predicted, labels=labels, average="macro", zero_division=0)),
              "confusion_matrix": confusion_matrix(y, predicted, labels=labels).tolist(), "class_order": labels,
              "per_class": [{"class_id": int(c), "precision": float(p), "recall": float(r), "f1": float(f), "support": int(n)}
                            for c, p, r, f, n in zip(labels, precision, recall, f1, support)],
              "roc_auc_macro_ovr": None, "roc_auc_status": "all classes must occur in evaluation partition"}
    if set(y) == set(labels):
        if len(labels) == 2:
            auc = roc_auc_score(y == labels[1], probability[:, 1])
        else:
            auc = roc_auc_score(y, probability, labels=labels, multi_class="ovr", average="macro")
        output.update(roc_auc_macro_ovr=float(auc), roc_auc_status="computed")
    return output


def standardize(x: np.ndarray, train: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    require(x.ndim == 2 and np.isfinite(x).all() and len(train) > 0, "Invalid features or empty training set")
    mean, std = x[train].mean(0), x[train].std(0)
    std = np.maximum(std, 1e-8)
    return ((x-mean)/std).astype(np.float32), mean, std


def seed_all(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def classifier(dimension: int, classes: int, kind: str, hidden: int, dropout: float):
    import torch
    require(kind in {"linear", "mlp"}, "Unsupported classifier")
    if kind == "linear":
        return torch.nn.Linear(dimension, classes)
    return torch.nn.Sequential(torch.nn.Linear(dimension, hidden), torch.nn.ReLU(),
                               torch.nn.Dropout(dropout), torch.nn.Linear(hidden, classes))


def torch_save(path: Path, value: dict) -> None:
    import torch
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)
    save(path.with_suffix(".sha256.json"), {"sha256": sha(path)})


def torch_load(path: Path) -> dict:
    """Only our local checkpoints; verify integrity before deserializing."""
    import torch
    require(sha(path) == load(path.with_suffix(".sha256.json"))["sha256"], "Classifier checkpoint changed")
    return torch.load(path, map_location="cpu", weights_only=False)


def predict(model, x: np.ndarray, device: str, batch_size: int = 128) -> np.ndarray:
    import torch
    model.eval()
    values = []
    with torch.inference_mode():
        for start in range(0, len(x), batch_size):
            logits = model(torch.from_numpy(x[start:start+batch_size]).to(device))
            values.append(torch.softmax(logits, dim=1).cpu().numpy())
    return np.concatenate(values)


def fit_candidate(x: np.ndarray, y: np.ndarray, train: np.ndarray, validation: np.ndarray,
                  labels: list[int], parameters: dict, cfg: dict, folder: Path) -> dict:
    """Minibatch linear/MLP with weighted CE, validation macro-F1 early stop, resume.

    Last checkpoint includes optimizer, epoch, best weights and RNG state. Epoch
    shuffles use a deterministic epoch seed so restarting preserves batch order.
    """
    import torch
    require(len(train) and len(validation) and not set(train)&set(validation), "Invalid fitting partitions")
    require(cfg["epochs"] > 0 and cfg["patience"] > 0 and cfg["train_batch_size"] > 0, "Positive training limits required")
    seed_all(cfg["seed"])
    device = cfg["device"]
    require(device == "cpu" or device == "cuda" and torch.cuda.is_available(), "Training device unavailable")
    z, mean, std = standardize(x, train)
    target = np.array([labels.index(int(v)) for v in y], dtype=np.int64)
    require(set(y[train]) == set(labels), "Training lacks a target class")
    model = classifier(x.shape[1], len(labels), parameters["classifier"], parameters["hidden"], cfg["dropout"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=parameters["learning_rate"], weight_decay=cfg["weight_decay"])
    count = np.bincount(target[train], minlength=len(labels))
    weight = torch.tensor(len(train)/(len(labels)*count), dtype=torch.float32, device=device) if cfg["class_weighting"] else None
    loss_fn = torch.nn.CrossEntropyLoss(weight=weight)
    identity = digest({"parameters": parameters, "train": train.tolist(), "validation": validation.tolist(),
                       "labels": labels, "dimension": x.shape[1], "seed": cfg["seed"]})
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"last.pt"
    start, best, wait, best_state, history = 0, -1., 0, None, []
    if path.exists():
        previous = torch_load(path)
        require(previous["identity"] == identity, "Resume checkpoint configuration differs")
        model.load_state_dict(previous["model"])
        optimizer.load_state_dict(previous["optimizer"])
        start, best, wait, best_state, history = (previous[k] for k in ("next_epoch", "best_score", "wait", "best_state", "history"))
        torch.set_rng_state(previous["torch_rng"])
        if device == "cuda":
            torch.cuda.set_rng_state_all(previous["cuda_rng"])
    for epoch in range(start, cfg["epochs"]):
        if wait >= cfg["patience"]:
            break
        model.train()
        order = np.random.default_rng(cfg["seed"]+epoch).permutation(train)
        total_loss = 0.
        for first in range(0, len(order), cfg["train_batch_size"]):
            indices = order[first:first+cfg["train_batch_size"]]
            optimizer.zero_grad(set_to_none=True)
            logits = model(torch.from_numpy(z[indices]).to(device))
            loss = loss_fn(logits, torch.from_numpy(target[indices]).to(device))
            require(torch.isfinite(loss).item(), "Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach())*len(indices)
        validation_metrics = metrics(y[validation], predict(model, z[validation], device), labels)
        score = validation_metrics["macro_f1"]
        history.append({"epoch": epoch, "training_loss": total_loss/len(train), "validation_macro_f1": score})
        if score > best:
            best, wait = score, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            wait += 1
        torch_save(path, {"identity": identity, "model": model.state_dict(), "optimizer": optimizer.state_dict(),
                         "next_epoch": epoch+1, "best_score": best, "wait": wait, "best_state": best_state,
                         "history": history, "torch_rng": torch.get_rng_state(),
                         "cuda_rng": torch.cuda.get_rng_state_all() if device == "cuda" else []})
        save(folder/"training_log.json", history)
        print(f"{folder.name} epoch {epoch+1}: validation macro-F1={score:.4f}", flush=True)
    require(best_state is not None, "Training produced no checkpoint")
    model.load_state_dict(best_state)
    probability = predict(model, z[validation], device)
    torch_save(folder/"best.pt", {"state": best_state, "parameters": parameters, "dimension": x.shape[1],
                                "labels": labels, "mean": mean, "std": std, "dropout": cfg["dropout"],
                                "training_indices": train.tolist(), "validation_indices": validation.tolist()})
    result = {"parameters": parameters, "checkpoint": str(folder/"best.pt"),
              "checkpoint_sha256": sha(folder/"best.pt"), "validation": metrics(y[validation], probability, labels),
              "epochs_executed": len(history), "selection_metric": "validation_macro_f1"}
    save(folder/"candidate.json", result)
    del model, optimizer
    if device == "cuda":
        torch.cuda.empty_cache()
    return result


def phase34(cfg: dict) -> Path:
    current = stage(cfg, "phase34", ("phase33",))
    if current.done:
        return current.path
    root = experiment_root(cfg)/"phase33"
    records = rows(root/"image_manifest.csv")
    check_partitions(records, cfg["track"] != "three_grade_global_local")
    train = np.array([i for i, r in enumerate(records) if r["split"] == "train"])
    val = np.array([i for i, r in enumerate(records) if r["split"] == "validation"])
    # Test targets are never supplied to the training function.
    fitting = np.r_[train, val]
    labels = sorted({int(records[i]["class_id"]) for i in fitting})
    y = np.array([int(records[i]["class_id"]) for i in fitting])
    tr, va = np.arange(len(train)), np.arange(len(train), len(fitting))
    candidates, winners = [], {}
    for representation in cfg["representations"]:
        x = np.load(root/(representation+".npy"), allow_pickle=False)[fitting]
        for kind in cfg["classifiers"]:
            require(kind in {"linear", "mlp"}, "Choose linear or mlp")
            for lr, hidden in product(cfg["learning_rates"], [0] if kind == "linear" else cfg["hidden_sizes"]):
                require(lr > 0 and (kind == "linear" or hidden > 0), "Invalid model hyperparameters")
                parameters = {"representation": representation, "classifier": kind, "learning_rate": lr, "hidden": hidden}
                folder = current.path/(digest(parameters)[:20])
                result = fit_candidate(x, y, tr, va, labels, parameters, cfg, folder)
                candidates.append(result)
        options = [r for r in candidates if r["parameters"]["representation"] == representation]
        winners[representation] = max(options, key=lambda r: r["validation"]["macro_f1"])
    require(candidates, "No configured experiments")
    selected = max(candidates, key=lambda r: r["validation"]["macro_f1"])
    save(current.path/"validation_candidates.json", candidates)
    save(current.path/"selected_models.json", {"per_representation": winners, "primary": selected,
         "selection_partition": "validation_only", "tie_break": "first in prespecified configuration order",
         "fitting_source_ids": [records[i]["source_image_id"] for i in fitting]})
    save(current.path/"runtime.json", {"torch": __import__("torch").__version__,
         "sklearn": __import__("sklearn").__version__, "seed": cfg["seed"]})
    return current.finish()


def bootstrap(y: np.ndarray, p: np.ndarray, records: list[dict], labels: list[int], repeats: int, seed: int) -> dict:
    """Cluster bootstrap; unknown groups block patient-level uncertainty."""
    if not all(r.get("verified_patient_id") or r.get("verified_slide_id") for r in records):
        return {"status": "blocked", "reason": "Verified patient/slide groups unavailable; no patient CI inferred from images"}
    groups = defaultdict(list)
    for i, r in enumerate(records):
        groups[r["candidate_grouping_identifier"]].append(i)
    if len(groups) < 2 or repeats < 20:
        return {"status": "blocked", "reason": "Insufficient groups or fewer than 20 bootstrap replicates"}
    keys = list(groups)
    rng = np.random.default_rng(seed)
    scores = defaultdict(list)
    skipped = 0
    for _ in range(repeats):
        indices = np.array([i for g in rng.choice(keys, len(keys), replace=True) for i in groups[g]])
        if set(y[indices]) != set(labels):
            skipped += 1
            continue
        m = metrics(y[indices], p[indices], labels)
        for key in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc_macro_ovr"):
            if m[key] is not None:
                scores[key].append(m[key])
    return {"status": "computed" if len(scores["macro_f1"]) >= 20 else "insufficient_valid_replicates",
            "unit": "verified linked patient/slide cluster; slide-only mapping does not imply patients",
            "groups": len(keys), "valid_replicates": len(scores["macro_f1"]), "skipped_missing_class": skipped,
            "percentile_95_intervals": {k: np.quantile(v, [.025, .975]).tolist() for k, v in scores.items() if len(v) >= 20}}


def model_predictions(checkpoint: Path, x: np.ndarray, cfg: dict) -> tuple[np.ndarray, list[int]]:
    cp = torch_load(checkpoint)
    parameters = cp["parameters"]
    model = classifier(cp["dimension"], len(cp["labels"]), parameters["classifier"], parameters["hidden"], cp["dropout"])
    model.load_state_dict(cp["state"])
    model.to(cfg["device"])
    p = predict(model, ((x-cp["mean"])/cp["std"]).astype(np.float32), cfg["device"])
    del model
    return p, cp["labels"]


def phase35(cfg: dict) -> Path:
    current = stage(cfg, "phase35", ("phase33", "phase34"))
    if current.done:
        return current.path
    root = experiment_root(cfg)
    selection = load(root/"phase34/selected_models.json")
    records = rows(root/"phase33/image_manifest.csv")
    check_partitions(records, cfg["track"] != "three_grade_global_local")
    indices = np.array([i for i, r in enumerate(records) if r["split"] == "test"])
    test_records = [records[i] for i in indices]
    y = np.array([int(r["class_id"]) for r in test_records])
    evaluations, errors = {}, []
    for representation, winner in selection["per_representation"].items():
        checkpoint = Path(winner["checkpoint"])
        require(sha(checkpoint) == winner["checkpoint_sha256"], "Selected checkpoint changed")
        x = np.load(root/"phase33"/(representation+".npy"), allow_pickle=False)[indices]
        p, labels = model_predictions(checkpoint, x, cfg)
        result = metrics(y, p, labels)
        result["uncertainty"] = bootstrap(y, p, test_records, labels, cfg["bootstrap_repeats"], cfg["seed"])
        result["per_source"] = {}
        for source in sorted({r["source_dataset"] for r in test_records}):
            ids = np.array([i for i, r in enumerate(test_records) if r["source_dataset"] == source])
            result["per_source"][source] = metrics(y[ids], p[ids], labels)
        evaluations[representation] = result
        atomic_array(current.path/(representation+"_probabilities.npy"), p)
        predicted = np.asarray(labels)[p.argmax(1)]
        errors.extend({"representation": representation, "source_image_id": r["source_image_id"],
                       "source_dataset": r["source_dataset"], "true_class": int(y[i]), "predicted_class": int(predicted[i]),
                       "confidence": float(p[i].max()), "error": bool(predicted[i] != y[i])} for i, r in enumerate(test_records))
    table(current.path/"error_analysis.csv", errors)
    table(current.path/"test_image_manifest.csv", test_records)
    save(current.path/"evaluation.json", {"representations": evaluations,
         "primary_prespecified_by_validation": selection["primary"]["parameters"]["representation"],
         "test_selection_permitted": False, "caution": "Source-specific scores may have absent classes; inspect support and AUC status"})
    return current.finish()


def grouped_cv_indices(records: list[dict], folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    """Train partition ONLY; five-fold refused when any class has fewer groups."""
    from sklearn.model_selection import StratifiedGroupKFold
    require(folds >= 2 and records and all(r["split"] == "train" for r in records), "Grouped CV uses training partition only")
    require(all(r.get("verified_patient_id") or r.get("verified_slide_id") for r in records), "CV requires verified groups")
    labels = np.array([int(r["class_id"]) for r in records])
    groups = np.array([r["candidate_grouping_identifier"] for r in records])
    require(all(len(set(groups[labels == c])) >= folds for c in set(labels)), "Too few independent groups per class for requested folds")
    result = list(StratifiedGroupKFold(folds, shuffle=True, random_state=seed).split(np.zeros(len(labels)), labels, groups))
    require(all(set(labels[t]) == set(labels[v]) == set(labels) and not set(groups[t])&set(groups[v]) for t, v in result),
            "Requested grouped CV cannot populate every class without leakage")
    return result


def phase34_cv(cfg: dict) -> Path:
    """Optional training-only robustness analysis; never consumes final test data.

    Inner fold holdouts drive early stopping. Reported scores are descriptive
    selection scores, not unbiased nested-CV generalization estimates.
    """
    current = stage(cfg, "phase34_cv", ("phase33", "phase34"))
    if current.done:
        return current.path
    root = experiment_root(cfg)
    records = rows(root/"phase33/image_manifest.csv")
    indices = [i for i, r in enumerate(records) if r["split"] == "train"]
    train_records = [records[i] for i in indices]
    splits = grouped_cv_indices(train_records, cfg["grouped_cv_folds"], cfg["seed"])
    winner = load(root/"phase34/selected_models.json")["primary"]
    parameters = winner["parameters"]
    x = np.load(root/"phase33"/(parameters["representation"]+".npy"), allow_pickle=False)[indices]
    y = np.array([int(r["class_id"]) for r in train_records])
    results = []
    for fold, (tr, va) in enumerate(splits):
        results.append(fit_candidate(x, y, tr, va, sorted(set(y.tolist())), parameters, cfg, current.path/f"fold_{fold}"))
    save(current.path/"grouped_cv.json", {"folds": results, "scope": "training-only robustness; validation-selected hyperparameters; not nested unbiased CV"})
    return current.finish()


def sensitivity_comparison(experiment_roots: list[str], destination: str) -> Path:
    """Compare separately approved normalization/patch runs with identical test IDs.

    This writes a descriptive report only and never selects or refits a model.
    """
    require(len(experiment_roots) >= 2, "Provide at least two completed experiments")
    reports, identity = [], None
    for folder in experiment_roots:
        root = Path(folder)
        verify(root/"phase35")
        records = rows(root/"phase35/test_image_manifest.csv")
        key = sorted((r["source_image_id"], r["class_id"], r.get("source_sha256", "")) for r in records)
        require(identity is None or identity == key, "Sensitivity runs have different test cohorts")
        identity = key
        cfg = load(root/"experiment_config.json")
        reports.append({"run": folder, "preparation_root": cfg["preparation_root"],
                        "min_tissue_fraction": cfg["min_tissue_fraction"], "min_sharpness": cfg["min_sharpness"],
                        "max_patches_per_image": cfg["max_patches_per_image"], "aggregation": cfg["aggregation"],
                        "evaluation": load(root/"phase35/evaluation.json")})
    path = Path(destination)
    require(not path.exists(), "Sensitivity report is immutable; choose a new destination")
    save(path, {"runs": reports, "selection_allowed": False,
               "interpretation": "Descriptive prespecified sensitivity; cannot establish absence of source bias"})
    return path


def phase36(cfg: dict) -> Path:
    current = stage(cfg, "phase36", ("phase32", "phase33", "phase34", "phase35"))
    if current.done:
        return current.path
    root, prep = experiment_root(cfg), Path(cfg["preparation_root"])
    evaluation = load(root/"phase35/evaluation.json")
    records = rows(root/"phase33/image_manifest.csv")
    support = Counter((r["source_dataset"], r["class_id"]) for r in records)
    table(current.path/"source_class_support.csv", [{"source": s, "class_id": c, "n": n} for (s, c), n in sorted(support.items())])
    # Reuse the preparation's non-foundation, verified-group source baseline.
    bias = load(prep/"phase26/source_prediction_results.json")
    save(current.path/"source_bias.json", {"preparation_source_probes": bias,
         "source_class_support": [{"source": s, "class_id": c, "n": n} for (s, c), n in sorted(support.items())],
         "limitation": "Normal exclusively external and grades exclusively CRC-HGD imply perfect Normal/source confounding; no source-independent diagnosis claim."})
    ablations = []
    for representation, m in evaluation["representations"].items():
        ablations.append({"representation": representation, **{k: m[k] for k in ("accuracy", "balanced_accuracy", "macro_f1", "roc_auc_macro_ovr")}})
    table(current.path/"ablations.csv", ablations)
    if "concat" in evaluation["representations"]:
        fusion = evaluation["representations"]["concat"]
        save(current.path/"fusion_contribution.json", {mode: {metric: fusion[metric]-evaluation["representations"][mode][metric]
             for metric in ("accuracy", "balanced_accuracy", "macro_f1")} for mode in ("global", "local") if mode in evaluation["representations"]})
    (current.path/"final_report.md").write_text("# Multiscale CRC experiment\n\n"
        f"Track: {cfg['track']}. Primary representation selected on validation: {evaluation['primary_prespecified_by_validation']}.\n\n"
        "Metrics: evaluation.json in Phase35; per-class support, confusion matrices, AUC status, cluster confidence intervals "
        "or explicit blockers, and per-source breakdowns are retained. See ablations.csv, source_bias.json and "
        "Phase35/error_analysis.csv. Differences in fusion scores are descriptive, not significance claims.\n\n"
        "Normal/source confounding cannot be resolved by stain normalization, source prediction or a hierarchical classifier. "
        "Use the independent within-CRC-HGD three-grade track as primary when four-class evidence is inadequate. "
        "Patient-independent claims require verified patient mapping. Grouped CV uses training only and must be explicitly invoked; "
        "its early-stopping scores are not nested-CV estimates. Prespecify sensitivity runs; use sensitivity_comparison on identical "
        "sealed test cohorts without selecting a winner on test. No report constitutes clinical validation.\n", encoding="utf-8")
    return current.finish()
