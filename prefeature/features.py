"""Manual Phases 32/33: frozen encoders, resumable embeddings and aligned fusion.

Importing this module never imports torch/timm, loads weights or opens images.
Only explicit phase calls after all three gates can do so.
"""
from pathlib import Path
import contextlib
import gc
import importlib.metadata
import json

import numpy as np
from PIL import Image

from .core import Stage, digest, guard, image, load, require, rows, save, sha, table, verify
from .descriptors import tissue
from .loaders import tensor, validate_spec


def default_experiment(preparation_root: str) -> dict:
    root = Path(preparation_root)
    return {"preparation_root": str(root), "output_root": str(root.parent.parent/"Experiments"),
            "run_id": "SET_EXPLICIT_RUN_ID", "track": "three_grade_global_local", "seed": 2026,
            "batch_size": {"uni2_h": 4, "virchow2": 8}, "device": "cuda", "precision": "fp16",
            "checkpoints": {}, "min_tissue_fraction": .10, "min_sharpness": 0.,
            "max_patches_per_image": None, "aggregation": "mean",
            "representations": ["global", "local", "concat", "normalized_concat"],
            "classifiers": ["linear", "mlp"], "learning_rates": [.001, .0001],
            "hidden_sizes": [128, 256], "weight_decay": .0001, "dropout": .25,
            "epochs": 200, "patience": 20, "train_batch_size": 128,
            "class_weighting": True, "bootstrap_repeats": 1000, "grouped_cv_folds": 5}


def experiment_root(cfg: dict) -> Path:
    rid = cfg["run_id"]
    require(rid != "SET_EXPLICIT_RUN_ID" and rid and all(c.isalnum() or c in "_-" for c in rid), "Set explicit experiment run_id")
    root = (Path(cfg["output_root"])/rid).resolve()
    prep = Path(cfg["preparation_root"]).resolve()
    require(root != prep and prep not in root.parents and root not in prep.parents, "Experiment output overlaps preparation")
    # Reject any configured checkpoint directory as an output location.
    for spec in cfg.get("checkpoints", {}).values():
        protected = Path(spec["directory"]).resolve()
        require(root != protected and protected not in root.parents and root not in protected.parents, "Output overlaps checkpoints")
    root.mkdir(parents=True, exist_ok=True)
    path = root/"experiment_config.json"
    if path.exists():
        require(load(path) == cfg, "Experiment config changed; choose a new run_id")
    else:
        save(path, cfg)
    return root


def stage(cfg: dict, name: str, dependencies: tuple = ()) -> Stage:
    prep = Path(cfg["preparation_root"])
    for gate in (1, 2, 3):
        decision = guard(prep, gate)
        if gate == 3:
            require(cfg["track"] in decision["tracks"], "Gate3 did not approve this track")
    require(cfg["track"] in {"three_grade_global_local", "four_class_global_local", "four_class_patch"},
            "Choose an implemented image-level experiment track; hierarchical preparation is not a trained hierarchy")
    verify(prep/"phase30")
    verify(prep/"phase31")
    root = experiment_root(cfg)
    fps = {str(prep/"approvals"/f"gate{i}.json"): sha(prep/"approvals"/f"gate{i}.json") for i in (1, 2, 3)}
    prepared = [prep/"phase24_apply", prep/"phase27", prep/"phase30", prep/"phase31"]
    if cfg["track"] != "three_grade_global_local":
        prepared.extend([prep/"phase28", prep/"phase24_four_class_apply"])
    for folder in [*prepared, *[root/d for d in dependencies]]:
        verify(folder)
        fps[str(folder/"COMPLETE.json")] = sha(folder/"COMPLETE.json")
    return Stage(root, name, cfg, fps)


def check_partitions(records: list[dict], require_groups: bool = False) -> dict:
    """Detect transitive group/hash leakage before fitting anything."""
    require(records and len({r["source_image_id"] for r in records}) == len(records), "Repeated or missing image IDs")
    require({r["split"] for r in records} == {"train", "validation", "test"}, "Three explicit partitions required")
    for field in ("sha256", "source_sha256", "rgb_sha256", "candidate_grouping_identifier", "leakage_group_id",
                  "verified_patient_id", "verified_slide_id"):
        seen = {}
        for r in records:
            value = r.get(field)
            if value:
                key = (r["source_dataset"], value) if field.startswith("verified_") else value
                require(key not in seen or seen[key] == r["split"], f"Partition contamination: {field}")
                seen[key] = r["split"]
    if require_groups:
        require(all(r.get("verified_patient_id") or r.get("verified_slide_id") for r in records), "Verified groups required")
    labels = {int(r["class_id"]) for r in records}
    require(all({int(r["class_id"]) for r in records if r["split"] == s} == labels for s in ("train", "validation", "test")),
            "Each partition must support every target class")
    return {"images": len(records), "verified_grouping_complete": all(r.get("verified_patient_id") or r.get("verified_slide_id") for r in records),
            "patient_independence_supported": all(r.get("verified_patient_id") for r in records)}


def checkpoint_contract(slug: str, spec: dict, cfg: dict) -> tuple[Path, dict]:
    """Require local, hash-pinned HF snapshot files and exact saved revision.

    snapshot.json is a user-provided provenance record {repo_id, revision,
    files: {config.json: sha256, model.safetensors: sha256}}. No network fallback.
    """
    validate_spec(spec)
    entry = cfg["checkpoints"].get(slug)
    require(entry is not None, f"Supply checkpoints[{slug}] directory and snapshot_sha256")
    folder = Path(entry["directory"])
    require(sha(folder/"snapshot.json") == entry["snapshot_sha256"], "Checkpoint provenance changed")
    record = load(folder/"snapshot.json")
    require(record["repo_id"] == spec["repo_id"] and record["revision"] == spec["revision"], "Checkpoint repository/revision differs from Phase15")
    from .core import safe
    weights = set(record["files"])-{"config.json"}
    require("config.json" in record["files"] and weights in ({"model.safetensors"}, {"pytorch_model.bin"}),
            "Require config.json and exactly one official model.safetensors or pytorch_model.bin")
    for name, expected in record["files"].items():
        require(sha(safe(folder, name)) == expected, f"Checkpoint checksum mismatch: {name}")
    require(sha(folder/"config.json") == spec["official_config_sha256"], "Checkpoint config differs from saved official config")
    return folder, record


def load_encoder(slug: str, spec: dict, cfg: dict):
    """Construct from the checkpoint's actual timm architecture/model_args, strict load.

    Official cards explicitly require SwiGLUPacked + SiLU. Virchow2 returns
    CLS, four register tokens, and 256 patch tokens; register tokens are excluded.
    """
    folder, record = checkpoint_contract(slug, spec, cfg)
    try:
        import torch
        import timm
        from safetensors.torch import load_file
    except ImportError as exc:
        raise RuntimeError("Install torch/torchvision, timm, safetensors in the manual Colab setup") from exc
    device = cfg["device"]
    require(device in {"cuda", "cpu"} and (device != "cuda" or torch.cuda.is_available()), "Requested GPU unavailable")
    config = load(folder/"config.json")
    require(config.get("architecture") and isinstance(config.get("model_args", {}), dict), "Unsupported saved timm config schema")
    kwargs = dict(config.get("model_args", {}))
    # These Python classes cannot be encoded in JSON. They are specified by both official cards.
    kwargs.update(mlp_layer=timm.layers.SwiGLUPacked, act_layer=torch.nn.SiLU)
    if "num_classes" in config:
        kwargs["num_classes"] = config["num_classes"]
    kwargs.setdefault("num_classes", 0)
    model = timm.create_model(config["architecture"], pretrained=False, **kwargs)
    state = load_file(str(folder/"model.safetensors")) if "model.safetensors" in record["files"] else torch.load(folder/"pytorch_model.bin", map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False).to(device)
    require(model.num_features == (1536 if slug == "uni2_h" else 1280), "Unexpected encoder width; review pinned checkpoint")
    if slug == "virchow2":
        require(getattr(model, "num_reg_tokens", None) == 4, "Virchow2 register-token contract changed")
    return model, {"snapshot": record, "torch": torch.__version__, "timm": timm.__version__,
                   "safetensors": importlib.metadata.version("safetensors"), "device": device}


def encode(model, batch: np.ndarray, slug: str, cfg: dict) -> np.ndarray:
    import torch
    precision, device = cfg["precision"], cfg["device"]
    require(precision in {"fp32", "fp16", "bf16"}, "Unsupported precision")
    require(device == "cuda" or precision == "fp32", "CPU extraction requires fp32")
    if device == "cuda" and precision == "bf16":
        require(torch.cuda.is_bf16_supported(), "bf16 unavailable on this GPU; use fp16 on T4")
    autocast = torch.autocast("cuda", dtype=torch.float16 if precision == "fp16" else torch.bfloat16) if device == "cuda" and precision != "fp32" else contextlib.nullcontext()
    with torch.inference_mode(), autocast:
        out = model(torch.from_numpy(np.ascontiguousarray(batch)).to(device))
        if slug == "virchow2":
            require(out.ndim == 3 and tuple(out.shape[1:]) == (261, 1280), "Virchow2 must return unpooled 261x1280 tokens")
            out = torch.cat((out[:, 0], out[:, 5:].mean(1)), dim=-1)
        require(out.ndim == 2 and out.shape[1] == (1536 if slug == "uni2_h" else 2560), "Unexpected embedding dimension")
        result = out.float().cpu().numpy()
    require(np.isfinite(result).all(), "Nonfinite embeddings; reduce precision risk and use a NEW run")
    return result


def atomic_array(path: Path, value: np.ndarray) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as stream:
        np.save(stream, np.asarray(value, dtype=np.float32), allow_pickle=False)
    temp.replace(path)
    return sha(path)


def checked_array(path: Path, expected: str) -> np.ndarray:
    require(sha(path) == expected, f"Feature checksum mismatch: {path}")
    a = np.load(path, allow_pickle=False)
    require(a.dtype == np.float32 and np.isfinite(a).all(), "Invalid feature cache")
    return a


def view_records(cfg: dict) -> tuple[list, list, dict]:
    prep = Path(cfg["preparation_root"])
    specs = load(prep/"phase30/model_specs.json")
    if cfg["track"] == "three_grade_global_local":
        verify(prep/"phase24_apply")
        metadata = {r["source_image_id"]: r for r in rows(prep/"phase27/candidate_four_class_registry.csv")}
        globals_ = rows(prep/"phase24_apply/global_view_manifest.csv")
        base = load(prep/"phase24_apply/view_roots.json")["global_root"]
        for g in globals_:
            meta = metadata[g["source_image_id"]]
            g.update({k: meta.get(k, "") for k in ("candidate_grouping_identifier", "verified_patient_id", "verified_slide_id", "rgb_sha256")})
            g["path"] = str(Path(base)/g["global_view_path_relative_to_run"])
            g["file_sha256"] = g["global_view_file_sha256"]
        locals_ = rows(prep/"phase24_apply/local_view_manifest.csv")
        for r in locals_:
            r["path"], r["file_sha256"] = r["local_view_path_absolute"], r["local_view_file_sha256"]
    else:
        verify(prep/"phase30/four_class_views")
        globals_ = rows(prep/"phase30/four_class_views/global_view_manifest.csv")
        locals_ = rows(prep/"phase30/four_class_views/local_view_manifest.csv")
    check_partitions(globals_, cfg["track"] != "three_grade_global_local")
    require(len({r["local_view_id"] for r in locals_}) == len(locals_), "Duplicate local IDs")
    lookup = {r["source_image_id"]: r for r in globals_}
    for r in locals_:
        require(r["source_image_id"] in lookup, "Orphan local view")
        g = lookup[r["source_image_id"]]
        require(all(str(r[k]) == str(g[k]) for k in ("split", "class_id", "source_dataset", "source_sha256")), "Local/global provenance mismatch")
    return globals_, locals_, specs


def phase32(cfg: dict) -> Path:
    current = stage(cfg, "phase32")
    if current.done:
        return current.path
    globals_, locals_, specs = view_records(cfg)
    require(cfg["aggregation"] in {"mean", "max"}, "Use mean or max local pooling")
    require(0 <= cfg["min_tissue_fraction"] <= 1 and cfg["min_sharpness"] >= 0, "Invalid QC thresholds")
    cap = cfg["max_patches_per_image"]
    require(cap is None or type(cap) is int and cap > 0, "Invalid patch cap")
    bags = {}
    for g in globals_:
        bags[g["source_image_id"]] = []
    selection = []
    for r in locals_:
        rgb = image(r["path"], r["file_sha256"])
        a = np.asarray(rgb.convert("L"), dtype=np.float32)/255
        lap = -4*a[1:-1, 1:-1]+a[:-2, 1:-1]+a[2:, 1:-1]+a[1:-1, :-2]+a[1:-1, 2:]
        fraction, sharpness = float(tissue(rgb).mean()), float(lap.var())
        keep = fraction >= cfg["min_tissue_fraction"] and sharpness >= cfg["min_sharpness"]
        selection.append({"source_image_id": r["source_image_id"], "local_view_id": r["local_view_id"],
                          "tissue_fraction": fraction, "sharpness": sharpness, "qc_pass": keep})
        if keep:
            bags[r["source_image_id"]].append(r)
    for sid, bag in bags.items():
        bag.sort(key=lambda r: digest([cfg["seed"], r["local_view_id"]]))
        if cap is not None:
            del bag[cap:]
        require(bag, f"No eligible tissue patches for {sid}; review QC, do not silently drop the image")
    selected_ids = {r["local_view_id"] for bag in bags.values() for r in bag}
    for r in selection:
        r["selected"] = r["local_view_id"] in selected_ids
    table(current.path/"patch_selection.csv", selection)
    # Validate BOTH checkpoints before constructing either large model.
    for slug in specs:
        checkpoint_contract(slug, specs[slug], cfg)
    manifests = {}
    for slug in ("uni2_h", "virchow2"):
        model = None
        try:
            model, software = load_encoder(slug, specs[slug], cfg)
            save(current.path/(slug+"_runtime.json"), software)
            global_branch = slug == "uni2_h" and cfg["track"] != "four_class_patch"
            items = globals_ if global_branch else [r for bag in bags.values() for r in bag]
            batch_size = cfg["batch_size"][slug]
            require(type(batch_size) is int and batch_size > 0, "Positive batch size required")
            pending, index = [], []
            def flush():
                if not pending:
                    return
                arrays = np.stack([tensor(image(r["path"], r["file_sha256"]), specs[slug]) for r, _, _ in pending])
                vectors = encode(model, arrays, slug, cfg)
                for (r, path, metadata), vector in zip(pending, vectors):
                    checksum = atomic_array(path, vector)
                    save(metadata, {"sha256": checksum, "input_sha256": r["file_sha256"], "dimension": len(vector)})
                pending.clear()
            for i, r in enumerate(items):
                key = r["source_image_id"] if global_branch else r["local_view_id"]
                # Hash filenames: never use dataset-controlled IDs as paths.
                path = current.path/slug/(digest(key)+".npy")
                metadata = path.with_suffix(".json")
                if metadata.exists():
                    cached = load(metadata)
                    require(cached["input_sha256"] == r["file_sha256"], "Cached feature belongs to different view")
                    a = checked_array(path, cached["sha256"])
                    require(a.shape == ((1536,) if slug == "uni2_h" else (2560,)), "Invalid cached dimension")
                else:
                    pending.append((r, path, metadata))
                    if len(pending) == batch_size:
                        flush()
                index.append({"source_image_id": r["source_image_id"], "view_id": key, "split": r["split"],
                              "class_id": r["class_id"], "source_dataset": r["source_dataset"],
                              "input_path": r["path"], "input_sha256": r["file_sha256"],
                              "feature_path": str(path), "metadata_path": str(metadata)})
                if (i+1) % 100 == 0:
                    print(f"Phase32 {slug}: {i+1}/{len(items)}", flush=True)
            flush()
            table(current.path/(slug+"_feature_manifest.csv"), index)
            manifests[slug] = index
        finally:
            del model
            gc.collect()
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    local_features = {}
    for r in manifests["virchow2"]:
        a = checked_array(Path(r["feature_path"]), load(r["metadata_path"])["sha256"])
        local_features.setdefault(r["source_image_id"], []).append(a)
    global_bags = {}
    for r in manifests["uni2_h"]:
        global_bags.setdefault(r["source_image_id"], []).append(checked_array(Path(r["feature_path"]), load(r["metadata_path"])["sha256"]))
    global_features = {sid: np.mean(values, axis=0) for sid, values in global_bags.items()}
    ordered = sorted(globals_, key=lambda r: r["source_image_id"])
    gf = np.stack([global_features[r["source_image_id"]] for r in ordered])
    lf = np.stack([(np.mean if cfg["aggregation"] == "mean" else np.max)(local_features[r["source_image_id"]], axis=0) for r in ordered])
    atomic_array(current.path/"global.npy", gf)
    atomic_array(current.path/"local.npy", lf)
    table(current.path/"image_manifest.csv", ordered)
    save(current.path/"extraction_report.json", {"images": len(ordered), "local_patches": len(manifests["virchow2"]),
         "global_dimension": gf.shape[1], "local_dimension": lf.shape[1], "aggregation": cfg["aggregation"],
         "frozen": True, "augmentation": "identity_only_cached_features", "precision": cfg["precision"],
         "UNI_representation": "mean UNI native patch embeddings, NOT full-field global" if cfg["track"] == "four_class_patch" else "whole original field via approved full-field adapter",
         "scope": "source-confounded exploratory four-class" if cfg["track"] != "three_grade_global_local" else "within-domain grading"})
    return current.finish()


def fuse(global_: np.ndarray, local: np.ndarray, mode: str) -> np.ndarray:
    require(global_.ndim == local.ndim == 2 and len(global_) == len(local), "Unaligned feature matrices")
    require(np.isfinite(global_).all() and np.isfinite(local).all(), "Nonfinite features")
    if mode == "global":
        return global_.copy()
    if mode == "local":
        return local.copy()
    if mode == "normalized_concat":
        global_ = global_/np.maximum(np.linalg.norm(global_, axis=1, keepdims=True), 1e-12)
        local = local/np.maximum(np.linalg.norm(local, axis=1, keepdims=True), 1e-12)
    else:
        require(mode == "concat", "Unsupported representation")
    return np.concatenate((global_, local), axis=1).astype(np.float32)


def phase33(cfg: dict) -> Path:
    current = stage(cfg, "phase33", ("phase32",))
    if current.done:
        return current.path
    root = experiment_root(cfg)/"phase32"
    records = rows(root/"image_manifest.csv")
    check_partitions(records, cfg["track"] != "three_grade_global_local")
    g, l = np.load(root/"global.npy", allow_pickle=False), np.load(root/"local.npy", allow_pickle=False)
    require(len(g) == len(l) == len(records), "Manifest-feature row mismatch")
    for mode in cfg["representations"]:
        require(mode in {"global", "local", "concat", "normalized_concat"}, "Invalid representation name")
        atomic_array(current.path/(mode+".npy"), fuse(g, l, mode))
    table(current.path/"image_manifest.csv", records)
    save(current.path/"fusion_contract.json", {"representations": cfg["representations"],
         "alignment": "identical ordered source_image_id and partition in both branches",
         "normalization": "per-image L2 per branch for normalized_concat; train-only standardization in Phase34"})
    return current.finish()
