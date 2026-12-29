"""Deterministic NumPy CHW input preparation and ragged-bag collation; no encoders."""
import json
from pathlib import Path
import numpy as np
from PIL import Image
from .core import image, require

OPS = ("identity", "r90", "r180", "r270", "flip", "flip_r90", "flip_r180", "flip_r270")


def d4_image(im, op):
    require(op in OPS, "Unknown D4 transform")
    a = np.asarray(im)
    if op.startswith("flip"):
        a = np.fliplr(a)
    angle = int(op.split("r")[-1])//90 if "r" in op else 0
    return Image.fromarray(np.ascontiguousarray(np.rot90(a, angle)))


def d4_box(box, size, op):
    """Half-open native xyxy, same whole-source transform as global/local pixels."""
    w, h = size
    x0, y0, x1, y1 = map(int, box)
    require(0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h and op in OPS, "Invalid native box")
    if op.startswith("flip"):
        x0, x1 = w-x1, w-x0
    angle = int(op.split("r")[-1])//90 if "r" in op else 0
    for _ in range(angle):
        x0, y0, x1, y1 = y0, w-x1, y1, w-x0
        w, h = h, w
    return [x0, y0, x1, y1], [w, h]


def validate_spec(spec):
    require(spec["repo_id"] in {"MahmoodLab/UNI2-h", "paige-ai/Virchow2"}, "Unexpected encoder identity")
    require(len(spec["revision"]) == 40 and all(c in "0123456789abcdef" for c in spec["revision"]), "Exact commit revision required")
    cfg = spec["resolved_config"]
    require(tuple(cfg["input_size"]) == (3, 224, 224), "Only verified saved 3x224x224 views supported")
    require(len(cfg["mean"]) == len(cfg["std"]) == 3 and min(cfg["std"]) > 0, "Invalid mean/std")
    require(cfg["interpolation"] in {"nearest", "bilinear", "bicubic", "lanczos"}, "Unsupported saved interpolation")
    require(float(cfg["crop_pct"]) > 0, "Invalid saved crop policy")
    return cfg


def tensor(im, spec):
    cfg = validate_spec(spec)
    require(isinstance(im, Image.Image) and im.mode == "RGB" and im.size == (224, 224), "Pass unnormalized RGB 224 views exactly once; no hidden crop/resize")
    a = np.asarray(im, dtype=np.float32).transpose(2, 0, 1)/np.float32(255)
    out = (a-np.asarray(cfg["mean"], np.float32)[:, None, None])/np.asarray(cfg["std"], np.float32)[:, None, None]
    require(out.dtype == np.float32 and np.isfinite(out).all(), "Invalid input tensor")
    return out


class BagDataset:
    def __init__(self, globals_, locals_, specs, global_root, split=None, augmentation=None, seed=2026, epoch=0):
        self.specs, self.root = specs, Path(global_root)
        self.augmentation = augmentation or {"ops": ["identity"]}
        require(set(self.augmentation["ops"]) <= set(OPS) and self.augmentation["ops"], "Unsupported augmentation policy")
        self.seed, self.epoch = seed, epoch
        self.globals = [r for r in globals_ if split is None or r["split"] == split]
        self.locals = {}
        for r in locals_:
            self.locals.setdefault(r["source_image_id"], []).append(r)
        for g in self.globals:
            bag = self.locals.get(g["source_image_id"], [])
            require(bag and all(all(l[k] == g[k] for k in ("source_image_id", "source_sha256", "split", "class_id", "source_dataset")) for l in bag), "Bag crosses source/class/split or is empty")
            self.locals[g["source_image_id"]].sort(key=lambda r: r["local_view_id"])

    def __len__(self):
        return len(self.globals)

    def __getitem__(self, index):
        import hashlib
        g = self.globals[index]
        op = "identity"
        if g["split"] == "train":
            key = f"{self.seed}:{self.epoch}:{g['source_image_id']}"
            n = int(hashlib.sha256(key.encode()).hexdigest(), 16)
            op = self.augmentation["ops"][n % len(self.augmentation["ops"]) ]
        glob = image(self.root/g["global_view_path_relative_to_run"], g["global_view_file_sha256"])
        bag, boxes, ids = [], [], []
        for l in self.locals[g["source_image_id"]]:
            local = image(l["local_view_path_absolute"], l["local_view_file_sha256"])
            bag.append(tensor(d4_image(local, op), self.specs["virchow2"]))
            box, _ = d4_box(json.loads(l["source_xyxy_native"]), (int(g["original_width"]), int(g["original_height"])), op)
            boxes.append(box)
            ids.append(l["local_view_id"])
        return {"global": tensor(d4_image(glob, op), self.specs["uni2_h"]), "locals": np.stack(bag),
                "source_image_id": g["source_image_id"], "local_ids": ids, "boxes": boxes,
                "class_id": int(g["class_id"]), "split": g["split"], "augmentation_op": op}


def collate(samples, max_bytes=512*1024*1024):
    require(samples, "Cannot collate empty batch")
    maximum = max(len(s["locals"]) for s in samples)
    needed = len(samples)*maximum*3*224*224*4
    require(needed <= max_bytes, "Padded batch exceeds configured RAM limit; reduce batch size")
    output = np.zeros((len(samples), maximum, 3, 224, 224), dtype=np.float32)
    mask = np.zeros((len(samples), maximum), dtype=bool)
    for i, s in enumerate(samples):
        n = len(s["locals"])
        output[i, :n], mask[i, :n] = s["locals"], True
    return {"global": np.stack([s["global"] for s in samples]), "locals": output, "local_mask": mask,
            "class_id": np.array([s["class_id"] for s in samples], np.int64),
            "source_image_ids": [s["source_image_id"] for s in samples],
            "local_ids": [s["local_ids"] for s in samples], "boxes": [s["boxes"] for s in samples]}


class PatchDataset:
    """Approved four-class/hierarchical virtual native crops; never infers split from storage folders.

    One patch per item for EVERY class. No bag-length/missing-global indicator is returned.
    Normalization parameters are training-fitted; source decomposition is deterministic transform-time work.
    """
    def __init__(self, records, spec, stain_parameters=None, augmentation=None, seed=2026, binary=False):
        self.records, self.spec = records, spec
        self.params, self.ops, self.seed, self.binary = stain_parameters, augmentation or ["identity"], seed, binary
        self._last = None
        require(set(self.ops) <= set(OPS), "Unsupported patch augmentation")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        import hashlib
        from .stain import transform
        r = self.records[index]
        key = (r["original_file_path"], r["sha256"])
        if self._last is None or self._last[0] != key:
            rgb = image(*key)
            if self.params:
                rgb = transform(rgb, self.params)
            self._last = (key, rgb)
        rgb = self._last[1]
        box = [int(r[k]) for k in ("x0", "y0", "x1", "y1")]
        require(0 <= box[0] < box[2] <= rgb.width and 0 <= box[1] < box[3] <= rgb.height,
                "Patch box outside source")
        patch = Image.new("RGB", (224, 224), "white")
        patch.paste(rgb.crop(box), (0, 0))
        op = "identity"
        if r["split"] == "train":
            n = int(hashlib.sha256(f"{self.seed}:{r['source_image_id']}".encode()).hexdigest(), 16)
            op = self.ops[n % len(self.ops)]
        label = int(r["four_class_id"])
        if self.binary:
            label = int(label != 3)
        return {"image": tensor(d4_image(patch, op), self.spec), "class_id": label,
                "source_image_id": r["source_image_id"], "patch_id": r["virtual_patch_id"],
                "split": r["split"], "augmentation_op": op}


def prepare_four_class_views(preparation_root, output, specs, design):
    """Approved four-class inputs using the existing Phase17 native patch geometry.

    Paired fields are enabled only for the reviewed global/local design. Patch
    experiments pool both encoders on the SAME native patches; UNI patch pooling
    must never be described as a full-field global representation.
    """
    from .core import guard, rows, save, seal, sha, table, verify, digest
    from phase17_patches import boxes, make_patch
    from phase21_multiscale import full_field_global
    root, output = Path(preparation_root), Path(output)
    guard(root, 1)
    g2 = guard(root, 2)
    require(g2.get("experimental_design") == design and g2.get("full_four_class_preprocessing") is True,
            "Four-class view derivation requires explicit Gate2 preprocessing permission")
    if (output/"COMPLETE.json").exists():
        verify(output)
        return output
    verify(root/"phase28")
    verify(root/"phase24_four_class_apply")
    records = rows(root/"phase28/four_class_split_manifest.csv")
    normalized = {r["source_image_id"]: r for r in rows(root/"phase24_four_class_apply/processed_source_manifest.csv")}
    output.mkdir(parents=True, exist_ok=True)
    global_rows, local_rows = [], []
    for r in records:
        sid = r["source_image_id"]
        processed = normalized[sid]
        rgb = image(processed["processed_path"], processed["processed_sha256"])
        require(rgb.size == (int(r["width"]), int(r["height"])), "Processed source geometry changed")
        base = {**r, "class_id": r["four_class_id"], "source_sha256": r["sha256"],
                "original_width": rgb.width, "original_height": rgb.height,
                "normalization_method": processed["method"]}
        gp = output/"globals"/(digest(sid)+".png")
        g = {**base, "path": "", "file_sha256": "", "representation_scope": "native_patch_pooling"}
        if design == "four_class_global_local":
            glob, _ = full_field_global(rgb, 224, specs["uni2_h"]["resolved_config"]["interpolation"])
            gp.parent.mkdir(exist_ok=True)
            glob.save(gp)
            g.update(path=str(gp), file_sha256=sha(gp), representation_scope="full_available_field")
        global_rows.append(g)
        for box in boxes(rgb.width, rgb.height):
            local_id = digest([sid, list(box)])
            lp = output/"locals"/(local_id+".png")
            lp.parent.mkdir(exist_ok=True)
            patch = make_patch(rgb, box)
            patch.save(lp)
            require(image(lp, sha(lp)).tobytes() == patch.tobytes(), "Four-class patch readback failed")
            local_rows.append({**base, "local_view_id": local_id, "path": str(lp), "file_sha256": sha(lp),
                               "source_xyxy_native": json.dumps(list(box))})
    table(output/"global_view_manifest.csv", global_rows)
    table(output/"local_view_manifest.csv", local_rows)
    save(output/"view_policy.json", {"design": design, "patch_geometry": "phase17 native224 edge-anchored right/bottom white padding",
         "original_inputs_unchanged": True, "no_MPP_equivalence_inferred": True})
    seal(output)
    return output
