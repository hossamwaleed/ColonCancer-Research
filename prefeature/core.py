"""Immutable stages, content-addressed checkpoints and evidence-bound approvals."""
import csv
import hashlib
import io
import json
import platform
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import PIL
from PIL import Image, ImageDraw


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, value):
    """Atomic checkpoint update; final artifacts are sealed separately."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def table(path, data, fields=None):
    data = list(data)
    fields = fields or list(dict.fromkeys(k for r in data for k in r)) or ["status"]
    with Path(path).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(data)


def safe(root, relative):
    require(relative and not Path(relative).is_absolute() and ":" not in relative
            and "\\" not in relative and all(x not in ("", ".", "..") for x in relative.split("/")), "Unsafe relative path")
    root = Path(root).resolve()
    path = (root / relative).resolve()
    require(root in path.parents, "Path escapes root")
    return path


def versions():
    return {"python": platform.python_version(), "numpy": np.__version__, "Pillow": PIL.__version__,
            "implementation": "prefeature-1.0.0", "platform": sys.platform}


def image(path, expected):
    from phase21_multiscale import rgb_decode
    data = Path(path).read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, f"Image hash mismatch: {path}")
    return rgb_decode(data)[0]


def seal(folder, status="complete", **extra):
    folder = Path(folder)
    index = {p.relative_to(folder).as_posix(): sha(p) for p in sorted(folder.rglob("*"))
             if p.is_file() and p.name not in {"COMPLETE.json"} and not p.name.endswith(".tmp")}
    save(folder / "COMPLETE.json", {"status": status, "files": index, "versions": versions(), **extra})


def verify(folder):
    folder = Path(folder)
    marker = load(folder / "COMPLETE.json")
    for name, expected in marker["files"].items():
        require(sha(safe(folder, name)) == expected, f"Sealed output changed: {folder / name}")
    return marker


class Stage:
    def __init__(self, root, name, config, inputs):
        self.path = Path(root) / name
        self.identity = digest({"config": config, "inputs": inputs, "software": versions(),
                                "code": code_fingerprint()})
        self.path.mkdir(parents=True, exist_ok=True)
        marker = self.path / "stage_identity.json"
        if marker.exists():
            require(load(marker)["identity"] == self.identity, "Stage configuration/input/code changed; choose a NEW run_id")
        else:
            save(marker, {"identity": self.identity, "inputs": inputs, "config": config, "versions": versions()})
        self.done = (self.path / "COMPLETE.json").exists()
        if self.done:
            verify(self.path)

    def cached(self, key, compute):
        path = self.path / "cache" / (digest(key) + ".json")
        if path.exists():
            record = load(path)
            require(record["payload_sha256"] == digest(record["payload"]), "Cached checkpoint changed")
            return record["payload"]
        value = compute()
        save(path, {"payload": value, "payload_sha256": digest(value)})
        return value

    def finish(self, status="complete", **extra):
        seal(self.path, status, stage_identity=self.identity, **extra)
        return self.path


def code_fingerprint():
    return digest({p.name: sha(p) for p in sorted(Path(__file__).parent.glob("*.py"))})


GATES = {1: ("phase23", "phase24_screen", "phase25"), 2: ("phase26", "phase27"), 3: ("phase31",)}


def evidence(root, gate):
    result = {}
    for name in GATES[gate]:
        verify(Path(root) / name)
        result[name] = sha(Path(root) / name / "COMPLETE.json")
    return result


def approve(root, gate, reviewer, decision, confirmation):
    require(gate in GATES and reviewer.strip(), "Gate and named researcher required")
    require(confirmation == f"I APPROVE GATE {gate}", "Explicit confirmation phrase required")
    require(isinstance(decision, dict) and decision, "Record the actual policy/design decision")
    if gate == 1:
        require(decision.get("normalization_method") in load(Path(root)/"phase24_screen/normalization_parameters.json"), "Select a successfully screened method")
        require(decision.get("global_geometry") == "full_field_square_pad_no_crop"
                and decision.get("model_input_geometry") == "precomputed_224_no_second_crop"
                and decision.get("rationale"), "Gate1 must explicitly approve geometry and rationale")
    if gate == 2:
        require(decision.get("primary_track") == "three_grade_global_local" or decision.get("experimental_design"), "Explicit primary track/design required")
        if decision.get("create_four_class_split"):
            designs = rows(Path(root)/"phase27/experimental_design_decisions.csv")
            require(any(r["design"] == decision.get("experimental_design") and r["decision"] != "NO-GO" for r in designs), "Cannot approve execution of a NO-GO four-class design")
    if gate == 3:
        tracks = rows(Path(root)/"phase31/track_readiness.csv")
        require(decision.get("tracks") and all(any(r["design"] == t and r["readiness"] in {"READY_PENDING_GATE3", "EXPLORATORY_READY_PENDING_GATE3"} for r in tracks)
                for t in decision["tracks"]), "Selected track has unresolved readiness blockers")
    path = Path(root) / "approvals" / f"gate{gate}.json"
    require(not path.exists(), "Approval is immutable; use a new run for a revised decision")
    record = {"gate": gate, "reviewer": reviewer, "decision": decision,
              "evidence": evidence(root, gate), "utc": datetime.now(timezone.utc).isoformat(),
              "code_fingerprint": code_fingerprint()}
    save(path, record)
    return path


def guard(root, gate):
    path = Path(root) / "approvals" / f"gate{gate}.json"
    require(path.exists(), f"STOP: Gate {gate} approval is missing. Review reports and explicitly approve first.")
    record = load(path)
    require(record["gate"] == gate and record["reviewer"] and record["decision"], "Invalid approval")
    require(record["evidence"] == evidence(root, gate), "Approval evidence changed; fresh review required")
    require(record["code_fingerprint"] == code_fingerprint(), "Code changed since approval")
    return record["decision"]


def workbook(path, sheets):
    """Dependency-free OOXML, text cells (no formula injection), chunked below Excel limits."""
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        names = list(sheets)
        require(len(names) == len(set(names)) and all(len(n) <= 31 for n in names), "Invalid worksheet names")
        z.writestr("[Content_Types].xml", '<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/xl/workbook.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>' + ''.join(f'<Override PartName="/xl/worksheets/sheet{i}.xml" ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.worksheet+xml"/>' for i in range(1, len(names)+1)) + '</Types>')
        z.writestr("_rels/.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="xl/workbook.xml"/></Relationships>')
        z.writestr("xl/workbook.xml", '<workbook xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main" xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"><sheets>' + ''.join(f'<sheet name="{escape(n)}" sheetId="{i}" r:id="rId{i}"/>' for i, n in enumerate(names, 1)) + '</sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">' + ''.join(f'<Relationship Id="rId{i}" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/worksheet" Target="worksheets/sheet{i}.xml"/>' for i in range(1, len(names)+1)) + '</Relationships>')
        for i, data in enumerate(sheets.values(), 1):
            data = list(data)
            fields = list(dict.fromkeys(k for r in data for k in r)) or ["status"]
            require(len(data) < 1048576, "CSV exceeds worksheet row limit")
            xml = ['<worksheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"><sheetData>']
            for r in [dict(zip(fields, fields)), *data]:
                xml.append('<row>' + ''.join('<c t="inlineStr"><is><t xml:space="preserve">' + escape(str(r.get(f, ""))) + '</t></is></c>' for f in fields) + '</row>')
            z.writestr(f"xl/worksheets/sheet{i}.xml", ''.join(xml) + '</sheetData></worksheet>')


def panels(path, entries):
    """entries: (label, list[PIL image]); display only."""
    entries = list(entries)
    if not entries:
        entries = [("No eligible samples; see report", [])]
    width = max(1, max(len(v) for _, v in entries)) * 228
    sheet = Image.new("RGB", (width, len(entries)*260), "white")
    draw = ImageDraw.Draw(sheet)
    for i, (label, images) in enumerate(entries):
        draw.text((2, i*260), label[:110], fill="black")
        for j, im in enumerate(images):
            im = im.copy()
            im.thumbnail((224, 224))
            sheet.paste(im, (j*228, i*260+28))
    sheet.save(path)


def distribution_plot(path, groups, feature):
    """Independent exported PNG showing per-group quantiles, no plotting dependency."""
    sheet = Image.new("RGB", (1000, max(180, 70*len(groups)+80)), "white")
    draw = ImageDraw.Draw(sheet)
    values = [float(r[feature]) for rs in groups.values() for r in rs if feature in r]
    if not values:
        draw.text((20, 20), "No values: " + feature, fill="black")
    else:
        lo, hi = min(values), max(values)
        draw.text((20, 10), feature + " : 5 / 25 / 50 / 75 / 95 percentiles", fill="black")
        for i, (label, rs) in enumerate(groups.items()):
            v = [float(r[feature]) for r in rs if feature in r]
            if not v:
                continue
            q = np.quantile(v, [.05, .25, .5, .75, .95])
            xs = [330+int((x-lo)/max(hi-lo, 1e-12)*620) for x in q]
            y = 60+i*70
            draw.text((5, y-8), f"{label[:45]} n={len(v)}", fill="black")
            draw.line((xs[0], y, xs[4], y), fill="black", width=2)
            draw.rectangle((xs[1], y-8, xs[3], y+8), outline="blue", width=2)
            draw.line((xs[2], y-12, xs[2], y+12), fill="red", width=2)
            draw.text((330, y+15), f"{q[0]:.4g} / {q[2]:.4g} / {q[4]:.4g}", fill="black")
    sheet.save(path)
