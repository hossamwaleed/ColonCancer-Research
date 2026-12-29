"""Fetch ONLY the eight ADPv2 metadata/annotation CSVs; never image/archive bodies."""
import csv
import hashlib
import io
import json
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

RECORD = "https://zenodo.org/api/records/15312792"
ALLOWED = {f"colon_{kind}_batch_{batch}.csv" for batch in (18, 19, 20, 21)
           for kind in ("metadata", "annotations")}


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False)+"\n", encoding="utf-8")


def fetch(root):
    run = Path(root)/("audit_v1.0_"+datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    raw = run/"inputs"
    raw.mkdir(parents=True, exist_ok=False)
    with urllib.request.urlopen(RECORD, timeout=45) as response:
        record_bytes = response.read(2000000)
    record = json.loads(record_bytes)
    (raw/"zenodo_record.json").write_bytes(record_bytes)
    files = {r["key"]: r for r in record["files"]}
    evidence = []
    for name in sorted(ALLOWED):
        item = files[name]
        assert item["size"] <= 1000000 and name.endswith(".csv")
        url = item["links"]["self"]
        assert url.startswith("https://zenodo.org/") and name in url
        with urllib.request.urlopen(url, timeout=45) as response:
            data = response.read(1000001)
        assert len(data) == item["size"] <= 1000000
        assert item["checksum"] == "md5:"+hashlib.md5(data).hexdigest()
        (raw/name).write_bytes(data)
        reader = csv.DictReader(io.StringIO(data.decode("utf-8-sig")))
        rows = list(reader)
        evidence.append({"filename": name, "download_url": url, "bytes": len(data),
            "publisher_checksum": item["checksum"], "sha256": hashlib.sha256(data).hexdigest(),
            "row_count": len(rows), "columns": reader.fieldnames})
    write(run/"input_provenance.json", {"record": RECORD, "record_id": record["id"],
        "record_sha256": hashlib.sha256(record_bytes).hexdigest(), "files": evidence,
        "downloaded_image_files": 0, "downloaded_archive_bytes": 0})
    print(str(run.resolve()), flush=True)
    for batch in (18, 19, 20, 21):
        with (raw/f"colon_metadata_batch_{batch}.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = [{k: v.strip() for k, v in r.items()} for r in csv.DictReader(stream)]
        from collections import Counter
        print(json.dumps({"batch": batch, "rows": len(rows), "slides": len({r['WSI Name'] for r in rows}),
            "stain": dict(Counter(r["Staining Information"] for r in rows)),
            "ppm": dict(Counter(r["PPM"] for r in rows)), "magnification": dict(Counter(r["Magnification"] for r in rows)),
            "vendor": dict(Counter(r["Vendor"] for r in rows)),
            "institution_examples": sorted({r["Institution Name"] for r in rows})[:35]}, ensure_ascii=True))
    return run


if __name__ == "__main__":
    fetch(Path(__file__).resolve().parents[1]/"outputs/Normal_Data_Selection_Compatibility_Audit")
