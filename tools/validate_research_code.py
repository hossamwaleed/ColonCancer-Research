"""Static source/bundle checks only. Never imports project or executes cells."""
import ast
import base64
import hashlib
import io
import json
from pathlib import Path
import zipfile


def main():
    root = Path(__file__).resolve().parents[1]
    files = [*root.glob("*.py"), *(root/"prefeature").glob("*.py"), *(root/"tools").glob("*.py")]
    for path in files:
        ast.parse(path.read_text(encoding="utf-8-sig"), filename=str(path))
    notebook = json.loads((root/"ColonCancer_Implementation.ipynb").read_text(encoding="utf-8"))
    cells = [c for c in notebook["cells"] if c.get("metadata", {}).get("prefeature_generated") and c["cell_type"] == "code"]
    trees = {}
    for cell in cells:
        source = "".join(line for line in cell["source"] if not line.lstrip().startswith(("%", "!")))
        trees[cell["id"]] = ast.parse(source, filename=cell["id"])
        if cell.get("execution_count") is not None or cell.get("outputs"):
            raise ValueError("Generated research cells must have no execution results")
    setup = trees["prefeature-setup"]
    calls = [n for n in ast.walk(setup) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "b64decode"]
    assert len(calls) == 1
    bundle = base64.b64decode(ast.literal_eval(calls[0].args[0]))
    with zipfile.ZipFile(io.BytesIO(bundle)) as archive:
        for name in archive.namelist():
            assert archive.read(name) == (root/name).read_bytes(), f"Stale bundled source: {name}"
        print(f"PASS: {len(files)} Python files; {len(cells)} generated code cells; {len(archive.namelist())} matching bundled sources")
    expected = hashlib.sha256(bundle).hexdigest()
    assert expected in "".join(next(c for c in cells if c["id"] == "prefeature-setup")["source"])
    print("Bundle SHA256:", expected)


if __name__ == "__main__":
    main()
