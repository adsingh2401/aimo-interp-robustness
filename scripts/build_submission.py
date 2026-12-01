"""Build main- and small-track zips from submission/.

    python scripts/build_submission.py            # -> dist/aimo-main.zip, dist/aimo-small.zip
"""

from __future__ import annotations

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "submission"
DIST = ROOT / "dist"


def build(small: bool) -> Path:
    DIST.mkdir(exist_ok=True)
    out = DIST / f"aimo-{'small' if small else 'main'}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path in sorted(SRC.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and path.name != ".DS_Store":
                z.write(path, path.relative_to(SRC).as_posix())
        if small:
            z.writestr("small.txt", "")
    names = zipfile.ZipFile(out).namelist()
    assert "solution.py" in names and (("small.txt" in names) == small)
    print(f"{out}  ({out.stat().st_size / 1e6:.2f} MB, {len(names)} files)")
    return out


if __name__ == "__main__":
    build(small=False)
    build(small=True)
