"""Packs a folder made by `nexus publish`, and writes deploy/data.json.

The result is cut into parts, so that a broken upload does not start from zero.

python deploy/pack_data.py backend/data/public https://github.com/USER/REPO/releases/download/data-1
"""

import hashlib
import json
import sys
import tarfile
from pathlib import Path

NEEDED = ("nexus.db", "index", "model")
PART = 8 << 20  # bytes


def main(folder: Path, url: str) -> None:
    missing = [name for name in NEEDED if not (folder / name).exists()]
    if missing:
        raise SystemExit(f"{folder} has no {', '.join(missing)}; run: nexus publish")
    packed = folder.with_name("nexus-data.tar.xz")
    with tarfile.open(packed, "w:xz") as archive:
        for name in NEEDED:  # only these: never the query log
            archive.add(folder / name, name)
    content = packed.read_bytes()
    packed.unlink()
    parts = folder.with_name("parts")
    parts.mkdir(exist_ok=True)
    for old in parts.glob("nexus-data.*"):
        old.unlink()
    urls = []
    for number, start in enumerate(range(0, len(content), PART)):
        name = f"nexus-data.{number:02}"
        (parts / name).write_bytes(content[start : start + PART])
        urls.append(f"{url.rstrip('/')}/{name}")
    config = Path(__file__).with_name("data.json")
    wanted = {"urls": urls, "sha256": hashlib.sha256(content).hexdigest()}
    config.write_text(json.dumps(wanted, indent=2) + "\n", "utf-8")
    print(f"{parts}: {len(urls)} parts, {len(content) >> 20} MB\n{config}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
