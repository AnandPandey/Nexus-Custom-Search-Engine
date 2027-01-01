"""Packs a folder made by `nexus publish` into one file, and writes deploy/data.json.

python deploy/pack_data.py backend/data/public https://github.com/USER/REPO/releases/download/data-1/nexus-data.tar.gz
"""  # noqa: E501

import hashlib
import json
import sys
import tarfile
from pathlib import Path

NEEDED = ("nexus.db", "index", "model")


def main(folder: Path, url: str) -> None:
    missing = [name for name in NEEDED if not (folder / name).exists()]
    if missing:
        raise SystemExit(f"{folder} has no {', '.join(missing)}; run: nexus publish")
    packed = folder.with_name("nexus-data.tar.gz")
    with tarfile.open(packed, "w:gz") as archive:
        for name in NEEDED:  # only these: never the query log
            archive.add(folder / name, name)
    checksum = hashlib.sha256(packed.read_bytes()).hexdigest()
    config = Path(__file__).with_name("data.json")
    config.write_text(json.dumps({"url": url, "sha256": checksum}, indent=2) + "\n", "utf-8")
    print(f"{packed} ({packed.stat().st_size >> 20} MB)\n{config}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
