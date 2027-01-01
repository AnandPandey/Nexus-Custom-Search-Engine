"""Downloads the published data while the image is built. Uses the standard library only.

deploy/data.json says where it is: {"url": "https://...", "sha256": "..."}.
Without that file the image is built without data, for use with a volume.
"""

import hashlib
import json
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path


def main(config: Path, target: Path) -> None:
    target.mkdir(parents=True, exist_ok=True)
    if not config.exists():
        print("no data.json: building without data")
        return
    wanted = json.loads(config.read_text(encoding="utf-8"))
    digest = hashlib.sha256()
    with tempfile.TemporaryFile() as file:
        with urllib.request.urlopen(wanted["url"], timeout=60) as response:
            while chunk := response.read(1 << 20):
                digest.update(chunk)
                file.write(chunk)
        if digest.hexdigest() != wanted["sha256"]:
            raise SystemExit("the downloaded data does not match its checksum")
        file.seek(0)
        with tarfile.open(fileobj=file, mode="r:gz") as archive:
            archive.extractall(target, filter="data")  # refuses paths outside the target
    print(f"data is in {target}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
