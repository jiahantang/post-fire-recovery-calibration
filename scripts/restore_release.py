"""Restore only missing files and refuse to overwrite different local data."""

import hashlib, shutil
from pathlib import Path

root = Path("data/release")
out = Path("data/processed")
out.mkdir(parents=True, exist_ok=True)


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


for line in (root / "SHA256SUMS").read_text().splitlines():
    expected, name = line.split()
    assert Path(name).name == name
    src, target = root / name, out / name
    if sha(src) != expected:
        raise ValueError(f"Checksum mismatch: {src}")
    if target.exists():
        if sha(target) != expected:
            raise FileExistsError(target)
    else:
        shutil.copyfile(src, target)
