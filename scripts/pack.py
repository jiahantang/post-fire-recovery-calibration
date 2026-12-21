"""Create a local no-history archive from the Git index file list plus a narrow data whitelist."""

from pathlib import Path
import subprocess, zipfile, hashlib, re, sys, yaml

tracked = [
    Path(p)
    for p in subprocess.check_output(["git", "ls-files", "-z"]).decode().split("\0")
    if p
]
files = set(tracked)
files.update(Path("data/release").glob("*"))
for L in (3, 12):
    for key in [
        f"cohort_sw_L{L}_theta0.90.parquet",
        f"features_R0_L{L}_theta0.90.parquet",
        f"folds_R0_L{L}.csv",
        f"seq_sw_L{L}.npy",
        f"mask_sw_L{L}.npy",
    ]:
        files.add(Path("data/processed") / key)
for p in Path("runs").glob("p*/*"):
    key = p.parent.name
    if p.name == "meta.json" and key.startswith(("p2_", "p3_", "p4_")):
        files.add(p)
    if p.name in (
        "oof_surv.parquet",
        "scores.csv",
        "bootstrap.parquet",
    ) and re.fullmatch(
        r"p2_B[0-5]_P0|p3_(A[1-8]|DDH)_L6_P0|p4_(zero|time|au|fix)_(A[268]|B[467]|DDH)_P0_[0-4]",
        key,
    ):
        files.add(p)
for p in Path("runs/p5").glob("*/fits.json"):
    files.add(p)
patterns = [
    rb"(?i)[a-z]:[\\/]+(?:users|research|documents and settings)[\\/]",
    rb"(?i)/home/[a-z0-9_-]+/",
    rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----",
    rb"AIza[A-Za-z0-9_-]{35}",
    rb"gh[pousr]_[A-Za-z0-9]{30,}",
    rb'(?i)(?:refresh_token|private_key|client_secret|access_token)["\x27 ]*[:=]\s*["\x27][^"\x27\s]{8,}',
    rb"(?i)projects/[a-z0-9-]+/(?:assets|locations)",
    rb"[\w.-]+@[\w.-]+\.gserviceaccount\.com",
]
assert set(yaml.safe_load(Path("configs/gee.yaml").read_bytes())) == {
    "project_env",
    "seed",
    "collection",
}
for p in files:
    assert p.is_file() and not p.is_symlink() and not p.is_absolute()
    assert not {
        ".git",
        ".local",
        ".env",
        "credentials.json",
        "__pycache__",
    }.intersection(p.parts)
    if p.suffix.lower() in [".npy", ".parquet", ".png", ".pdf"]:
        continue
    s = p.read_bytes()
    if any(re.search(pat, s) for pat in patterns):
        raise ValueError("Review " + str(p))
print(len(files), "files checked")
if "--check" in sys.argv:
    sys.exit()
archive = Path("paper/DeepRecover-reproduction.zip")
with zipfile.ZipFile(
    archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3
) as dest:
    for p in sorted(files):
        dest.write(p, "deeprecover/" + p.as_posix())
with zipfile.ZipFile(archive) as z:
    assert z.testzip() is None
    assert len(z.namelist()) == len(files)
with archive.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
print(archive.stat().st_size, digest)
