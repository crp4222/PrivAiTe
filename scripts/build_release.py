"""Build and byte-compare two release distributions at one source timestamp."""

from __future__ import annotations

import argparse
import gzip
import hashlib
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path


def normalize_sdist(archive: Path, epoch: int) -> None:
    # Setuptools includes build-time directory mtimes and the local uid/gid in
    # its source archive. Keep each member's content, path, links and mode.
    target = archive.with_suffix(".normalized")
    with tarfile.open(archive, "r:gz") as source, target.open("wb") as raw:
        with gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=epoch) as compressed:
            with tarfile.open(fileobj=compressed, mode="w") as result:
                for info in sorted(source.getmembers(), key=lambda member: member.name):
                    info.mtime = epoch
                    info.uid = info.gid = 0
                    info.uname = info.gname = ""
                    for key in ("mtime", "atime", "ctime"):
                        info.pax_headers.pop(key, None)
                    result.addfile(info, source.extractfile(info) if info.isfile() else None)
    target.replace(archive)


def build(dest: Path, epoch: int, isolated: bool) -> dict[str, str]:
    command = [sys.executable, "-m", "build", "--outdir", str(dest)]
    if not isolated:
        command.append("--no-isolation")
    subprocess.run(command, check=True, env={**os.environ, "SOURCE_DATE_EPOCH": str(epoch)})
    archives = list(dest.glob("*.tar.gz"))
    wheels = list(dest.glob("*.whl"))
    if len(archives) != 1 or len(wheels) != 1:
        raise ValueError("Expected one wheel and one source distribution")
    normalize_sdist(archives[0], epoch)
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in [*archives, *wheels]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outdir", type=Path, default=Path("dist"))
    parser.add_argument("--no-isolation", action="store_true")
    args = parser.parse_args()
    epoch = int(subprocess.check_output(["git", "log", "-1", "--format=%ct"], text=True).strip())
    first = build(args.outdir, epoch, not args.no_isolation)
    with tempfile.TemporaryDirectory() as temporary:
        if build(Path(temporary), epoch, not args.no_isolation) != first:
            raise SystemExit("Release rebuild differed")
    for name, digest in sorted(first.items()):
        print(digest, name)
