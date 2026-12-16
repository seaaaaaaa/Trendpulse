"""What the weekly job needs from one run to the next, packed for GitHub release assets.

A GitHub runner starts empty, and the full data folder is ~80 GB, so the job carries only what it
reads (~4 GB): silver pageviews, edits and entities, the top-1,000 lists, the Wikidata snapshot and
the final models. It is split in two:

  base   everything up to the end of the original scope (2026-11) plus the models. Uploaded once,
         from the machine that built the project (scripts/bootstrap_state.sh). Never changes.
  delta  everything newer: live months of silver pageviews and top lists, recent edits, the slim
         daily files. Replaced after every weekly run.

Each kind is written as tar parts of at most PART_BYTES (GitHub's limit is 2 GiB per asset).
"""

from __future__ import annotations

import io
import json
import re
import tarfile
from collections.abc import Iterator
from pathlib import Path

from trendpulse import paths
from trendpulse.config import scope

PART_BYTES = 1_900_000_000
ROOTS = [
    "silver/entities",
    "silver/pageviews",
    "silver/pageviews_access",
    "silver/edits",
    "bronze/toplists",
    "bronze/toplists_daily",
    "bronze/daily_dumps",
    "bronze/dump_archive",
    "bronze/wikidata",
    "bronze/page_props",
    "models",
]
MONTH = re.compile(r"month=(\d{4}-\d{2})|_built_(\d{4}-\d{2})")


def _cutoff() -> str:
    end = scope().period.end
    return f"{end.year:04d}-{end.month:02d}"


def kind(rel: str, cutoff: str) -> str | None:
    """'base', 'delta' or None (not carried) for a path relative to the data folder."""
    if rel.startswith(("bronze/daily_dumps/", "bronze/toplists_daily/")) or "/rc-" in rel:
        return "delta"
    m = MONTH.search(rel)
    if rel.startswith("bronze/dump_archive/"):
        # only live months are carried (their packed partitions hold our pages only)
        return "delta" if m and (m.group(1) or m.group(2)) > cutoff else None
    if m:
        return "base" if (m.group(1) or m.group(2)) <= cutoff else "delta"
    return "base"


def files(which: str, root: Path | None = None) -> list[Path]:
    root = root or paths.DATA
    cutoff = _cutoff()
    out = []
    for r in ROOTS:
        for f in sorted((root / r).rglob("*")):
            rel = f.relative_to(root).as_posix()
            if f.is_file() and not f.name.endswith((".tmp", ".part")) and kind(rel, cutoff) == which:
                out.append(f)
    return out


def _parts(fs: list[Path]) -> Iterator[list[Path]]:
    part, size = [], 0
    for f in fs:
        s = f.stat().st_size
        if part and size + s > PART_BYTES:
            yield part
            part, size = [], 0
        part.append(f)
        size += s
    if part:
        yield part


def pack(which: str, out_dir: Path, root: Path | None = None) -> list[Path]:
    """Write <which>-NN.tar (+ <which>.json listing the parts)."""
    root = root or paths.DATA
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{which}-*.tar"):
        old.unlink()
    written = []
    for i, part in enumerate(_parts(files(which, root))):
        tar_path = out_dir / f"{which}-{i:02d}.tar"
        with tarfile.open(tar_path, "w") as tar:
            for f in part:
                tar.add(f, arcname=f.relative_to(root).as_posix())
        written.append(tar_path)
    manifest = {"parts": [p.name for p in written]}
    (out_dir / f"{which}.json").write_text(json.dumps(manifest, indent=2))
    return written


def unpack(in_dir: Path, root: Path | None = None) -> int:
    """Extract every base-*.tar then delta-*.tar found in in_dir into the data folder."""
    root = root or paths.DATA
    root.mkdir(parents=True, exist_ok=True)
    n = 0
    for which in ("base", "delta"):
        for tar_path in sorted(in_dir.glob(f"{which}-*.tar")):
            with tarfile.open(tar_path) as tar:
                tar.extractall(root, filter="data")
                n += len(tar.getnames())
    return n


def summary(root: Path | None = None) -> str:
    buf = io.StringIO()
    for which in ("base", "delta"):
        fs = files(which, root)
        buf.write(f"{which}: {len(fs)} files, {sum(f.stat().st_size for f in fs) / 1e9:.2f} GB\n")
    return buf.getvalue()
