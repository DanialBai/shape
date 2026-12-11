"""Split one yearly certificate file of the national archive (registration of 2026-11-21, §2).

Each call writes certificate metadata and earlier ratings by authority and seals every rating
lodged from 1 October 2023 as public-key ciphertext. Rating values are never printed, logged or
summarised; receipts hold counts and file hashes only.
"""

from __future__ import annotations

import io
import json
import os
import re
import shutil
import subprocess
from collections import Counter
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from property_energy.external_validation.pairs import METADATA
from property_energy.external_validation.prepare import ID, QUALITY_FIELDS, digest, write_json


SEAL_FROM = "2023-10-01"
EXTRA = ("local_authority_label", "region", "country", "tenure")
META_COLUMNS = (*METADATA, *EXTRA)
RATING_COLUMNS = tuple(dict.fromkeys((ID, "lodgement_datetime", *QUALITY_FIELDS)))
UNASSIGNED = "_unassigned"
AUTHORITY_CODE = r"[EW]\d{8}"
MEMBER = re.compile(r"certificates-(\d{4})\.csv")
KEY = "_authority"

Seal = Callable[[bytes, Path], None]


def certificate_members(archive: Path) -> list[str]:
    with ZipFile(archive) as bundle:
        return sorted(name for name in bundle.namelist() if MEMBER.fullmatch(Path(name).name))


def gpg_seal(public_key: Path) -> Seal:
    """Encrypt to the study's public key. The matching private key stays on the author's laptop."""
    def seal(payload: bytes, target: Path) -> None:
        with TemporaryDirectory() as home:
            subprocess.run(["gpg", "--homedir", home, "--batch", "--yes", "--no-tty", "--trust-model", "always",
                            "--recipient-file", str(public_key), "--output", str(target), "--encrypt"],
                           input=payload, check=True, stdout=subprocess.DEVNULL)
    return seal


def _table(frame: pd.DataFrame, columns: tuple[str, ...], key: pd.Series) -> pa.Table:
    schema = pa.schema([(name, pa.string()) for name in (*columns, KEY)])
    return pa.Table.from_pandas(frame.loc[:, list(columns)].assign(**{KEY: key}), schema=schema,
                                preserve_index=False)


def _by_authority(table: pa.Table, folder: Path) -> dict[str, int]:
    folder.mkdir(parents=True, exist_ok=True)
    keys = table.column(KEY)
    rows = {}
    for code in sorted(pc.unique(keys).to_pylist()):
        part = table.filter(pc.equal(keys, code)).drop([KEY])
        pq.write_table(part, folder / f"{code}.parquet", compression="zstd")
        rows[code] = part.num_rows
    return rows


def split_member(archive: Path, member: str, root: Path, seal: Seal, *, chunk_rows: int = 200_000) -> dict:
    match = MEMBER.fullmatch(Path(member).name)
    if not match:
        raise ValueError("Expected a yearly certificate member")
    year = match.group(1)
    receipt_path = root / "receipts" / f"split_{year}.json"
    if receipt_path.exists():
        return json.loads(receipt_path.read_text(encoding="utf-8"))
    final = {"metadata": root / "metadata" / year, "earlier": root / "earlier" / year,
             "sealed": root / "sealed" / f"{year}.parquet.gpg"}
    if any(path.exists() for path in final.values()):
        raise ValueError(f"Outputs for {year} exist without a receipt; inspect them before a second run")
    work = root / "work" / f"split_{year}"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)

    wanted = set(META_COLUMNS) | set(RATING_COLUMNS)
    counts = Counter()
    parts: dict[str, list[pa.Table]] = {"metadata": [], "earlier": [], "later": []}
    cut = pd.Timestamp(SEAL_FROM, tz="UTC")
    with ZipFile(archive) as bundle:
        info = bundle.getinfo(member)
        with bundle.open(member) as stream:
            header = list(pd.read_csv(stream, nrows=0, encoding="utf-8-sig").columns)
        names = {name: name.strip().lower().replace("-", "_") for name in header}
        selected = [name for name, column in names.items() if column in wanted]
        if len(selected) != len(wanted) or {names[name] for name in selected} != wanted:
            raise ValueError("Certificate header lacks or repeats a required column")
        with bundle.open(member) as stream:
            for frame in pd.read_csv(stream, usecols=selected, dtype="string", chunksize=chunk_rows,
                                     encoding="utf-8-sig"):
                frame = frame.rename(columns=names)
                lodged = pd.to_datetime(frame["lodgement_datetime"], format="mixed", errors="coerce", utc=True)
                early = (lodged < cut).to_numpy(dtype=bool)
                code = frame["local_authority"].str.strip()
                code = code.where(code.str.fullmatch(AUTHORITY_CODE).fillna(False), UNASSIGNED)
                counts["rows"] += len(frame)
                counts["earlier_rows"] += int(early.sum())
                counts["later_rows"] += int((~early).sum())
                counts["undated_rows"] += int(lodged.isna().sum())
                parts["metadata"].append(_table(frame, META_COLUMNS, code))
                parts["earlier"].append(_table(frame.loc[early], RATING_COLUMNS, code.loc[early]))
                parts["later"].append(_table(frame.loc[~early], RATING_COLUMNS, code.loc[~early]))
    if not counts["rows"]:
        raise ValueError("Empty certificate member")
    tables = {name: pa.concat_tables(chunks) for name, chunks in parts.items()}
    by_code = _by_authority(tables["metadata"], work / "metadata")
    earlier_by_code = _by_authority(tables["earlier"], work / "earlier") if tables["earlier"].num_rows else {}
    if sum(by_code.values()) != counts["rows"] or sum(earlier_by_code.values()) != counts["earlier_rows"]:
        raise ValueError("Row counts changed between reading and writing")
    if tables["later"].num_rows:
        sink = io.BytesIO()
        pq.write_table(tables["later"].drop([KEY]), sink, compression="zstd")
        seal(sink.getvalue(), work / "sealed.parquet.gpg")
        del sink

    hashes = {}
    for name in ("metadata", "earlier"):
        source = work / name
        if source.exists():
            final[name].parent.mkdir(parents=True, exist_ok=True)
            source.replace(final[name])
            hashes.update({f"{name}/{year}/{path.name}": digest(path) for path in sorted(final[name].iterdir())})
    if (work / "sealed.parquet.gpg").exists():
        final["sealed"].parent.mkdir(parents=True, exist_ok=True)
        (work / "sealed.parquet.gpg").replace(final["sealed"])
        hashes[f"sealed/{year}.parquet.gpg"] = digest(final["sealed"])
    shutil.rmtree(work, ignore_errors=True)
    receipt = {"member": member, "member_bytes": info.file_size, "member_crc32": f"{info.CRC:08x}",
               "archive_bytes": archive.stat().st_size, "sealed_from": SEAL_FROM, **counts,
               "unassigned_rows": by_code.get(UNASSIGNED, 0),
               "authority_rows": {code: rows for code, rows in by_code.items() if code != UNASSIGNED},
               "files_sha256": hashes, "job_id": os.getenv("SLURM_JOB_ID"), "node": os.getenv("SLURMD_NODENAME"),
               "finished_utc": datetime.now(timezone.utc).isoformat()}
    write_json(receipt_path, receipt)
    return receipt


def verify_split(root: Path, members: list[str]) -> dict:
    """Check every receipt against the files on disk and return national counts."""
    total = Counter()
    authorities = Counter()
    files = 0
    for member in members:
        year = MEMBER.fullmatch(Path(member).name).group(1)
        receipt = json.loads((root / "receipts" / f"split_{year}.json").read_text(encoding="utf-8"))
        if receipt["member"] != member or receipt["rows"] != receipt["earlier_rows"] + receipt["later_rows"]:
            raise ValueError(f"Inconsistent receipt for {year}")
        if receipt["rows"] != receipt["unassigned_rows"] + sum(receipt["authority_rows"].values()):
            raise ValueError(f"Authority rows do not add up for {year}")
        for name, checksum in receipt["files_sha256"].items():
            if digest(root / name) != checksum:
                raise ValueError(f"File differs from its receipt: {name}")
        files += len(receipt["files_sha256"])
        for key in ("rows", "earlier_rows", "later_rows", "undated_rows", "unassigned_rows"):
            total[key] += receipt[key]
        authorities.update(receipt["authority_rows"])
    return {"members": len(members), "files_verified": files, **total, "authority_codes": len(authorities),
            "authority_rows": dict(sorted(authorities.items()))}
