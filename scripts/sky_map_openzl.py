#!/usr/bin/env python3
"""Repack Kangaroo sky-map NPZ files with lossless OpenZL compression."""

from __future__ import annotations

import argparse
import ast
import json
import os
import shutil
import subprocess
import tempfile
import zipfile
import zlib
from pathlib import Path
from typing import BinaryIO


MAP_MEMBERS = frozenset({
    "halpha_surface_brightness_erg_s_cm2_arcsec2.npy",
    "hi_column_density_cm2.npy",
})
MANIFEST = "sky-openzl.json"
FORMAT = "kangaroo-sky-openzl-v1"
BUFFER_SIZE = 4 << 20


def _read_map_header(src: BinaryIO, name: str) -> tuple[bytes, int]:
    magic = src.read(8)
    if magic[:6] != b"\x93NUMPY" or magic[6:] not in (b"\x01\x00", b"\x02\x00", b"\x03\x00"):
        raise ValueError(f"{name}: not a supported NPY file")
    width = 2 if magic[6] == 1 else 4
    length = src.read(width)
    header_size = int.from_bytes(length, "little")
    if len(length) != width or not 0 < header_size <= 10_000:
        raise ValueError(f"{name}: invalid NPY header length")
    header = src.read(header_size)
    if len(header) != header_size:
        raise ValueError(f"{name}: truncated NPY header")
    try:
        spec = ast.literal_eval(header.decode("utf-8" if magic[6] == 3 else "latin1").strip())
    except (ValueError, SyntaxError, RecursionError) as exc:
        raise ValueError(f"{name}: invalid NPY header") from exc
    if (not isinstance(spec, dict) or spec.get("descr") != "<f8"
            or not isinstance(shape := spec.get("shape"), tuple) or len(shape) != 1
            or type(shape[0]) is not int or shape[0] <= 0):
        raise ValueError(f"{name}: expected a one-dimensional little-endian float64 array")
    return magic + length + header, shape[0] * 8


def _member_names(archive: zipfile.ZipFile) -> set[str]:
    names = archive.namelist()
    if len(names) != len(set(names)):
        raise ValueError("duplicate ZIP member names")
    return set(names)


def _copy_member(source: zipfile.ZipFile, dest: zipfile.ZipFile, name: str) -> None:
    with source.open(name) as src, dest.open(name, "w", force_zip64=True) as dst:
        shutil.copyfileobj(src, dst, BUFFER_SIZE)


def compress(source: Path, dest: Path, scratch: Path, zli: str, level: int) -> None:
    raw, encoded = scratch / "map.bin", scratch / "map.zl"
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as dst:
        names = _member_names(src)
        if not names & MAP_MEMBERS or any(not name.endswith(".npy") for name in names):
            raise ValueError("expected a sky-map NPZ with at least one H-alpha or H I array")
        maps = {}
        for info in src.infolist():
            name = info.filename
            if name not in MAP_MEMBERS:
                _copy_member(src, dst, name)
                continue
            with src.open(info) as pixels, raw.open("wb") as out:
                header, nbytes = _read_map_header(pixels, name)
                if info.file_size != len(header) + nbytes:
                    raise ValueError(f"{name}: size does not match the NPY header")
                shutil.copyfileobj(pixels, out, BUFFER_SIZE)
            # Treat each float as an opaque 64-bit word; no numeric conversion.
            subprocess.run([
                zli, "compress", "--strict", "--profile", "le-u64", "--level", str(level),
                "--chunk-size", "16MiB", str(raw), "-o", str(encoded),
            ], check=True)
            dst.writestr(name, header)
            dst.write(encoded, name + ".zl", compress_type=zipfile.ZIP_STORED)
            maps[name] = info.CRC
            raw.unlink()
            encoded.unlink()
        dst.writestr(MANIFEST, json.dumps({"format": FORMAT, "maps": maps}))


def decompress(source: Path, dest: Path, scratch: Path, zli: str) -> None:
    raw, encoded = scratch / "map.bin", scratch / "map.zl"
    with zipfile.ZipFile(source) as src, zipfile.ZipFile(dest, "w", zipfile.ZIP_DEFLATED) as dst:
        names = _member_names(src)
        if MANIFEST not in names or src.getinfo(MANIFEST).file_size > 10_000:
            raise ValueError("missing or invalid OpenZL sky-map manifest")
        manifest = json.loads(src.read(MANIFEST))
        if not isinstance(manifest, dict) or manifest.get("format") != FORMAT:
            raise ValueError("unsupported OpenZL sky-map format")
        maps = manifest.get("maps")
        if (not isinstance(maps, dict) or not maps or set(maps) != names & MAP_MEMBERS
                or any(type(crc) is not int or not 0 <= crc <= 0xffffffff for crc in maps.values())):
            raise ValueError("invalid OpenZL sky-map manifest")
        streams = {name + ".zl" for name in maps}
        if not streams <= names or any(not name.endswith(".npy") for name in names - streams - {MANIFEST}):
            raise ValueError("missing or unexpected OpenZL sky-map members")
        for name in src.namelist():
            if name == MANIFEST or name in streams:
                continue
            if name not in maps:
                _copy_member(src, dst, name)
                continue
            with src.open(name) as head:
                header, nbytes = _read_map_header(head, name)
                if head.read(1):
                    raise ValueError(f"{name}: unexpected data after the NPY header")
            with src.open(name + ".zl") as stream, encoded.open("wb") as out:
                shutil.copyfileobj(stream, out, BUFFER_SIZE)
            subprocess.run([zli, "decompress", str(encoded), "-o", str(raw)], check=True)
            if raw.stat().st_size != nbytes:
                raise ValueError(f"{name}: decoded size does not match the NPY header")
            crc = zlib.crc32(header)
            with raw.open("rb") as pixels, dst.open(name, "w", force_zip64=True) as out:
                out.write(header)
                while block := pixels.read(BUFFER_SIZE):
                    crc = zlib.crc32(block, crc)
                    out.write(block)
            if crc != maps[name]:
                raise ValueError(f"{name}: decoded NPY checksum mismatch")
            raw.unlink()
            encoded.unlink()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("compress", "decompress"):
        sub = commands.add_parser(command, allow_abbrev=False)
        sub.add_argument("source", type=Path)
        sub.add_argument("destination", type=Path)
        sub.add_argument("--zli", default="zli", help="OpenZL CLI executable (default: zli on PATH)")
        sub.add_argument("--force", action="store_true", help="replace an existing destination")
        if command == "compress":
            sub.add_argument("--level", type=int, default=6, help="OpenZL level (default: 6)")
    args = parser.parse_args(argv)
    source, destination = args.source, args.destination
    try:
        if source.resolve() == destination.resolve() or (destination.exists() and source.samefile(destination)):
            raise ValueError("source and destination are the same file")
        if (destination.exists() or destination.is_symlink()) and not args.force:
            raise FileExistsError(f"{destination} already exists (use --force to replace it)")
        zli = shutil.which(args.zli)
        if zli is None:
            raise ValueError(f"cannot find OpenZL executable {args.zli!r}; set --zli or update PATH")
        with tempfile.TemporaryDirectory(prefix="sky-openzl-") as scratch:
            fd, path = tempfile.mkstemp(prefix=f".{destination.name}.", dir=destination.parent)
            os.close(fd)
            temp = Path(path)
            try:
                if args.command == "compress":
                    compress(source, temp, Path(scratch), zli, args.level)
                else:
                    decompress(source, temp, Path(scratch), zli)
                if args.force:
                    os.replace(temp, destination)
                else:
                    os.link(temp, destination)
            finally:
                temp.unlink(missing_ok=True)
    except (ValueError, OSError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
