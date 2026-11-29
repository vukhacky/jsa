"""Restore the two certificate JSON files and verify their published digests."""
from pathlib import Path
from tempfile import NamedTemporaryFile
import gzip
import hashlib
import json
import os

ROOT = Path(__file__).resolve().parent


def verify_archive(stream, metadata, output=None):
    digest = hashlib.sha256()
    size = 0
    for block in stream:
        digest.update(block)
        size += len(block)
        if output is not None:
            output.write(block)
    if size != metadata["archive_bytes"] or digest.hexdigest() != metadata["archive_sha256"]:
        raise ValueError(f'Invalid compressed archive for {metadata["archive"]}')


def blocks(paths):
    for path in paths:
        with path.open("rb") as src:
            yield from iter(lambda: src.read(1024 * 1024), b"")


def verified_archive(metadata):
    archive = ROOT / metadata["archive"]
    if archive.is_file():
        verify_archive(blocks([archive]), metadata)
        return archive
    if "parts" not in metadata:
        raise FileNotFoundError(archive)
    with NamedTemporaryFile(dir=archive.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with temporary.open("wb") as out:
            verify_archive(blocks(ROOT / part for part in metadata["parts"]), metadata, out)
        os.replace(temporary, archive)
    finally:
        temporary.unlink(missing_ok=True)
    return archive


def unpack(destination, metadata):
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with gzip.open(verified_archive(metadata), "rb") as src, NamedTemporaryFile(
            dir=destination.parent, delete=False
        ) as tmp:
            temporary = Path(tmp.name)
            digest = hashlib.sha256()
            size = 0
            for block in iter(lambda: src.read(1024 * 1024), b""):
                size += len(block)
                digest.update(block)
                tmp.write(block)
        if size != metadata["bytes"] or digest.hexdigest() != metadata["sha256"]:
            raise ValueError(f"Invalid certificate data for {destination.name}")
        os.replace(temporary, destination)
        print(f"Verified {destination.name}: {size} bytes")
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


if __name__ == "__main__":
    manifest = json.loads((ROOT / "inputs/manifest.json").read_text())
    for name, metadata in manifest.items():
        unpack(ROOT / name, metadata)
