#!/usr/bin/env -S uv run --no-project --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = []
# ///
"""Publish an externally pulled SquashFS image and register its store in a site file."""

import argparse
import gzip
import io
import json
from pathlib import Path
import re
import subprocess
import sys
import tarfile
import tempfile
import tomllib

from publish import publish


README = """This image was imported from a container registry, not built from a recipe.
No recipe source is available; see provenance in manifest.json for the reference.
"""


def write_inputs(reference: str, directory: Path) -> tuple[Path, Path]:
    """Write provenance and a placeholder source archive for an imported image."""
    repository, _, tag = reference.rpartition(":")
    if not repository or "/" in tag:
        raise ValueError(f"reference must be <registry>/<repository>:<tag>: {reference}")
    host, _, path = repository.partition("/")
    provenance = directory / "provenance.json"
    provenance.write_text(json.dumps({
        "source": {"repository": repository, "head": tag},
        "recipe": f"enroot import 'docker://{host}#{path}:{tag}'",
        "build_args": {},
    }, indent=2) + "\n")
    # Fixed metadata keeps the archive byte-identical, so re-registration is idempotent.
    data = README.encode()
    member = tarfile.TarInfo("README.txt")
    member.size, member.mode = len(data), 0o644
    source = directory / "source.tar.gz"
    with source.open("wb") as raw, gzip.GzipFile(fileobj=raw, mode="wb", mtime=0) as compressed:
        with tarfile.open(fileobj=compressed, mode="w", format=tarfile.USTAR_FORMAT) as archive:
            archive.addfile(member, io.BytesIO(data))
    return source, provenance


def register_store(site: Path, name: str, store: Path, write: bool = True) -> bool:
    """Add name = store to [image_stores]; return False if already present.

    With write=False, only check that the entry can be added without a conflict.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise ValueError(f"store name must be a bare TOML key: {name}")
    text = site.read_text()
    stores = tomllib.loads(text).get("image_stores", {})
    if name in stores:
        if Path(stores[name]).resolve() != store:
            raise ValueError(f"{site}: image store {name!r} already maps to {stores[name]}")
        return False
    if not write:
        return True
    entry = f'{name} = {json.dumps(str(store))}\n'
    header = re.search(r"^\[image_stores\][ \t]*(#.*)?\n", text, re.MULTILINE)
    if header:
        text = text[:header.end()] + entry + text[header.end():]
    else:
        text = text.rstrip("\n") + "\n\n[image_stores]\n" + entry
    site.write_text(text)
    return True


def main() -> None:
    """Publish the image, register its store, and report the selection."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="SquashFS image, e.g. from enroot import")
    parser.add_argument("--reference", required=True,
                        help="registry reference the image was pulled from (<host>/<repo>:<tag>)")
    parser.add_argument("--store-name", required=True, help="key to use in the site's [image_stores]")
    parser.add_argument("--store", type=Path, required=True, help="writable image store directory")
    parser.add_argument("--site", type=Path, default=Path("local.toml"),
                        help="site file to register the store in (default: local.toml)")
    args = parser.parse_args()
    store = args.store.resolve()
    try:
        if not args.site.is_file():
            raise ValueError(f"site file not found: {args.site}")
        # Check for a conflicting store name before the (potentially large) copy.
        register_store(args.site, args.store_name, store, write=False)
        with tempfile.TemporaryDirectory(prefix="register-image-") as workspace:
            source, provenance = write_inputs(args.reference, Path(workspace))
            print(f"Publishing {args.image} to {store} ...", file=sys.stderr, flush=True)
            image = publish(args.image, source, provenance, store)
        added = register_store(args.site, args.store_name, store)
    except (OSError, ValueError, tarfile.TarError, tomllib.TOMLDecodeError,
            subprocess.CalledProcessError) as error:
        parser.exit(1, f"Registration failed: {error}\n")
    checksum = image.parent.name
    print(f"{args.site}: {'added' if added else 'already has'} "
          f"[image_stores].{args.store_name} = {store}", file=sys.stderr)
    print(f"Published image: {image}", file=sys.stderr)
    print(f"The original {args.image} was left in place; delete it when no longer needed.",
          file=sys.stderr)
    print(f"Select it in experiment.toml with:\n\n[image]\nstore = \"{args.store_name}\"\n"
          f"sha256 = \"{checksum}\"\n\nExperiment suffix: -i{checksum[:12]}", file=sys.stderr)
    print(checksum)


if __name__ == "__main__":
    main()
