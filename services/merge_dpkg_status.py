# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Merge overlay dpkg stanzas into the base OCI image's /var/lib/dpkg/status.

Reads the base image's OCI layout to extract /var/lib/dpkg/status, then merges overlay package stanzas from a
rules_distroless dpkg_status tar. Packages present in both are replaced with the overlay version (upgraded). The merged
result is written as a tar containing /var/lib/dpkg/status.
"""

from __future__ import annotations

import gzip
import io
import json
import logging
from pathlib import Path
import posixpath
import sys
import tarfile
from typing import IO

logger = logging.getLogger(__name__)

_DPKG_STATUS_PATH = "./var/lib/dpkg/status"
_DPKG_STATUS_PATH_NO_PREFIX = "var/lib/dpkg/status"
_DPKG_INFO_DIR = "./var/lib/dpkg/info"

# Upper bound on the decompressed size of a single dpkg status file we are willing to read into memory. Real
# /var/lib/dpkg/status files are a few MiB even for large images; this generous cap guards against decompression
# ("zip bomb") attacks where a small archive expands to gigabytes.
_MAX_DPKG_STATUS_BYTES = 256 * 1024 * 1024  # 256 MiB

# Resource-consumption thresholds applied while expanding an archive, guarding against decompression-bomb attacks
# (small archives that expand to exhaust memory, disk, or inodes):
#   * total uncompressed bytes read across all members of a single archive,
#   * total number of members (entries) processed in a single archive, and
#   * the ratio of bytes actually read for one member to the size that member declares.
_MAX_ARCHIVE_BYTES = 1024 * 1024 * 1024  # 1 GiB total uncompressed per archive
_MAX_ARCHIVE_ENTRIES = 100_000
_MAX_ENTRY_COMPRESSION_RATIO = 100
_READ_CHUNK_BYTES = 1024 * 1024  # 1 MiB read granularity


def _read_member_guarded(
    extracted: IO[bytes],
    declared_size: int,
    source: str,
    max_bytes: int = _MAX_DPKG_STATUS_BYTES,
) -> bytes:
    """Read a tar member's contents in chunks while defending against decompression bombs.

    Reads at most ``max_bytes`` and aborts early via ``ValueError`` if either the running byte count exceeds
    ``max_bytes`` or the ratio of bytes read to the member's declared size exceeds
    ``_MAX_ENTRY_COMPRESSION_RATIO``. Reading incrementally (rather than slurping the whole member) means an
    attacker-controlled archive that under-reports a member's size cannot force us to materialize gigabytes in
    memory before the cap trips.
    """
    size_entry = 0
    chunks: list[bytes] = []
    while True:
        # A member whose real (uncompressed) size dwarfs its declared size is the hallmark of a decompression
        # bomb; bound the ratio of bytes actually read to the declared size before reading the next chunk.
        if declared_size > 0 and size_entry / declared_size > _MAX_ENTRY_COMPRESSION_RATIO:
            msg = f"{source}: decompression ratio exceeds {_MAX_ENTRY_COMPRESSION_RATIO} (possible decompression bomb)"
            raise ValueError(msg)
        chunk = extracted.read(_READ_CHUNK_BYTES)
        if not chunk:
            break
        size_entry += len(chunk)
        if size_entry > max_bytes:
            msg = f"{source} exceeds the maximum allowed size of {max_bytes} bytes (possible decompression bomb)"
            raise ValueError(msg)
        chunks.append(chunk)
    return b"".join(chunks)


def _parse_stanzas(text: str) -> dict[str, str]:
    """Parse dpkg status text into {package_name: stanza_text} dict."""
    stanzas: dict[str, str] = {}
    for stanza in text.split("\n\n"):
        stanza = stanza.strip()
        if not stanza:
            continue
        for line in stanza.splitlines():
            if line.startswith("Package:"):
                pkg_name = line.split(":", 1)[1].strip()
                stanzas[pkg_name] = stanza
                break
    return stanzas


def _get_field(stanza: str, field: str) -> str | None:
    """Extract a field value from a dpkg stanza."""
    for line in stanza.splitlines():
        if line.startswith(f"{field}:"):
            return line.split(":", 1)[1].strip()
    return None


def _validate_safe_member_name(name: str, expected_prefix: str) -> str:
    """Validate that ``name`` is a safe tar member path confined to ``expected_prefix``.

    The merged tar this module writes is later expanded into a container image. Some member names are
    derived from package metadata in the untrusted overlay archive, so an attacker-controlled package
    name could embed ``..`` segments or an absolute path and escape the intended directory on
    extraction (path traversal / Zip-Slip). Reject anything that does not normalize to a path strictly
    under ``expected_prefix``.
    """
    normalized = posixpath.normpath(name)
    prefix = posixpath.normpath(expected_prefix)
    # normpath collapses any ``..``/``.`` segments and strips a leading ``./``; if the result is not strictly
    # nested under the prefix (or is absolute), the original name was attempting to escape.
    if name.startswith("/") or not normalized.startswith(f"{prefix}/"):
        msg = f"refusing to write unsafe tar member name {name!r} (must stay under {expected_prefix!r})"
        raise ValueError(msg)
    return name


def _dpkg_info_name(stanza: str, pkg_name: str) -> str:
    """Return the dpkg info filename stem (e.g. 'libssl3:amd64' or 'gnupg2')."""
    if _get_field(stanza, "Multi-Arch") == "same":
        arch = _get_field(stanza, "Architecture") or "amd64"
        return f"{pkg_name}:{arch}"
    return pkg_name


def _extract_base_dpkg_status(oci_layout_dir: Path) -> str:
    """Extract /var/lib/dpkg/status from an OCI image layout.

    Walks layers bottom-to-top so the last layer that contains the file wins
    (matching OCI overlay semantics).
    """
    index = json.loads((oci_layout_dir / "index.json").read_text())
    manifest_digest = index["manifests"][0]["digest"]
    manifest_blob = oci_layout_dir / "blobs" / manifest_digest.replace(":", "/")
    manifest = json.loads(manifest_blob.read_text())

    status_text = ""
    for layer_desc in manifest["layers"]:
        layer_digest = layer_desc["digest"]
        layer_path = oci_layout_dir / "blobs" / layer_digest.replace(":", "/")
        media_type = layer_desc.get("mediaType", "")

        try:
            opener = gzip.open if ("gzip" in media_type or layer_path.suffix == ".gz") else open
            with opener(layer_path, "rb") as raw, tarfile.open(fileobj=raw, mode="r|*") as tf:
                # Defense-in-depth: enforce the safe ``data`` filter so any extraction rejects absolute paths,
                # ``..`` traversal, and other escaping members. We only read a single known member in-memory below,
                # but setting the filter documents intent and guards against future extract/extractall use.
                tf.extraction_filter = tarfile.data_filter
                # Control resource consumption while expanding the archive: cap the number of entries and the total
                # uncompressed bytes read so a maliciously crafted layer cannot exhaust memory or inodes.
                total_size_archive = 0
                for idx, member in enumerate(tf, start=1):
                    if idx > _MAX_ARCHIVE_ENTRIES:
                        msg = (
                            f"layer {layer_path}: archive contains more than {_MAX_ARCHIVE_ENTRIES} entries "
                            "(possible decompression bomb)"
                        )
                        raise ValueError(msg)
                    if member.name in (_DPKG_STATUS_PATH_NO_PREFIX, _DPKG_STATUS_PATH):
                        if member.size > _MAX_DPKG_STATUS_BYTES:
                            msg = (
                                f"layer {layer_path}: {member.name!r} declares {member.size} bytes, exceeding the "
                                f"maximum allowed size of {_MAX_DPKG_STATUS_BYTES} bytes (possible decompression bomb)"
                            )
                            raise ValueError(msg)
                        extracted = tf.extractfile(member)
                        if extracted:
                            member_bytes = _read_member_guarded(
                                extracted, member.size, f"layer {layer_path}: {member.name!r}"
                            )
                            total_size_archive += len(member_bytes)
                            if total_size_archive > _MAX_ARCHIVE_BYTES:
                                msg = (
                                    f"layer {layer_path}: total uncompressed size exceeds {_MAX_ARCHIVE_BYTES} bytes "
                                    "(possible decompression bomb)"
                                )
                                raise ValueError(msg)
                            status_text = member_bytes.decode("utf-8")
                        break
        except (tarfile.TarError, gzip.BadGzipFile, OSError):
            logger.warning("Skipping layer %s: unable to read as tar archive", layer_path, exc_info=True)
            continue
        except ValueError:
            # A ValueError here is a deliberate guard signal (member exceeds _MAX_DPKG_STATUS_BYTES, a capped-read
            # overflow, or malformed UTF-8), not a "this blob isn't a tar archive" condition. Surface it instead of
            # logging a misleading warning and silently skipping the layer, which would defeat the size cap.
            logger.exception("Aborting dpkg status extraction for layer %s", layer_path)
            raise

    return status_text


def _extract_overlay_stanzas(dpkg_status_tar: Path) -> str:
    """Extract /var/lib/dpkg/status text from a rules_distroless dpkg_status tar."""
    with tarfile.open(dpkg_status_tar, "r:*") as tf:
        # Defense-in-depth: enforce the safe ``data`` filter so any extraction rejects absolute paths,
        # ``..`` traversal, and other escaping members. We only read a single known member in-memory below,
        # but setting the filter documents intent and guards against future extract/extractall use.
        tf.extraction_filter = tarfile.data_filter
        try:
            member = tf.getmember(_DPKG_STATUS_PATH)
        except KeyError:
            msg = f"_extract_overlay_stanzas: member {_DPKG_STATUS_PATH!r} not found in {dpkg_status_tar}"
            raise ValueError(msg) from None
        if member.size > _MAX_DPKG_STATUS_BYTES:
            msg = (
                f"_extract_overlay_stanzas: {_DPKG_STATUS_PATH!r} in {dpkg_status_tar} declares {member.size} bytes, "
                f"exceeding the maximum allowed size of {_MAX_DPKG_STATUS_BYTES} bytes (possible decompression bomb)"
            )
            raise ValueError(msg)
        f = tf.extractfile(member)
        if f is None:
            msg = (
                f"_extract_overlay_stanzas: cannot read {_DPKG_STATUS_PATH!r} from {dpkg_status_tar} "
                "(not a regular file)"
            )
            raise ValueError(msg)
        source = f"_extract_overlay_stanzas: {_DPKG_STATUS_PATH!r} in {dpkg_status_tar}"
        return _read_member_guarded(f, member.size, source).decode("utf-8")


def main() -> None:
    """Merge base and overlay dpkg status files.

    Command-line arguments:
        argv[1]: Path to OCI layout directory containing the base image
        argv[2]: Path to overlay dpkg_status tar file
        argv[3]: Output path for merged dpkg_status tar file
    """
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(name)s: %(message)s")

    if len(sys.argv) < 4:
        logger.error("Usage: %s <oci_layout_dir> <overlay_dpkg_status.tar> <output.tar>", sys.argv[0])
        sys.exit(1)

    oci_layout_dir = Path(sys.argv[1])
    overlay_tar = Path(sys.argv[2])
    output_tar = sys.argv[3]

    logger.info("OCI layout dir: %s", oci_layout_dir)
    logger.info("Overlay tar:    %s", overlay_tar)
    logger.info("Output tar:     %s", output_tar)

    if not oci_layout_dir.is_dir():
        logger.error("OCI layout directory not found: %s", oci_layout_dir)
        sys.exit(1)
    if not (oci_layout_dir / "index.json").is_file():
        logger.error("Not a valid OCI layout (missing index.json): %s", oci_layout_dir)
        sys.exit(1)
    if not overlay_tar.is_file():
        logger.error("Overlay dpkg_status tar not found: %s", overlay_tar)
        sys.exit(1)

    base_text = _extract_base_dpkg_status(oci_layout_dir)
    overlay_text = _extract_overlay_stanzas(overlay_tar)

    base_stanzas = _parse_stanzas(base_text)
    overlay_stanzas = _parse_stanzas(overlay_text)
    logger.info("Base packages: %d, overlay packages: %d", len(base_stanzas), len(overlay_stanzas))

    merged = {**base_stanzas, **overlay_stanzas}
    logger.info("Merged package count: %d", len(merged))

    merged_text = "\n\n".join(merged[pkg] for pkg in sorted(merged)) + "\n"
    merged_bytes = merged_text.encode("utf-8")

    try:
        with tarfile.open(output_tar, "w:") as tout:
            info = tarfile.TarInfo(name=_DPKG_STATUS_PATH)
            info.size = len(merged_bytes)
            info.mode = 0o644
            info.uid = 0
            info.gid = 0
            tout.addfile(info, io.BytesIO(merged_bytes))
            logger.info("Wrote %s (%d bytes)", _DPKG_STATUS_PATH, len(merged_bytes))

            # Create empty .list files for overlay-only packages so dpkg -i does not warn "files list file for package
            # '...' missing". Skip packages that also exist in the base image. Those already have populated .list files.
            overlay_only = set(overlay_stanzas) - set(base_stanzas)
            for pkg_name in sorted(overlay_only):
                stanza = overlay_stanzas[pkg_name]
                list_name = _dpkg_info_name(stanza, pkg_name)
                list_path = _validate_safe_member_name(f"{_DPKG_INFO_DIR}/{list_name}.list", _DPKG_INFO_DIR)
                list_info = tarfile.TarInfo(name=list_path)
                list_info.size = 0
                list_info.mode = 0o644
                list_info.uid = 0
                list_info.gid = 0
                tout.addfile(list_info)
                logger.debug("Created empty .list: %s", list_path)
            logger.info("Created %d empty .list files for overlay-only packages", len(overlay_only))
    except (tarfile.TarError, OSError):
        logger.exception("Failed to write output tar: %s", output_tar)
        sys.exit(1)


if __name__ == "__main__":
    main()
