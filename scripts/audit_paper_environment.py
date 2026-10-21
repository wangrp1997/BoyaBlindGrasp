#!/usr/bin/env python3
"""Audit the official self-contained Viser replay, without inferring physics."""

import argparse
import base64
import hashlib
import json
import re
import struct
from pathlib import Path

import msgpack
import zstandard

SOURCE = "https://blindgraspreflex.github.io/assets/viser/apple.html"


def audit(path):
    html = path.read_bytes()
    match = re.search(rb'window\.__VISER_EMBED_DATA__="([^"]+)"', html)
    if match is None:
        raise ValueError("No embedded Viser recording found")
    recording = base64.b64decode(match.group(1), validate=True)
    size = struct.unpack_from("<Q", recording)[0]
    raw = zstandard.ZstdDecompressor().decompress(recording[8:], max_output_size=size)
    if len(raw) != size:
        raise ValueError("Recording size mismatch")
    metadata_size = struct.unpack_from("<Q", raw)[0]
    metadata = msgpack.unpackb(raw[8 : 8 + metadata_size], raw=False, strict_map_key=False)
    # Viser 1.0.30 aligns every external binary buffer to eight bytes.
    offset = 8 + metadata_size
    for length in metadata["binaryBufferLengths"]:
        offset = (offset + 7) // 8 * 8 + length
    if offset != len(raw):
        raise ValueError("Unexpected Viser binary buffer layout")
    messages = metadata["messages"]
    initial = [m for time, m in messages if time == 0]
    grids = []
    for message in initial:
        if message["type"] != "GridMessage":
            continue
        name = message["name"]
        transforms = [
            m
            for m in initial
            if m.get("name") == name
            and m["type"] in ("SetPositionMessage", "SetOrientationMessage")
        ]
        grids.append({"name": name, "props": message["props"], "transforms": transforms})
    return {
        "source_url": SOURCE,
        "checked_date": "2026-10-21",
        "source_html_sha256": hashlib.sha256(html).hexdigest(),
        "embedded_recording_sha256": hashlib.sha256(recording).hexdigest(),
        "viser_version": metadata["viserVersion"],
        "duration_seconds": metadata["durationSeconds"],
        "recording_keys": sorted(metadata),
        "message_types": sorted({m["type"] for _, m in messages}),
        "mesh_count": sum(m["type"] == "MeshMessage" for m in initial),
        "mesh_names": [m["name"] for m in initial if m["type"] == "MeshMessage"],
        "display_grids": grids,
        "status": "Official visual replay; not an original MuJoCo environment release",
        "website_code_status": "Code (Coming Soon)",
        "unavailable_from_replay": [
            "MuJoCo MJCF and table collision geometry/type",
            "Table contact parameters, friction and solver settings",
            "Training spawn distribution, object masses/scales and dataset split",
            "Domain-randomization distributions and full training configuration",
        ],
        "interpretation": "Grid dimensions and pose are display data, not table physics",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--html", type=Path, default=Path("references/paper/apple.html"))
    parser.add_argument(
        "--output", type=Path, default=Path("references/paper/environment_audit.json")
    )
    args = parser.parse_args()
    result = audit(args.html)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(
        json.dumps(
            {k: result[k] for k in ("source_url", "viser_version", "mesh_count", "status")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
