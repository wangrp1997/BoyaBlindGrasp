"""Isolate one native CoACD call so an asset failure cannot kill the evaluation pool."""

import argparse
import json
from pathlib import Path

from scripts.prepare_collision_decomposition import decompose


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--object-id", required=True)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tool-path", type=Path, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    entry = next(r for r in manifest["objects"] if r["id"] == args.object_id)
    decompose((entry, args.source_root, args.output, args.tool_path, args.threshold))


if __name__ == "__main__":
    main()
