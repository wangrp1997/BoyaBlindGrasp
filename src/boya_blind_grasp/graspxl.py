"""Extract a fixed, audited GraspXL object evaluation list from the official archive."""

import argparse
import json
import shutil
import zipfile
from pathlib import Path, PurePosixPath

import numpy as np

from .datasets import sha256

ARCHIVE_SHA256 = "d4f2948df64455d6e8eb4ebb71cd3940287e802f9aca937114a2683261d0e0bf"


def prepare_objects(data_root, count=3028, seed=0, group="all"):
    root = Path(data_root).resolve() / "graspxl"
    archive_path = root / "archives/object_dataset.zip"
    download = json.loads((root / "download_manifest.json").read_text())
    record = next(item for item in download["files"] if item["filename"] == archive_path.name)
    if (
        record["verified_sha256"] != ARCHIVE_SHA256
        or record["verified_bytes"] != archive_path.stat().st_size
    ):
        raise ValueError(
            "GraspXL archive does not match its independently verified official checksum"
        )
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        existing = json.loads(manifest_path.read_text())
        if existing["selection"] != {"count": count, "seed": seed, "group": group}:
            raise FileExistsError("Existing evaluation selection differs; use a separate data root")
        for item in existing["objects"]:
            if sha256(root / item["mesh"]) != item["mesh_sha256"]:
                raise ValueError(f"Extracted GraspXL asset changed: {item['id']}")
        return existing
    with zipfile.ZipFile(archive_path) as archive:
        # Every choice is made before extraction; failed imports must never silently
        # be replaced with easier objects when reporting a benchmark.
        entries = []
        for item in archive.infolist():
            path = PurePosixPath(item.filename)
            if (
                len(path.parts) == 4
                and path.parts[0] == "object_dataset"
                and path.parts[1] in ("small", "medium", "large")
                and path.suffix == ".obj"
                and (group == "all" or path.parts[1] == group)
            ):
                entries.append(item.filename)
        entries.sort()
        if not 0 < count <= len(entries):
            raise ValueError(f"Requested {count} objects, available {len(entries)}")
        generator = np.random.default_rng(seed)
        selected = sorted(generator.choice(len(entries), count, replace=False).tolist())
        objects = []
        for index in selected:
            name = entries[index]
            parts = PurePosixPath(name).parts
            object_id = parts[1] + "_" + parts[2]
            path = root / "models" / parts[1] / parts[2] / parts[3]
            path.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(name) as source, path.open("wb") as output:
                # ZipFile validates the entry's CRC while reading to EOF.
                shutil.copyfileobj(source, output)
            objects.append(
                {
                    "id": object_id,
                    "source_object_id": parts[2],
                    "size_group": parts[1],
                    "mesh": str(path.relative_to(root)),
                    "mesh_sha256": sha256(path),
                    "files_sha256": {},
                    "archive_member": name,
                    "status": "verified_mesh_not_yet_physics_validated",
                }
            )
    result = {
        "dataset": "GraspXL processed object meshes",
        "license": "CC-BY-NC-4.0",
        "source": "https://huggingface.co/datasets/ethHuiZhang/GraspXL",
        "archive_sha256": ARCHIVE_SHA256,
        "selection": {"count": count, "seed": seed, "group": group},
        "available_mesh_instances": len(entries),
        "paper_evaluation_split": "unpublished; this deterministic list is a reconstruction",
        "sampling": "without replacement over published (size group, object ID) instances",
        "objects": objects,
    }
    manifest_path.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--count", type=int, default=3028)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--group", choices=("all", "small", "medium", "large"), default="all")
    args = parser.parse_args()
    result = prepare_objects(args.data_root, args.count, args.seed, args.group)
    print(json.dumps({key: value for key, value in result.items() if key != "objects"}, indent=2))


if __name__ == "__main__":
    main()
