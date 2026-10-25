"""Bind existing read-only robot assets for an isolated CanonDex scene."""

import argparse
import base64
import hashlib
import json
import urllib.request
from pathlib import Path

COMMIT = "6662e15f32c23c12ece57d0050aee9a716e4fc41"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    repo = Path(__file__).resolve().parents[1]
    description = args.output / "ur_description"
    rows = []
    for family, links in [
        ("ur10e", ["base", "shoulder", "wrist1", "wrist2", "wrist3"]),
        ("ur16e", ["upperarm", "forearm"]),
    ]:
        for link in links:
            for kind, suffix in [("visual", "dae"), ("collision", "stl")]:
                relative = Path("meshes") / family / kind / f"{link}.{suffix}"
                target = description / relative
                target.parent.mkdir(parents=True, exist_ok=True)
                source = (
                    repo / "assets/sources/ur_visual" / f"{family}_{link}.dae"
                    if kind == "visual"
                    else repo / "assets/meshes/ur" / f"{family}_{link}.stl"
                )
                if source.is_file():
                    target.symlink_to(source)
                    origin = str(source)
                else:
                    origin = (
                        "https://api.github.com/repos/UniversalRobots/"
                        "Universal_Robots_ROS2_Description/contents/"
                        f"{relative}?ref={COMMIT}"
                    )
                    request = urllib.request.Request(
                        origin, headers={"User-Agent": "BoyaBlindGrasp-asset-check"}
                    )
                    with urllib.request.urlopen(request, timeout=20) as stream:
                        item = json.load(stream)
                    content = base64.b64decode(item["content"])
                    blob = b"blob " + str(len(content)).encode() + b"\0" + content
                    if hashlib.sha1(blob).hexdigest() != item["sha"]:
                        raise ValueError("Official Git blob hash mismatch")
                    target.write_bytes(content)
                rows.append(
                    {
                        "path": str(target),
                        "source": origin,
                        "sha256": hashlib.sha256(target.read_bytes()).hexdigest(),
                    }
                )
    (description / "package.xml").write_text(
        '<package format="3"><name>ur_description</name></package>\n'
    )
    reference = args.output / "reference"
    for relative, source in [
        (
            "ur_by_description/urdf/ur_by.urdf.xacro",
            repo / "assets/sources/canondex_ur_by.urdf.xacro",
        ),
        ("ur_by_moveit_config/config/ur_with_dexhand.srdf", repo / "assets/sources/arm_home.srdf"),
    ]:
        path = reference / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.symlink_to(source)
        rows.append(
            {
                "path": str(path),
                "source": str(source),
                "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
            }
        )
    (args.output / "manifest.json").write_text(
        json.dumps(
            {
                "official_ur_commit": COMMIT,
                "files": rows,
                "package_xml": "Minimal local package-name marker; no geometry or runtime code",
            },
            indent=2,
        )
        + "\n"
    )
    print(
        json.dumps(
            {
                "description_root": str(description.resolve()),
                "reference_root": str(reference.resolve()),
                "files": len(rows),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
