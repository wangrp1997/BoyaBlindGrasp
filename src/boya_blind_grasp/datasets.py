"""Auditable public object assets; training data never lives in the source tree."""

import argparse
import hashlib
import json
import shutil
import tarfile
import time
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime
from html.parser import HTMLParser
from pathlib import Path
from urllib.request import Request, urlopen

YCB_BASE = "https://ycb-benchmarks.s3.amazonaws.com/"


def fetch(url, headers=None):
    request = Request(
        url, headers={"User-Agent": "BoyaBlindGrasp/0.1 asset audit", **(headers or {})}
    )
    return urlopen(request, timeout=45)  # noqa: S310


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class _Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == "a":
            self.links.extend(value for key, value in attrs if key == "href" and value)


def ycb_catalog():
    """Use links actually published by YCB, including explicit missing-model gaps."""
    with fetch(YCB_BASE + "index.html") as response:
        parser = _Links()
        parser.feed(response.read().decode())
    with fetch(YCB_BASE + "?list-type=2&prefix=data/google/") as response:
        listing = ET.fromstring(response.read())
    ns = {"s": "http://s3.amazonaws.com/doc/2006-03-01/"}
    if listing.findtext("s:IsTruncated", namespaces=ns) != "false":
        raise RuntimeError("YCB listing is truncated; refusing an incomplete catalog")
    files = {}
    for element in listing.findall("s:Contents", ns):
        key = element.findtext("s:Key", namespaces=ns)
        files[key] = {
            "bytes": int(element.findtext("s:Size", namespaces=ns)),
            "etag": element.findtext("s:ETag", namespaces=ns).strip('"'),
            "last_modified": element.findtext("s:LastModified", namespaces=ns),
        }
    objects = []
    for key in sorted(set(parser.links)):
        if key.endswith("_google_16k.tgz"):
            if key not in files:
                raise RuntimeError(f"Published archive absent from S3 listing: {key}")
            objects.append(
                {
                    "id": Path(key).name.removesuffix("_google_16k.tgz"),
                    "url": YCB_BASE + key,
                    **files[key],
                }
            )
    if not objects:
        raise RuntimeError("No YCB Google 16k objects found")
    return {
        "dataset": "YCB Google 16k",
        "source": YCB_BASE + "index.html",
        "license": "CC-BY-4.0",
        "retrieved_utc": datetime.now(UTC).isoformat(),
        "paper_evaluation_split": "unknown; public models do not identify the paper's 78 instances",
        "upstream_checksum": "S3 ETag; multipart ETags are not file MD5 or SHA-256",
        "objects": objects,
    }


def download_ycb(root, catalog, jobs=4):
    root = Path(root).resolve() / "ycb"
    archives, models = root / "archives", root / "models"
    archives.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    previous = {}
    if manifest_path.exists():
        previous = {
            entry["id"]: entry for entry in json.loads(manifest_path.read_text())["objects"]
        }

    def prepare(entry):
        entry = entry.copy()
        archive = archives / Path(entry["url"]).name
        old = previous.get(entry["id"], {})
        verified = archive.exists() and old.get("sha256") == sha256(archive)
        if archive.exists() and not verified and "-" not in entry["etag"]:
            with archive.open("rb") as stream:
                verified = hashlib.file_digest(stream, "md5").hexdigest() == entry["etag"]
        if not verified:
            if archive.exists():
                raise FileExistsError(f"Unverified existing archive, refusing overwrite: {archive}")
            partial = archive.with_suffix(archive.suffix + ".part")
            for attempt in range(3):
                try:
                    with fetch(entry["url"]) as response, partial.open("wb") as output:
                        etag = response.headers.get("ETag", "").strip('"')
                        if etag and etag != entry["etag"]:
                            raise RuntimeError("YCB asset changed after catalog creation")
                        shutil.copyfileobj(response, output, length=1024 * 1024)
                    if partial.stat().st_size != entry["bytes"]:
                        raise RuntimeError("Incomplete YCB archive")
                    partial.replace(archive)
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1 + attempt)
        entry["sha256"] = sha256(archive)
        # data_filter rejects absolute paths, escapes, device nodes and unsafe links.
        with tarfile.open(archive) as tar:
            members = tar.getmembers()
            if not members:
                entry.update(mesh=None, status="upstream_empty_archive")
                return entry
            if any(Path(member.name).parts[0] not in (entry["id"], ".") for member in members):
                raise ValueError(f"Unexpected archive layout: {entry['id']}")
            tar.extractall(models, filter="data")
        mesh = models / entry["id"] / "google_16k" / "textured.obj"
        if not mesh.is_file():
            raise FileNotFoundError(mesh)
        entry["mesh"] = str(mesh.relative_to(root))
        entry["status"] = "verified_mesh"
        entry["mesh_sha256"] = sha256(mesh)
        entry["files_sha256"] = {
            str(path.relative_to(root)): sha256(path)
            for path in sorted(mesh.parent.iterdir())
            if path.is_file()
        }
        return entry

    completed = []
    failures = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = {pool.submit(prepare, entry): entry for entry in catalog["objects"]}
        for future in as_completed(futures):
            try:
                entry = future.result()
                completed.append(entry)
                print(f"[{len(completed)}/{len(futures)}] verified {entry['id']}", flush=True)
            except Exception as error:
                failures.append({"id": futures[future]["id"], "error": str(error)})
            manifest = {
                **catalog,
                "objects": sorted(completed, key=lambda e: e["id"]),
                "failures": failures,
            }
            temporary = manifest_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(manifest, indent=2) + "\n")
            temporary.replace(manifest_path)
    if failures:
        raise RuntimeError(f"YCB downloads failed: {failures}")
    return manifest


def download_archives(root, catalog):
    """Resume large official archives and verify against independently recorded hashes."""
    root = Path(root).resolve() / catalog["directory"]
    destination = root / "archives"
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    for source in catalog["files"]:
        entry = source.copy()
        filename = entry["filename"]
        if Path(filename).name != filename:
            raise ValueError("Archive filename must be a basename")
        path = destination / filename
        partial = path.with_suffix(path.suffix + ".part")
        expected_size, expected_hash = entry.get("bytes"), entry.get("sha256")
        if path.exists():
            if not expected_hash or sha256(path) != expected_hash:
                raise FileExistsError(f"Refusing to overwrite unverified archive: {path}")
        else:
            for attempt in range(3):
                try:
                    offset = partial.stat().st_size if partial.exists() else 0
                    if expected_size is not None and offset == expected_size:
                        break
                    url = entry.get("download_url", entry["url"])
                    with fetch(url, {"Range": f"bytes={offset}-"} if offset else {}) as response:
                        if response.headers.get_content_type() == "text/html":
                            raise RuntimeError(
                                "Download returned an HTML page, not the public archive"
                            )
                        resumed = response.status == 206 and offset > 0
                        if resumed:
                            start = response.headers.get("Content-Range", "")
                            if not start.startswith(f"bytes {offset}-"):
                                raise RuntimeError("Incorrect range response")
                        else:
                            offset = 0
                        printed = offset
                        with partial.open("ab" if resumed else "wb") as output:
                            while chunk := response.read(4 * 1024 * 1024):
                                output.write(chunk)
                                offset += len(chunk)
                                if expected_size is not None and offset > expected_size:
                                    raise RuntimeError("Archive exceeds recorded size")
                                if offset - printed >= 256 * 1024 * 1024:
                                    print(f"{filename}: {offset / 2**30:.2f} GiB", flush=True)
                                    printed = offset
                    if expected_size is not None and offset != expected_size:
                        raise RuntimeError(
                            "Incomplete archive; partial file retained for resumption"
                        )
                    break
                except Exception:
                    if attempt == 2:
                        raise
                    time.sleep(1 + attempt)
            actual = sha256(partial)
            if expected_hash and actual != expected_hash:
                raise RuntimeError(f"SHA-256 mismatch; partial retained: {partial}")
            partial.replace(path)
            entry["sha256"] = actual
        entry["verified_bytes"] = path.stat().st_size
        entry["verified_sha256"] = sha256(path)
        records.append(entry)
        print(f"Verified {path.name}: {entry['verified_sha256']}", flush=True)
        result = {**catalog, "files": records, "verified_utc": datetime.now(UTC).isoformat()}
        (root / "download_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--dataset", choices=("ycb", "archive"), default="ycb")
    parser.add_argument("--catalog", type=Path, required=True)
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--jobs", type=int, default=4)
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.catalog.exists():
        catalog = json.loads(args.catalog.read_text())
    else:
        if args.dataset != "ycb":
            parser.error("Archive downloads require an existing source/checksum catalog")
        catalog = ycb_catalog()
        args.catalog.parent.mkdir(parents=True, exist_ok=True)
        args.catalog.write_text(json.dumps(catalog, indent=2) + "\n")
    if args.dataset == "archive":
        print(json.dumps(catalog, indent=2), flush=True)
        if not args.plan_only:
            download_archives(args.root, catalog)
        return
    print(
        json.dumps(
            {
                "objects": len(catalog["objects"]),
                "download_bytes": sum(e["bytes"] for e in catalog["objects"]),
                "destination": str(args.root / "ycb"),
            },
            indent=2,
        ),
        flush=True,
    )
    if not args.plan_only:
        download_ycb(args.root, catalog, args.jobs)


if __name__ == "__main__":
    main()
