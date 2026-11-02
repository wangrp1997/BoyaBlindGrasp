"""Hash read-only compiled-model fields and XML with workspace paths normalized.

Run in each workspace's PYTHONPATH, then compare both reports. No dynamics step,
training-state modification, fingerprint rewrite or checkpoint rewrite occurs.
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from boya_blind_grasp.task import ObjectBank

p = argparse.ArgumentParser()
p.add_argument("--run", type=Path, required=True)
p.add_argument("--workspace", type=Path, required=True)
p.add_argument("--output", type=Path, required=True)
a = p.parse_args()
captured = {}


def trace(frame, event, arg):
    if (
        frame.f_code.co_filename.endswith("/boya_blind_grasp/task.py")
        and frame.f_code.co_name == "__init__"
    ):
        if event == "return" and frame.f_locals.get("self").__class__.__name__ == "ObjectBank":
            captured["xml"] = frame.f_locals["xml"]
        return trace
    return None


sys.settrace(trace)
bank = ObjectBank(
    "/mnt/public/datasets/BoyaBlindGrasp",
    json.loads((a.run / "configuration.json").read_text()),
    dataset="ycb",
)
sys.settrace(None)
fields = {}
for key in dir(bank.model):
    if key.startswith("_"):
        continue
    try:
        value = getattr(bank.model, key)
    except Exception:
        continue
    if isinstance(value, np.ndarray):
        fields[key] = {
            "shape": list(value.shape),
            "dtype": str(value.dtype),
            "sha256": hashlib.sha256(value.tobytes()).hexdigest(),
        }
    elif isinstance(value, (int, float, bool, np.integer, np.floating)):
        fields[key] = {"scalar": value.item() if hasattr(value, "item") else value}
    elif isinstance(value, bytes):
        fields[key] = {"bytes": len(value), "sha256": hashlib.sha256(value).hexdigest()}
options = {}
for key in dir(bank.model.opt):
    if key.startswith("_"):
        continue
    value = getattr(bank.model.opt, key)
    if isinstance(value, np.ndarray):
        options[key] = value.tolist()
    elif isinstance(value, (int, float, bool, np.integer, np.floating)):
        options[key] = value.item() if hasattr(value, "item") else value
xml = captured["xml"]
normalized = xml.replace(str(a.workspace), "__WORKSPACE__")
report = {
    "workspace": str(a.workspace),
    "asset_fingerprint": bank.fingerprint,
    "xml_sha256": hashlib.sha256(xml.encode()).hexdigest(),
    "workspace_normalized_xml_sha256": hashlib.sha256(normalized.encode()).hexdigest(),
    "fields": fields,
    "options": options,
}
a.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
print(
    json.dumps(
        {
            "workspace": str(a.workspace),
            "fields": len(fields),
            "normalized_xml_sha256": report["workspace_normalized_xml_sha256"],
        }
    )
)
