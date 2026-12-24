"""Advisory history, partitioned by model, device, software and workload."""
import hashlib
import json
from pathlib import Path

from serial_acceptance import atomic, load, require


def partition(settings):
    context = settings["context"]
    for key in ("model", "topology", "software", "workload"):
        require(isinstance(context.get(key), str) and context[key].strip(), "missing " + key)
    digest = hashlib.sha256(json.dumps(context, sort_keys=True).encode()).hexdigest()
    folder = Path(settings["experience_dir"])
    require(folder.is_absolute(), "absolute experience_dir required")
    return folder / digest


def recent(settings, limit=100):
    files = sorted(partition(settings).glob("*.json"), key=lambda p: p.stat().st_mtime_ns)
    return [load(path) for path in files[-limit:]]


def remember(settings, feedback):
    for row in feedback:
        if "acceptance_id" in row:
            # No commands, credentials, local paths or reusable verification receipts.
            keys = ("target", "domain", "decision", "reason", "action", "gain", "acceptance_id")
            atomic(partition(settings) / (row["acceptance_id"] + ".json"),
                   {k: row[k] for k in keys})
