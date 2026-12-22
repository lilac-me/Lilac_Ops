"""Copy the complete native profiler output and verify every archived file."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import shutil
import subprocess
import tarfile

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--request", type=Path, required=True,
                    help="Merlin execute-script request for the worker holding the profile")
parser.add_argument("--profile-root", required=True,
                    help="Absolute remote root containing exactly one ASCEND_PROFILER_OUTPUT")
parser.add_argument("--rank", type=int, default=0)
parser.add_argument("--output", type=Path, required=True)
parser.add_argument("--work-dir", type=Path, required=True)
args = parser.parse_args()

root = args.work_dir
root.mkdir(parents=True, exist_ok=True)
request = json.loads(args.request.read_text())
timeout = int(os.environ.get("AGENTLOOP_EXPORT_TIMEOUT_SECONDS", "2400"))
if timeout <= 0:
    parser.error("AGENTLOOP_EXPORT_TIMEOUT_SECONDS must be positive")
request.update(backend="ssh", exec_timeout_seconds=timeout)
cli = ["merlin-cli", "--control-plane", "cn", "job-v2", "runs", "execute-script", "--json"]
database = f"ascend_pytorch_profiler_{args.rank}.db"
locate = f"""set -eu
set -o pipefail
db=$(find {shlex.quote(args.profile_root)} -name {shlex.quote(database)} -print)
test -s "$db"
cd "$(dirname "$(dirname "$db")")"
"""
request["exec"] = locate + 'find ASCEND_PROFILER_OUTPUT -type f -exec sha256sum {} +'
expected = {}
for line in subprocess.check_output(cli + [json.dumps(request)], text=True).splitlines():
    digest, name = line.split(maxsplit=1)
    assert len(digest) == 64 and name.startswith("ASCEND_PROFILER_OUTPUT/"), line
    expected[name] = digest
required = {database, "kernel_details.csv", "step_trace_time.csv", "trace_view.json"}
assert {f"ASCEND_PROFILER_OUTPUT/{name}" for name in required} <= expected.keys()
(root / "sha256.json").write_text(json.dumps(expected, indent=2))

request["exec"] = locate + 'tar cf - ASCEND_PROFILER_OUTPUT | gzip -1'
destination = args.output
destination.parent.mkdir(parents=True, exist_ok=True)
temp = root / (destination.name + ".partial")
with temp.open("wb") as archive:
    subprocess.run(cli + [json.dumps(request)], stdout=archive, check=True)

verified = set()
with tarfile.open(temp, "r|gz") as archive:
    for entry in archive:
        if entry.isdir():
            continue
        assert entry.isfile() and entry.name in expected and entry.name not in verified, entry.name
        name = PurePosixPath(entry.name).name
        digest = hashlib.sha256()
        with archive.extractfile(entry) as source:
            if name in {database, "step_trace_time.csv", "communication.json"}:
                with (root / name).open("wb") as local:
                    for block in iter(lambda: source.read(2**20), b""):
                        digest.update(block)
                        local.write(block)
            else:
                for block in iter(lambda: source.read(2**20), b""):
                    digest.update(block)
        if digest.hexdigest() != expected[entry.name]:
            raise RuntimeError(f"Checksum mismatch for {entry.name}")
        verified.add(entry.name)
assert verified == set(expected), set(expected) - verified
shutil.move(str(temp), str(destination))
print(f"Verified {len(verified)} files in {destination}")
