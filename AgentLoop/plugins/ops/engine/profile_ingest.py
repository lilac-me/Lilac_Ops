"""Turn scheduler-joined rank exports into scoped V4 opportunities."""
from pathlib import Path
import subprocess
import sys

from serial_acceptance import check_evidence, immutable, load, require


def ingest(data, options, folder, timeout):
    """Always analyze a new export. Only selected routes may start a Worker."""
    allowed = options.get("kernel_targets", [])
    require(isinstance(allowed, list), "kernel_targets must be an explicit list")
    routes = data.setdefault("routes", [])
    for i, source in enumerate(data.get("profiles", [])):
        index = check_evidence(source["scheduler"])
        require(index.get("kernel_details_sha256"), "missing scheduler/kernel binding")
        out = folder / f"analysis-{i}"
        args = [sys.executable, str(Path(__file__).resolve().with_name("infer_profile_analyze.py")),
                "--profile", source["profile"], "--rank", str(source["rank"]),
                "--model-root", options["model_root"], "--phase", "auto",
                "--phase-evidence", source["scheduler"]["path"], "--out", str(out)]
        if "source_map" in options:
            check_evidence(options["source_map"])
            args.extend(["--source-map", options["source_map"]["path"]])
        with (folder / f"analysis-{i}.log").open("wb") as log:
            subprocess.run(args, check=True, timeout=timeout, stdout=log, stderr=subprocess.STDOUT)
        check_evidence(source["scheduler"])
        for phase in load(out / "phase_steps.json"):
            route_file = out / phase / "operator_routes.json"
            if not route_file.exists():
                continue
            for route in load(route_file):
                target = f'{phase}.{route["name"]}'
                signal = data["signals"].setdefault(target, {})
                signal.setdefault("ranks", []).append(dict(rank=source["rank"],
                                  kernel_ratio=route.get("mean_op_ratio"), routes=str(route_file)))
                if "request" in route and (target in allowed or "*" in allowed):
                    routes.append(immutable(route["request"]))
    return data
