"""Capacity comes before kernel choice. Only the adapter knows legal parallel layouts."""
from training_gate import require


def assess(call, config, failures, trials, remaining, policy, record=None, queue=None):
    recovering = record is None
    context = {}
    if not recovering:
        context = dict(profile=record["run_tag"], mesh=record.get("mesh", record.get("mesh_sp")),
                       hbm_max_mib=record["hbm_max_mib"],
                       headroom_mib=policy["hbm_limit_mib"] - record["hbm_max_mib"],
                       reserved_bytes=record["max_peak_reserved_bytes"],
                       domains=queue["domains"])
    choice = call("layout", mode="recover" if recovering else "review", config=config,
                  failures=failures, trials=trials, remaining=remaining,
                  hbm_limit_mib=policy["hbm_limit_mib"], **context)
    require(choice.get("memory_evidence") and choice.get("parallel_evidence") and choice.get("reason"),
            "memory and parallel review required")
    if not recovering:
        require(choice.get("profile") == record["run_tag"], "stale layout evidence")
    status = choice.get("status")
    require(status in ("ready", "trial", "blocked"), "invalid layout status")
    if status == "ready":
        require(not recovering, "unsafe configuration cannot be ready")
    if status == "trial":
        require(isinstance(choice.get("config"), dict) and choice["config"] != config
                and choice.get("local_checks") is True, "missing validated layout change")
    return choice
