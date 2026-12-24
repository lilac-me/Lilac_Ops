"""Conservative deployment selection for isolated inference replicas."""
from serial_acceptance import require


def strategy(task, supported):
    """The site opts into fast paths. Unknown or topology changes restart."""
    kind = task.get("change", "unknown")
    require(kind in ("unknown", "topology", "layout", "graph", "code", "runtime"),
            "unknown deployment change")
    if kind in ("topology", "layout", "unknown") or task["domain"] in ("parallel", "pd", "pd_disaggregation"):
        return "restart"
    if kind == "graph" or task["domain"] == "graph":
        return "recapture" if "recapture" in supported else "restart"
    if not task["changes_execution_shape"] and "hot" in supported:
        return "hot"
    return "restart"
