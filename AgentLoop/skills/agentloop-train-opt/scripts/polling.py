"""Reconcile a live adapter request in the foreground, even after a restart."""
import json
import time
from training_gate import require


def await_result(adapter, request, progress, write):
    state = json.loads(progress.read_text()) if progress.exists() else adapter(request)
    while isinstance(state, dict) and state.get("status") in ("queued", "running", "pending"):
        handle = state.get("handle")
        delay = state.get("poll_after_s", 60)
        require(isinstance(handle, str) and handle.strip() and type(delay) is int and 1 <= delay <= 600,
                "async request requires stable handle and poll_after_s in [1,600]")
        require(state.get("request_id", request["id"]) == request["id"], "stale adapter progress")
        # Only opaque public job identifiers belong here. Never resubmit on resume.
        write(progress, dict(status=state["status"], handle=handle,
                             request_id=request["id"], poll_after_s=delay))
        time.sleep(delay)
        state = adapter(dict(request, action="poll", pending_action=request["action"], handle=handle))
        require(isinstance(state, dict) and state.get("handle", handle) == handle,
                "poll returned a different job handle")
    require(isinstance(state, dict), "adapter must return an object")
    return state
