"""The only model messages accepted from a skill or inspection worker."""

from __future__ import annotations

from dual_flexiv_control.sandbox import receive, send
from dual_flexiv_control.sandbox import respond_model as respond


def host_query(streams, sides):
    """Bind routing to the host's selected rings. Workers never name an endpoint."""
    from dual_flexiv_control.interfaces.flexiv.studio_service import model_router

    def live(side, request):
        from dual_flexiv_control.interfaces.flexiv.model_service import query_model

        return query_model(streams.info(f"{side}/q").shm_name, request)

    return model_router(sides, live)


def worker_query(sock, lock):
    """Share the worker's RPC lock with perception, decisions and heartbeats."""
    def query(side, request):
        with lock:
            send(sock, {"type": "model", "side": side, "request": request})
            reply = receive(sock, timeout=2, max_frame=16 << 10)
        if "model_error" in reply:
            raise RuntimeError(reply["model_error"])
        return reply["model"]

    return query
