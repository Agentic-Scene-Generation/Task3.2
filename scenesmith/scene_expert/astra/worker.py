"""Explicit child-worker propagation. No import of Agents on default runs."""

from __future__ import annotations

import asyncio
import inspect
import os
from functools import wraps
from pathlib import Path
from typing import Callable

from .provider import PrefixCaptured, Runtime
from .responses_wire import Ledger, digest, parse, require


def astra_worker(fn: Callable) -> Callable:
    """Start a fresh SDK session once per approved scene/floor worker."""

    @wraps(fn)
    def invoke(*args, **kwargs):
        run = os.getenv("SCENERSI_B_WORKER")
        if not run:
            return fn(*args, **kwargs)
        argsmap = inspect.signature(fn).bind(*args, **kwargs).arguments
        scope = argsmap["cfg_dict"]["_astra"]
        require(
            scope["run"] == run and digest(scope) == os.environ["SCENERSI_B_SCOPE"],
            "unsigned child scope",
        )
        path = Path(scope["dir"]).resolve(strict=True)
        if "campaign" in scope:
            from .prefix_native import worker_ledger

            ledger = worker_ledger(scope)
        else:
            ledger = Ledger(path / "wire.db", scope["limits"])
        worker = fn.__name__
        with ledger.transaction() as db:
            require(
                not any(r.get("worker") == worker for r in ledger.records(db)),
                "restart forbidden",
            )
            ledger.log(db, "start", worker=worker)
        runtime = Runtime(ledger, run, scope["arm"], slot=scope.get("slot", ""))
        runtime.scope = scope
        if "campaign" in scope:
            from .prefix_native import configure

            configure(runtime, scope, worker)
        with runtime.bind(os.environ["SCENERSI_B_ASTRA_KEY"]):
            try:
                return fn(*args, **kwargs)
            except PrefixCaptured:
                from .prefix_native import acknowledge_prefix

                acknowledge_prefix(runtime)
                return None
            finally:
                asyncio.run(runtime.aio.close())

    return invoke
