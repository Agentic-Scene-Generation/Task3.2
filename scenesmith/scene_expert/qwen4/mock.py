"""CPU-only substitute for owned_service. Use the real gateway and SDK hooks."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import httpx

from .service import gateway


@contextmanager
def mock_service(
    handler: Callable[[httpx.Request], httpx.Response],
) -> Iterator[tuple[httpx.Client, Callable[[], None]]]:
    """Inject only the downstream transport. No server identity or live fallback."""
    with httpx.Client(
        base_url="http://127.0.0.1:1",
        transport=httpx.MockTransport(handler),
        trust_env=False,
    ) as client:
        yield client, lambda: None


@contextmanager
def mock_gateway(
    output: Path,
    case_id: str,
    session: dict,
    handler: Callable[[httpx.Request], httpx.Response],
) -> Iterator[str]:
    """Expose a loopback SDK URL with offline-only evidence."""
    with (
        mock_service(handler) as (client, verify),
        gateway(output, case_id, session, client, verify) as endpoint,
    ):
        yield endpoint
