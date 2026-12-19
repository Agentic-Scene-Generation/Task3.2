"""Start one owned llama-server, observe its actual model reads, and gate each request."""

from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from uuid import uuid4

import httpx

from .contract import (
    ALIAS,
    ARGS,
    CUDA,
    ROOT,
    SERVER,
    SERVER_SHA,
    bundle,
    check_files,
    check_request,
    check_service,
    file_sha,
    require,
    sha,
    stamp,
)


def record(path: Path, value: dict) -> None:
    """Create a private, single-use receipt without reordering tool schemas."""
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, allow_nan=False)


def first_fault(raw: bytes) -> str:
    """Expose only a fixed classification, never server text, prompts or image bytes."""
    for line in raw.lower().splitlines():
        for phrase, label in (
            (b"unknown pre-tokenizer", "unsupported_pre_tokenizer"),
            (b"conflicting thinking settings", "thinking_conflict"),
            (b"out of memory", "memory_exhausted"),
            (b"invalid type for", "template_argument_type"),
            (b"error while loading shared libraries", "library_load"),
        ):
            if phrase in line:
                return label
    return "unclassified"


def environment() -> dict:
    """Remove inherited model, transport, credentials and loader overrides."""
    env = {
        k: v
        for k, v in os.environ.items()
        if k
        in {
            "PATH",
            "HOME",
            "LANG",
            "LC_ALL",
            "CUDA_VISIBLE_DEVICES",
            "NVIDIA_VISIBLE_DEVICES",
            "NVIDIA_DRIVER_CAPABILITIES",
            "TMPDIR",
            "LD_LIBRARY_PATH",
        }
    }
    env["LD_LIBRARY_PATH"] = os.pathsep.join([str(SERVER.parent), str(CUDA)])
    env.update(
        PYTHONNOUSERSITE="1",
        PYTHONDONTWRITEBYTECODE="1",
        NO_PROXY="127.0.0.1,localhost",
        OPENAI_AGENTS_DISABLE_TRACING="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    return env


def dependencies() -> dict[Path, tuple]:
    """Reject a binary, CUDA dependency or library set outside this profile."""
    from .contract import profile

    profile()
    require(file_sha(SERVER) == SERVER_SHA, "unreviewed llama-server")
    expected = json.loads(Path(__file__).with_name("runtime.json").read_bytes())[
        "dependencies"
    ]
    text = subprocess.check_output(["ldd", str(SERVER)], env=environment(), text=True)
    paths = {
        n: Path(p).resolve()
        for n, p in re.findall(r"^\s*(\S+) => (/\S+)", text, re.MULTILINE)
    }
    require(
        "not found" not in text and set(paths) == set(expected),
        "runtime dependencies changed",
    )
    stamps = {p: stamp(p) for p in [SERVER, *paths.values()]}
    for name, path in paths.items():
        require(file_sha(path) == expected[name], f"unreviewed runtime library {name}")
    return stamps


def _observe(pid: int, expected: set[Path]) -> set[Path]:
    # The projector and GPU-offloaded tensors may be closed before /health succeeds.
    folder = Path("/proc") / str(pid)
    current = set()
    for fd in (folder / "fd").iterdir():
        try:
            path = Path(os.readlink(fd))
            if path in expected and fd.samefile(path):
                current.add(path)
        except FileNotFoundError:
            continue
    for line in (folder / "maps").read_text().splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6 and fields[5].startswith("/"):
            path = Path(fields[5])
            if path in expected and path.stat().st_ino == int(fields[4]):
                current.add(path)
    return current


def _json(client: httpx.Client, route: str):
    response = client.get(route, timeout=8)
    response.raise_for_status()
    return response.json()


def service_command(spec: dict, port: int, seed: int | None = None) -> list[str]:
    """The launch and the offline reader must agree on the exact Q8 invocation."""
    return [
        str(SERVER),
        "-m",
        str(ROOT / spec["entry"]),
        "--mmproj",
        str(ROOT / spec["parts"][-1]["name"]),
        "--alias",
        ALIAS,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        *ARGS,
        *([] if seed is None else ["--seed", str(seed)]),
    ]


def validate_receipt(
    receipt: dict, session: dict, port: int, *, seed: int | None = None
) -> None:
    """Check the sealed observations of the owned process without restarting it."""
    spec = bundle()
    stamps = receipt["stamps"]
    parts = {str(ROOT / p["name"]): p["size"] for p in spec["parts"]}
    require(
        receipt["identity"] == session
        and type(receipt["pid"]) is int
        and receipt["pid"] > 0
        and receipt["created"] > 0
        and receipt["cold_seconds"] >= 0
        and receipt["argv"] == service_command(spec, port, seed)
        and str(SERVER) in stamps
        and all(
            len(stamps[path]) == 5 and stamps[path][2] == size
            for path, size in parts.items()
        )
        and (set(parts) - {str(ROOT / spec["entry"])}) <= set(receipt["observed"])
        and not receipt.get("fixture"),
        "incomplete or foreign Q8 service receipt",
    )


@contextmanager
def owned_service(
    log: Path, port: int, session: dict, *, seed: int | None = None
) -> Iterator[tuple[httpx.Client, Callable]]:
    """The process remains bound to the launch, listener, files and live profile."""
    import psutil

    spec = bundle()
    files = check_files(ROOT, spec)
    libraries = dependencies()
    stamps = {**files, **libraries}
    argv = service_command(spec, port, seed)
    started = time.monotonic()
    with (
        (log / "model.log").open("xb") as out,
        httpx.Client(
            base_url=f"http://127.0.0.1:{port}",
            trust_env=False,
            timeout=600,
            follow_redirects=False,
        ) as client,
    ):
        server = subprocess.Popen(
            argv, env=environment(), stdout=out, stderr=subprocess.STDOUT
        )
        try:
            proc = psutil.Process(server.pid)
            birth = proc.create_time()
            seen = set()
            next_poll = started
            while True:
                if server.poll() is not None or time.monotonic() >= started + 600:
                    cause = first_fault((log / "model.log").read_bytes())
                    raise ValueError(
                        f"Q8 load failed exit={server.returncode} cause={cause} runtime={session['runtime_sha256']}"
                    )
                seen.update(_observe(proc.pid, set(stamps)))
                if time.monotonic() >= next_poll:
                    next_poll = time.monotonic() + 1
                    try:
                        if (
                            any(
                                s.status == "LISTEN"
                                and (s.laddr.ip, s.laddr.port) == ("127.0.0.1", port)
                                for s in proc.net_connections(kind="inet")
                            )
                            and client.get("/health", timeout=0.2).status_code == 200
                        ):
                            break
                    except httpx.TransportError:
                        pass
                time.sleep(0.015)
            loaded = set(files) - {ROOT / spec["entry"]}
            require(loaded <= seen, "unobserved tensor shards or projection")

            def verify() -> str | None:
                require(
                    server.poll() is None
                    and proc.is_running()
                    and proc.create_time() == birth
                    and proc.exe() == str(SERVER)
                    and proc.cmdline() == argv,
                    "service replaced",
                )
                listeners = {
                    (s.laddr.ip, s.laddr.port)
                    for s in proc.net_connections(kind="inet")
                    if s.status == "LISTEN"
                }
                require(
                    listeners == {("127.0.0.1", port)}, "unowned or exposed listener"
                )
                require(
                    all(stamp(p) == st for p, st in stamps.items()),
                    "model or runtime changed",
                )
                check_service(
                    _json(client, "/v1/models"),
                    _json(client, "/props"),
                    _json(client, "/lora-adapters"),
                )

                return service_sha

            service_sha = None
            verify()
            record(
                log / "service.json",
                {
                    "identity": session,
                    "pid": server.pid,
                    "created": birth,
                    "argv": argv,
                    "cold_seconds": time.monotonic() - started,
                    "observed": sorted(map(str, seen)),
                    "stamps": {str(k): v for k, v in stamps.items()},
                },
            )
            service_sha = file_sha(log / "service.json")
            yield client, verify
            verify()
        finally:
            if server.poll() is None:
                server.terminate()
                try:
                    server.wait(timeout=25)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()


@contextmanager
def gateway(
    output: Path,
    case: str,
    session: dict,
    client: httpx.Client,
    verify: Callable,
    *,
    port: int = 0,
) -> Iterator[str]:
    """Join the application's pre-dispatch SHA to byte-exact, header-free private evidence."""
    journal = output / "q8_private"
    journal.mkdir(mode=0o700)
    app = output / "application_dispatch" / case
    failed = threading.Event()
    # Sequence at the single serving slot, before forwarding. Never infer order
    # from random SDK request IDs, filesystem order or wall-clock timestamps.
    slot = threading.Lock()
    ordinal = 0

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            nonlocal ordinal
            start = time.monotonic()
            acquired = slot.acquire(blocking=False)
            upstream = None
            response_bytes = b""
            rid = self.headers.get("X-SceneExpert-request-id", "")
            try:
                require(
                    acquired
                    and not failed.is_set()
                    and self.path == "/v1/chat/completions"
                    and re.fullmatch("[a-f0-9]{32}", rid),
                    "unknown request or closed gateway",
                )
                dispatch = json.loads((app / f"{rid}.dispatch.json").read_bytes())
                size = int(self.headers["Content-Length"])
                require(size > 0, "missing body")
                raw = self.rfile.read(size)
                require(
                    dispatch["request_sha256"] == sha(raw)
                    and dispatch["case_id"] == case
                    and dispatch["plan_sha256"] == session["plan_sha256"]
                    and dispatch["request_id"] == rid,
                    "unmatched SDK request",
                )
                stage, role = dispatch["stage"], dispatch["role"]
                require(
                    (case == "calibration") == (role == "calibration"),
                    "cross-phase role",
                )
                body = json.loads(raw)
                check_request(body, stage, role)
                service_sha = verify()
                sequence = ordinal
                ordinal += 1
                with (journal / f"{rid}.request.bin").open("xb") as stream:
                    stream.write(raw)
                result = client.post(
                    self.path, content=raw, headers={"Content-Type": "application/json"}
                )
                upstream = result.status_code
                data = response_bytes = result.content
                with (journal / f"{rid}.response.bin").open("xb") as stream:
                    stream.write(data)
                require(verify() == service_sha, "service changed during request")
                reply = result.json()
                require(
                    result.status_code == 200
                    and reply["model"] == ALIAS
                    and reply["id"]
                    and len(reply["choices"]) == 1
                    and reply["choices"][0]["finish_reason"] in ("stop", "tool_calls"),
                    "failed, truncated or wrong-model response",
                )
                record(
                    journal / f"{rid}.receipt.json",
                    dict(
                        identity=session,
                        ordinal=sequence,
                        service_sha256=service_sha,
                        **dispatch,
                        response_sha256=sha(data),
                        served_model=reply["model"],
                        observation_sha256=sha(raw),
                        response_id=reply["id"],
                        seconds=time.monotonic() - start,
                        usage=reply.get("usage"),
                        timings=reply.get("timings"),
                    ),
                )
                status = 200
            # Close the gateway on any unverified attempt, including a lost PID.
            except Exception as exc:  # noqa: BLE001
                failed.set()
                status = 502
                data = b'{"error":"Q8 contract violation"}'
                record(
                    journal / f"{uuid4().hex}.failure.json",
                    {
                        "failure": type(exc).__name__,
                        "upstream_http": upstream,
                        "gateway_http": status,
                        "cause": first_fault(response_bytes),
                        "runtime_sha256": session["runtime_sha256"],
                        "response_sha256": (
                            sha(response_bytes) if upstream is not None else None
                        ),
                        "elapsed": time.monotonic() - start,
                        "request_id": (
                            rid if re.fullmatch("[a-f0-9]{32}", rid) else None
                        ),
                    },
                )
            finally:
                if acquired:
                    slot.release()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

    require(
        type(port) is int and (port == 0 or 1024 <= port <= 65535),
        "invalid gateway port",
    )
    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as proxy:
        thread = threading.Thread(target=proxy.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{proxy.server_port}/v1"
        finally:
            proxy.shutdown()
            thread.join()
        require(not failed.is_set(), "gateway rejected an attempt")
