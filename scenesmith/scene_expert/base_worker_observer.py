"""Observe the local llama.cpp base service independently of application receipts."""

from __future__ import annotations

from contextlib import contextmanager
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
import threading
import time
from uuid import uuid4

import httpx

from scenesmith.scene_expert.joint_release import _worker_maps_checkpoint, file_hash
from scenesmith.scene_expert.experiment_identity import FIRST_VISIT_TRANSPORT

SHARED_MODEL_ROOT = Path("/mnt/afs/task3_2/share_model")


def model_path(project: Path, name: str, *, shared_root: Path = SHARED_MODEL_ROOT) -> Path:
    """Resolve deployment inputs in the checkout or the operator-owned model mount."""
    path = (project / name).resolve(strict=True)
    if not any(path.is_relative_to(base.resolve()) for base in (project, shared_root)):
        raise ValueError("model asset outside deployed model roots")
    return path


def projection_identity(projection: Path, pid: int, started: float) -> tuple:
    """Bind the projector to the listener even when its loader releases the mmap."""
    import psutil

    stat = projection.stat()
    proc = psutil.Process(pid)
    args = proc.cmdline()
    paths = [p for flag, p in zip(args, args[1:]) if flag == "--mmproj"]
    if proc.create_time() != started or stat.st_ctime >= started or not (
        _worker_maps_checkpoint(projection, pid)
        or len(paths) == 1 and (Path(proc.cwd()) / paths[0]).resolve() == projection
    ):
        raise ValueError("listener does not own the frozen visual projection")
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns


def observe_process(port: int, checkpoint: Path) -> tuple:
    import psutil

    owners = {
        c.pid
        for c in psutil.net_connections(kind="inet")
        if c.status == "LISTEN"
        and c.laddr.port == port
        and c.laddr.ip in {"127.0.0.1", "0.0.0.0", "::", "::1"}
    }
    if len(owners) != 1 or None in owners:
        raise ValueError("base service requires one identifiable local socket owner")
    proc = psutil.Process(owners.pop())
    st = checkpoint.stat()
    if st.st_ctime >= proc.create_time() or not _worker_maps_checkpoint(
        checkpoint, proc.pid
    ):
        raise ValueError("base service predates or does not map its checkpoint")
    return proc.pid, proc.create_time(), st.st_dev, st.st_ino, st.st_ctime_ns


def exclusive(path: Path, data: dict) -> None:
    with path.open("x", encoding="utf8") as stream:
        json.dump(data, stream, sort_keys=True)


@contextmanager
def observed_service(root, output, plan, launch, *, shared_root=SHARED_MODEL_ROOT):
    """A loopback-only forwarding Worker binds each application request to the loaded base."""
    port = plan["service"]["port"]
    if type(port) is not int or not 0 < port < 65536:
        raise ValueError("invalid local base service port")
    checkpoint = model_path(root, plan["service"]["base_path"], shared_root=shared_root)
    policy = launch["repair_policy"]
    process = observe_process(port, checkpoint)
    if file_hash(checkpoint) != policy["base_sha256"]:
        raise ValueError("mapped model differs from frozen base")
    projection = model_path(root, plan["service"]["mmproj_path"], shared_root=shared_root)
    projection_key = projection_identity(projection, process[0], process[1])
    projection_sha = file_hash(projection)
    if projection_sha != policy["mmproj_sha256"]:
        raise ValueError("visual projection differs from frozen policy")
    route = f"http://127.0.0.1:{port}"
    journal = output / "worker_requests"
    journal.mkdir()
    with httpx.Client(base_url=route, trust_env=False, timeout=FIRST_VISIT_TRANSPORT["worker_timeout_sec"]) as client:

        def verify():
            adapters = client.get("/lora-adapters").raise_for_status().json()
            if adapters != [] or observe_process(port, checkpoint) != process or (
                projection_identity(projection, process[0], process[1]) != projection_key
            ):
                raise ValueError("live base service or adapter inventory changed")

        verify()
        rid = uuid4().hex
        probe = (
            client.post(
                "/v1/chat/completions",
                headers={"X-SceneExpert-request-id": rid},
                json=dict(
                    model=policy["base_model"],
                    messages=[dict(role="user", content="OK")],
                    max_tokens=1,
                    stream=False,
                ),
            )
            .raise_for_status()
            .json()
        )
        verify()
        if not probe.get("id") or probe.get("model") != policy["base_model"]:
            raise ValueError("engineering probe returned a different model")
        exclusive(
            output / "base_probe.json",
            dict(
                source="engineering_probe",
                request_id=rid,
                response_id=probe["id"],
                process=process,
                mmproj_sha256=projection_sha,
                projection_identity=projection_key,
                base_sha256=policy["base_sha256"],
                adapter_scale=0,
                plan_sha256=launch["plan_sha256"],
                worker_uid=launch["worker_uid"],
            ),
        )

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                admitted = False
                reason = "invalid_request_identity"
                rid = self.headers.get("X-SceneExpert-request-id", "")
                try:
                    if self.path not in {
                        "/v1/chat/completions",
                        "/v1/responses",
                    } or not re.fullmatch("[a-f0-9]{32}", rid):
                        raise ValueError("missing natural request identity")
                    reason = "invalid_request_body"
                    raw = self.rfile.read(int(self.headers["Content-Length"]))
                    body = json.loads(raw)
                    if (
                        not isinstance(body, dict) or body.get("model") != policy["base_model"]
                        or body.get("stream")
                        or body.get("lora")
                    ):
                        raise ValueError("request conflicts with base-only protocol")
                    reason = "backend_identity_check_failed"
                    verify()
                    reason = "request_id_already_used"
                    exclusive(
                        journal / (rid + ".start.json"),
                        dict(
                            request_id=rid,
                            request_sha256=hashlib.sha256(raw).hexdigest(),
                        ),
                    )
                    admitted = True
                    reason = "backend_request_failed"
                    result = client.post(
                        self.path,
                        content=raw,
                        headers={
                            "Content-Type": "application/json",
                            "X-SceneExpert-request-id": rid,
                        },
                    )
                    verify()
                    status = result.status_code
                    data = result.content
                    alias = result.json().get("model") if status == 200 else None
                    if status == 200 and alias != policy["base_model"]:
                        raise ValueError("unexpected backend model")
                    reason = "backend_response"
                except (KeyError, TypeError, ValueError, OSError, httpx.HTTPError) as exc:
                    status = 504 if isinstance(exc, httpx.TimeoutException) and admitted else 502
                    if status == 504:
                        reason = "upstream_timeout"
                    data = json.dumps({"error": reason}).encode()
                    alias = None
                    if not admitted:
                        exclusive(journal / (uuid4().hex + ".rejected.json"), dict(
                            request_id=rid if re.fullmatch("[a-f0-9]{32}", rid) else None,
                            http_status=status, reason=reason, received_ns=time.time_ns(),
                        ))
                if admitted:
                    exclusive(
                        journal / (rid + ".end.json"),
                        dict(
                            request_id=rid,
                            http_status=status,
                            served_model=alias,
                            base_sha256=policy["base_sha256"],
                            adapter_sha256=None,
                            adapter_scale=0,
                            terminal_reason=reason,
                            response_sha256=hashlib.sha256(data).hexdigest(),
                            service_pid=process[0],
                        ),
                    )
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as proxy:
            thread = threading.Thread(target=proxy.serve_forever, daemon=True)
            thread.start()
            try:
                yield f"http://127.0.0.1:{proxy.server_port}/v1"
            finally:
                proxy.shutdown()
                thread.join()


def reconcile(output: Path, launch: dict, policy_sha: str, snapshot: str) -> None:
    """Publish only requests present in both service and SDK inventories."""
    (case,) = launch["dispatch_capture"]["cases_by_scene"].values()
    app = output / "application_dispatch" / case
    workers = output / "worker_requests"
    starts = sorted(
        workers.glob("*.start.json"), key=lambda p: (p.stat().st_mtime_ns, p.name)
    )
    requests = []
    for path in starts:
        item = json.loads(path.read_bytes())
        rid = item["request_id"]
        end = workers / (rid + ".end.json")
        dispatch = app / (rid + ".dispatch.json")
        response = app / (rid + ".response.json")
        if not all(p.is_file() for p in (end, dispatch, response)):
            continue
        item.update(
            json.loads(end.read_bytes()),
            dispatch_sha256=file_hash(dispatch),
            http_receipt_sha256=file_hash(response),
        )
        requests.append(item)
    ids = {r["request_id"] for r in requests}
    rejected = [json.loads(p.read_bytes()) for p in sorted(workers.glob("*.rejected.json"))]
    complete = not rejected and len(ids) == len(starts) and ids == {
        p.name.split(".")[0] for p in app.glob("*.dispatch.json")
    }
    trace = output / launch["native_trace"]
    stage_counts = None
    retrieved = None
    if trace.is_file():
        document = json.loads(trace.read_bytes())
        stages = document.get("stages")
        if isinstance(stages, list) and stages:
            admitted = json.loads((output / "bank_admission.json").read_bytes())[
                "records"
            ]
            selected = []
            stage_counts = []
            for stage in stages:
                stage_counts.append(dict(stage=stage["stage"], selected=len(stage["memory_pack"]["selections"])))
                for choice in stage["memory_pack"]["selections"]:
                    info = admitted.get(choice["memory_type"], {}).get(
                        choice["memory_id"]
                    )
                    if not info or info["content_hash"] != choice["content_hash"]:
                        raise ValueError("Worker retrieved an unadmitted memory")
                    selected.append(choice)
            retrieved = ["train"] if selected else []
    exclusive(
        output / "worker_inventory.json",
        dict(
            source="engineering_worker" if launch.get("source") == "engineering_control" else "natural_worker",
            case_id=case,
            complete=complete,
            rejected_count=len(rejected),
            rejected_requests=rejected,
            stage_retrieval_counts=stage_counts,
            fast_condition=launch.get("fast_condition"),
            requests=requests,
            **{
                k: launch[k]
                for k in (
                    "plan_sha256",
                    "attempt_id",
                    "assignment_id",
                    "job_uid",
                    "worker_uid",
                )
            },
            policy_sha256=policy_sha,
            processor_sha256=launch["repair_policy"]["processor_sha256"],
            fast_snapshot_before=launch["repair_policy"]["fast_sha256"],
            fast_snapshot_after=snapshot,
            retrieved_splits=retrieved,
        ),
    )
