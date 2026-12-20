"""PI-bound D108 recovery. One local HTTP return, then only the owned Q8 gateway."""
from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import time
from typing import Any, Callable

import httpx

from control import d_receipt as l
from control import d_provider as dp
from scenesmith.scene_expert.qwen4 import contract, observation, service as q8
from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e

RUN = "sr-f2-q8-d108-recover-1220-01"
OLD = {"job":"9abd84e3574d4beb9109d923dbe50419", "run":"sr-f2-q8-d108-1220-ba1325f6-02",
       "worker":"8a03a2c1-5661-48e4-a616-104be3bec57c"}
TERMINAL = "a4120000bdcaf9491af0822482036c4c22c8db8497bb3bf6859b30a4e0065946"
FIRST = "f28e19d3d5f29a1968a120028372dd90a4104ba6fdac73fed29103152b4e5182"
ANSWER = "89dd432cd7f9b468bae99d8326e8bcd0ee9c73db23e4fb0f8cf80789458492a3"
NEXT = "4debc95be654d670c6bde5b536ec1d47e5ab540afa0d1e267ec4264b8facefe5"
SEED = 1773059168
MS = 13_313_000
PRIOR_TOKENS = 43
PRIOR_INPUT = 13123
TOOL_COUNT = 13
CALLS = 39
TOKENS = 65_493
ROLES = ["system","user","assistant","tool","tool","user"]
PIN = r"[0-9a-f]{64}"
# Unchanged portion of the PI's compatibility tree. The candidate entry is bound below.
FROZEN = (
    "control/d_prefix.py",
    "control/d_shell.py",
    "scenesmith/agent_utils/furniture_accessibility_guard.py",
    "scenesmith/agent_utils/house.py",
    "scenesmith/agent_utils/physics_tools.py",
    "scenesmith/furniture_agents/tools/furniture_tools.py",
    "scenesmith/furniture_agents/tools/vision_tools.py",
    "scenesmith/scene_expert/qwen4/bf16_runtime.py",
    "scenesmith/scene_expert/qwen4/designer_feedback.py",
    "scenesmith/scene_expert/qwen4/designer_session.py",
    "scenesmith/scene_expert/qwen4/observation.py",
    "scenesmith/scene_expert/routing_dispatch.py",
    "scenesmith/scene_expert/slow_memory/opsd/calibration_v2.py",
    "scenesmith/scene_expert/slow_memory/opsd/fast_v2.py",
)
FROZEN_SHA = "c4477ed15f1c5f950226970be65d8160144e2b2a49b306cdb920ea807f8e28eb"
PROGRAMS = ("control/entry.sh", "control/d_native.py", "control/d_cold_visit.py",
            "control/d_provider.py", "control/d_resume.py", "control/d_receipt.py",
            "control/d_resume_pack.py", "scenesmith/scene_expert/slow_memory/opsd/entry_v2.py")


class Files:
    """Use the gateway's actual bytes. Pin mutable live files only after completion."""

    def __init__(self, root: Path, read: Callable | None = None) -> None:
        l.need(root.is_absolute() and root.resolve(strict=True) == root, "evidence_root")
        self.root = root
        self.read = read or Path.read_bytes

    def get(self, name: str) -> bytes:
        path = self.root / name
        l.need(path.is_relative_to(self.root) and path.resolve(strict=True) == path
               and path.is_file() and path.stat().st_size <= l.MAX_BYTES, "evidence_path")
        return self.read(path)

    def doc(self, name: str) -> dict:
        return l.parse(self.get(name))

    def inventory(self, ids: list[str]) -> None:
        folder = self.root / "q8_private"
        expected = {rid+"."+suffix for rid in ids for suffix in
                    ("request.bin","response.bin","receipt.json")}
        l.need(folder.resolve(strict=True) == folder and len(set(ids)) == len(ids)
               and {x.name for x in folder.iterdir()} == expected, "unmatched_gateway_attempt")


def app(files: Files, launch: dict, rid: str, row: dict, k: int, previous: str | None) -> tuple:
    """The application journal includes the local read. It is not a physical tally."""
    case = launch["target"]["case_id"]
    dispatch = files.doc(f"{k}.dispatch")
    base = dict(schema_version=l.APP, **l.subset(launch,l.ROUTE), case_id=case,
                decision_id=dispatch["decision_id"], stage="furniture", role="designer",
                event="request_initial_design")
    d, req, rep, body, reply = l.application(files,rid,base,row,{"case":case})
    l.same(dispatch,d,"changed_dispatch")
    bind = d["designer_binding"]
    l.need(files.get(f"{k}.request") == req and l.nat(bind["turn"]) == k
           and bind["previous_response_sha256"] == previous, "turn_link")
    contract.check_request(body, "furniture","designer")
    return d,req,rep,reply


@dataclass(frozen=True)
class Origin:
    """Sealed old exchange. Only the gateway supplied its physical request ID."""

    launch: dict
    service: str
    request: bytes
    answer: bytes
    event: dict
    decision: str


def original(root: Path, proof: dict) -> Origin:
    """Reconcile the old physical zero against the signed terminal and SDK error prefix."""
    files = Files(root)
    raw = files.get("policy_run_receipt.json")
    launch = l.parse(raw)
    identity = launch["identity"]
    service = files.get("service.json")
    server = l.parse(service)
    rid = proof["request_id"]
    l.need(re.fullmatch(l.ID,rid) and l.sha(raw) == proof["launch"]
           and l.sha(service) == proof["service"] and server["identity"] == identity
           and server["argv"][-2:] == ["--seed",str(SEED)] and not server.get("fixture")
           and identity == contract.identity(identity["session"],launch["plan_sha256"])
           and (launch["attempt_id"],launch["job_uid"],launch["worker_uid"])
           == (OLD["run"],OLD["job"],OLD["worker"])
           and launch["target"]["case_id"] == "108" and launch["arm"] == "base"
           and launch["fast_condition"] == "cold_empty", "old_process")
    port = int(server["argv"][10])
    l.need(1024 <= port <= 65535, "service_port")
    q8.validate_receipt(server,identity,port,seed=SEED)
    files.inventory([rid])
    stop = files.doc("interval.interruption.json")
    prefix = files.doc("prefix/interrupted.json")
    l.need(stop["status"] == "INCOMPLETE" and l.nat(stop["requests"]) == 1
           and stop["callbacks"] == [] and l.nat(stop["completion_tokens"]) == 0
           and stop["attempt"] is None and prefix["pending_checkpoint"] is None
           and len(prefix["turns"]) == 1 and not prefix["turns"][0]["callbacks"]
           and not (root/"prefix/terminal.json").exists(), "old_not_interrupted")
    row, = files.get("q4_application.jsonl").splitlines()
    d,req,rep,reply = app(files,launch,rid,l.parse(row),0,None)
    _,event = l.exchange(files,d,req,rep,reply,launch,0)
    l.need(l.sha(req) == FIRST and l.sha(rep) == ANSWER
           and event["receipt_sha256"] == proof["receipt"]
           and event["completion_tokens"] == PRIOR_TOKENS and reply["usage"]["prompt_tokens"] == PRIOR_INPUT
           and l.sha(files.get("scene.0.json")) == proof["snapshot"]
           and l.sha(files.get("interval.interruption.json")) == proof["interruption"]
           and l.sha(files.get("prefix/interrupted.json")) == proof["prefix_stop"]
           and not list(root.glob("*.callback")) and not list(root.glob("scene.[1-9]*.json")),
           "old_exchange")
    calls = reply["choices"][0]["message"]["tool_calls"]
    l.need(reply["choices"][0]["finish_reason"] == "tool_calls"
           and len(calls) == len({c["id"] for c in calls}) == 2
           and {c["function"]["name"] for c in calls} == {"observe_scene","list_available_assets"},
           "old_action")
    return Origin(launch,l.sha(service),req,rep,event,d["decision_id"])


def authorize(tree: Path, plan: Any, data: bytes, now: int) -> Recovery:
    """Called after external Ed25519 verification and cold_gate, before any service."""
    l.need(plan.kind == "f1_d_recover" and e.RecoveryPlan.decode(plan.encode()).pin == plan.pin
           and plan.job.run == RUN
           and plan.job.job != OLD["job"] and plan.job.worker != OLD["worker"]
           and plan.start_ns <= now < plan.expiry_ns and plan.inputs == l.sha(data)
           and l.nat(l.parse(data)["seed"]) == SEED, "recovery_target")
    l.same(plan.budget.model_dump(),dict(calls=CALLS+1,tokens=TOKENS+PRIOR_TOKENS,milliseconds=MS),
           "logical_budget")
    spec = l.parse(e._pinned(tree/"control/RECOVERY.json",plan.recovery))
    l.need(set(spec) == {"terminal","next","origin","geometry","program","clearance"}
           and spec["terminal"] == TERMINAL and spec["next"] == NEXT, "recovery_spec")
    l.same(spec["clearance"], dict(old_exited=True,old_expired=True, prior_unresolved=0,
           prior_live_replays=0, same_task=True, geometry_reviewed=True, external_state_equal=True,
           platform_checked=True, reservation_checked=True, source_synced=True,
           scope="one_development_donor"), "PI_clearance")
    preserved = {name:l.sha(Files(tree).get(name)) for name in FROZEN}
    l.need(l.sha(e._wire(preserved)) == FROZEN_SHA, "compatibility_source_drift")
    l.same(spec["program"], {name:l.sha(Files(tree).get(name)) for name in PROGRAMS}, "code_pins")
    l.need(Path(__file__).resolve() == tree/"control/d_resume.py"
           and Path(l.__file__).resolve() == tree/"control/d_receipt.py", "recovery_imports")
    geo = spec["geometry"]
    l.need(set(geo) == {"comparison","frame","snapshot","views","catalog","target"}
           and all(re.fullmatch(PIN,x) for x in geo.values()), "geometry_binding")
    previous = tree/"private/previous"
    prior = original(previous,spec["origin"])
    # An identical request cannot establish equivalence of the parent room.
    # Require the PI's comparison of full frames as well as independent dispatch pins.
    review = l.parse(e._pinned(tree/"private/geometry_review.json",geo["comparison"]))
    old_scope = Files(previous).doc("prefix/scope.json")
    l.need(old_scope["visit"] == OLD["run"] and old_scope["seed"] == SEED
           and old_scope["launch"] == spec["origin"]["launch"]
           and re.fullmatch(PIN, old_scope["initial"]), "original_frame")
    l.same(review,dict(old_frame=old_scope["initial"],old_snapshot=spec["origin"]["snapshot"],
           frame=geo["frame"],snapshot=geo["snapshot"],catalog=geo["catalog"],target=geo["target"],
           views=geo["views"],old_answer=ANSWER,next_request=NEXT,seed=SEED,
           geometry_equal=True,external_state_equal=True,same_task=True,
           difference_sha256=review["difference_sha256"]), "geometry_review")
    diff = l.parse(e._pinned(tree/"private/geometry_difference.json",review["difference_sha256"]))
    l.need(re.fullmatch(PIN,review["difference_sha256"]) and type(diff) is dict
           and diff.get("old_frame") == old_scope["initial"] and diff.get("frame") == geo["frame"]
           and type(diff.get("findings")) is list and diff["findings"],"missing_frame_comparison")
    ledger = tree.parent/"opsd_ledger"/"d108_replays"
    l.need(ledger.resolve() == ledger and not os.path.lexists(ledger/ANSWER), "old_claim_exists")
    l.need(prior.launch["assignment_id"] == plan.assignment.pin
           and prior.launch["target"]["prompt_sha256"] == plan.prompt
           and prior.launch["plan_sha256"] != plan.visit and prior.decision, "origin_target")
    # The PI start time includes process preparation, model load, replay and the paused interval.
    end = min(plan.expiry_ns,plan.start_ns + MS*1_000_000)
    l.need(time.time_ns() < end, "recovery_expired")
    return Recovery(prior,geo,end,ledger)


def reserve(body: dict) -> int:
    """Reserve a full native slot unless an explicit tighter bound is already on the wire."""
    # No request reserialization or cap injection. The pinned server is 32768, no context shift.
    limit = body.get("max_tokens")
    l.need(limit is None or type(limit) is int, "invalid_limit")
    return 32768 if limit is None or limit == -1 else min(32768,l.nat(limit,True))


def publish(path: Path, value: dict) -> None:
    """Publish a single complete immutable marker. A torn claim always stops the run."""
    with path.open("xb") as stream:
        stream.write(e._wire(value))
        stream.flush()
        os.fsync(stream.fileno())


def sync_dir(path: Path) -> None:
    """Require durable directories on the release filesystem."""
    fd = os.open(path,os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


class Recovery:
    """Live single-use, two-ledger session. No retry, resume-from-offset or replacement answer."""

    def __init__(self, old: Origin, geometry: dict, deadline: int, ledger: Path) -> None:
        self.old,self.geo,self.deadline,self.ledger = old,geometry,deadline,ledger
        self.stage = "INIT"
        self.mapping: list[dict] = []
        self.live_ids: list[str] = []
        self.spent = 0
        self.previous = None
        self.clock = 0
        self.confirmed = 0

    def bind(self, cap: Any, launch: dict, parent: Any, runtime: Any) -> None:
        """Lock PI-approved physical state before creating a model service."""
        old = self.old.launch
        l.need(self.stage == "INIT" and cap.plan.kind == "f1_d_recover"
               and cap.plan.job.run == RUN and cap.plan.pin and not cap.rehearsal
               and parent.seed == SEED and runtime._transport is None and runtime.plan.pin == cap.plan.pin
               and cap.launch == l.sha(e._wire(launch))
               and e._wire(dp.room_frame(runtime.scene)) == parent.initial_bytes
               and l.sha(runtime.start.encode()) == self.geo["snapshot"]
               and l.sha(parent.initial_bytes) == self.geo["frame"]
               and l.sha(e._wire(runtime.inventory)) == self.geo["catalog"]
               and l.sha(e._wire(launch["target"])) == self.geo["target"]
               and launch["target"] == old["target"] and launch["repair_policy"] == old["repair_policy"]
               and all(launch[k] != old[k] for k in ("job_uid","worker_uid","attempt_id","plan_sha256"))
               and launch["identity"]["session"] != old["identity"]["session"], "same_room")
        self.cap,self.launch = cap,launch
        self.root = cap.private
        self.files = Files(self.root,cap.native)
        self.deadline = min(self.deadline,cap.deadline)
        self.claim = self.ledger/ANSWER
        self.stage = "BOUND"

    def guard(self) -> int:
        now = time.time_ns()
        l.need(self.clock <= now < self.deadline and not self.cap.halted
               and self.ownership() == self.service and self.service != self.old.service,
               "clock_or_ownership")
        self.clock = now
        if self.mapping:
            l.need(self.claim.resolve(strict=True) == self.claim
                   and (self.claim/"intent").read_bytes() == self.cap.plan.pin.encode()
                   and (self.claim/"consumed.json").read_bytes() == self.claim_bytes,
                   "lost_claim")
        return now

    def transport(self, ownership: Callable, service_pin: str) -> httpx.AsyncBaseTransport:
        l.need(self.stage == "BOUND" and self.ledger.resolve() == self.ledger, "transport_reentry")
        self.ownership,self.service = ownership,service_pin
        self.guard()
        l.need(l.sha(self.files.get("service.json")) == service_pin, "gateway_pin")
        self.files.inventory([])
        self.stage = "ARMED"
        return ReplayTransport(self)

    def _current(self, request: httpx.Request) -> tuple:
        self.guard()
        row = request.extensions["q4_dispatch"]
        session = request.extensions["designer_session"]
        k,rid,raw = len(self.mapping),row["request_id"],request.content
        l.need(self.confirmed == k and request.method == "POST" and str(request.url) == self.launch["endpoint"]+"/chat/completions"
               and session is self.cap.active and session.rid == rid and session.turn == k
               and re.fullmatch(l.ID,rid) and rid != self.old.event["request_id"]
               and session.decision == row["decision_id"] != self.old.decision
               and (not k or session.decision == self.decision)
               and self.cap.requests == {rid} | {m["logical_id"] for m in self.mapping}
               and len(self.cap.requests) == k+1 and self.cap.spent == self.spent
               and self.files.get(f"{k}.request") == raw
               and row["request_sha256"] == l.sha(raw) and self.files.get(f"{k}.dispatch") == e._wire(row)
               and row["designer_binding"]["previous_response_sha256"] == self.previous
               and l.nat(row["designer_binding"]["turn"]) == k, "logical_dispatch")
        l.same(l.subset(row,l.ROUTE),l.subset(self.launch,l.ROUTE),"forward_owner")
        self.files.inventory(self.live_ids)
        if not k:
            l.need(self.stage == "ARMED" and raw == self.old.request and not self.cap.writes
                   and l.sha(self.files.get("scene.0.json")) == self.geo["snapshot"]
                   and l.sha(e._wire(dp.room_frame(session.scene))) == self.geo["frame"], "opening")
            self.decision = row["decision_id"]
        else:
            l.need(self.stage == "READ" and raw != self.old.request and l.sha(raw) != FIRST
                   and l.sha(raw) not in {m["request_sha256"] for m in self.mapping}
                   and k <= CALLS and self.spent + reserve(l.parse(raw)) <= TOKENS+PRIOR_TOKENS, "unsafe_send")
            if k == 1:
                self.second(row,raw,session)
        return row,rid,raw

    def second(self, row: dict, raw: bytes, session: Any) -> None:
        """Recheck the exact original follow-up and the separately reviewed physical frame."""
        body = l.parse(raw)
        messages = body["messages"]
        views = observation.media([p["image_url"]["url"] for p in messages[-1]["content"]])
        witness = row["designer_context"]["observation"]
        l.need(l.sha(raw) == NEXT and [m["role"] for m in messages] == ROLES
               and len(body["tools"]) == TOOL_COUNT and not self.cap.writes and session.writes.epoch == 0
               and witness["views"] == views and l.sha(e._wire(views)) == self.geo["views"]
               and witness["response_sha256"] == ANSWER
               and l.sha(e._wire(dp.room_frame(session.scene))) == self.geo["frame"]
               and self.spent == PRIOR_TOKENS, "followup_drift")

    def pending(self, request: httpx.Request, journal: Any) -> None:
        """Do not even request a continuation for an unbound or drifted pending question."""
        self._current(request)
        l.need(self.mapping and journal.spent == self.spent
               and journal.locked_turn == len(self.mapping), "checkpoint_turn")

    def continuation(self) -> dict:
        return dict(plan=self.cap.plan.recovery, replay=l.sha(self.claim_bytes),
                    ledger=l.sha(e._wire(self.mapping)), fresh=len(self.live_ids))

    def begin(self, request: httpx.Request) -> tuple:
        row,rid,raw = self._current(request)
        if self.stage == "ARMED":
            self.stage = "CLAIMING"
            key = e.claim_once(self.ledger,ANSWER,self.cap.plan.pin)
            claim = dict(recovery=self.cap.plan.recovery, old_receipt=self.old.event["receipt_sha256"],
                         old_id=self.old.event["request_id"], request=FIRST, answer=ANSWER,
                         logical_id=rid, job=self.cap.plan.job.model_dump(), at_ns=self.guard())
            publish(key/"consumed.json",claim)
            sync_dir(key)
            sync_dir(self.ledger)
            self.claim_bytes = e._wire(claim)
            self.cap._save("local_read.json",self.claim_bytes)
            self._account(rid,self.old.event,"old")
            self.guard()
            return row,self.old.answer
        self.stage = "UNRESOLVED"
        # A lost response cannot turn into a free retry on restart.
        intent = self.root/f"new.{len(self.live_ids)}.intent"
        publish(intent,dict(logical_id=rid,request=l.sha(raw),at_ns=self.guard()))
        sync_dir(self.root)
        self.files.get(intent.name)
        self.guard()
        return row,None

    def _account(self, rid: str, event: dict, domain: str) -> None:
        k = len(self.mapping)
        l.need((domain == "old") == (k == 0)
               and l.nat(event["ordinal"]) == max(0,k-1)
               and event["response_id"] not in {r["response_id"] for r in self.mapping}
               and (k == 0 or event["response_sha256"] != ANSWER), "duplicate_physical")
        self.spent += l.nat(event["completion_tokens"])
        l.need(self.spent <= TOKENS+PRIOR_TOKENS, "over_budget")
        self.mapping.append(dict(logical=k,logical_id=rid,domain=domain,**event))
        self.previous = event["response_sha256"]
        self.stage = "READ"

    def received(self, row: dict, request: bytes, raw: bytes) -> None:
        """Before SDK callbacks, match actual gateway origin, request, response and usage."""
        self.guard()
        rid = row["request_id"]
        l.need(self.stage == "UNRESOLVED" and self.mapping and rid not in self.live_ids,
               "unexpected_response")
        self.files.inventory(self.live_ids+[rid])
        reply = l.parse(raw)
        l.need(reply["model"] == contract.ALIAS and l.text_id(reply["id"])
               and len(reply["choices"]) == 1 and reply["choices"][0]["finish_reason"]
               in ("tool_calls","stop"), "incomplete_response")
        _,event = l.exchange(self.files,row,request,raw,reply,self.launch,len(self.live_ids))
        self.live_ids.append(rid)
        self._account(rid,event,"new")
        self.cap._save(f"new.{len(self.live_ids)-1}.paired.json",e._wire(self.report()))

    async def confirm(self, response: httpx.Response) -> None:
        """After native receive, require an independent application row before another turn."""
        self.guard()
        k = self.confirmed
        l.need(self.stage == "READ" and k+1 == len(self.mapping), "sdk_receipt_order")
        event = self.mapping[k]
        rows = Files(self.root).get("q4_application.jsonl").splitlines()
        l.need(len(rows) == k+1, "sdk_receipt_count")
        d,req,rep,_ = app(self.files,self.launch,event["logical_id"],l.parse(rows[k]),k,
                          self.mapping[k-1]["response_sha256"] if k else None)
        session = response.request.extensions["designer_session"]
        l.need(response.status_code == 200 and session is self.cap.active
               and session.turn == k+1 and session.previous == self.previous
               and d["decision_id"] == self.decision and response.request.content == req
               and response.content == rep and l.sha(rep) == event["response_sha256"]
               and l.sha(req) == event["request_sha256"], "sdk_receipt")
        self.files.inventory(self.live_ids)
        self.confirmed += 1
        if k == 1:
            self.cap._save("first_pair.json",e._wire(self.report()))

    def report(self) -> dict:
        now = self.guard()
        return dict(run=RUN,job=self.cap.plan.job.model_dump(), old_resends=0, local_reads=1,
                    sdk_receipts=self.confirmed,plan=self.cap.plan.pin,service=self.service,
                    prior_service=self.old.service,recovery=self.cap.plan.recovery,
                    new_calls=len(self.live_ids), old_completion=PRIOR_TOKENS,new_completion=self.spent-PRIOR_TOKENS,
                    remaining=dict(calls=CALLS-len(self.live_ids),tokens=TOKENS+PRIOR_TOKENS-self.spent,
                                   milliseconds=(self.deadline-now)//10**6),
                    deadline_ns=self.deadline,at_ns=now,logical=list(self.mapping))

    def finish(self, cap: Any, identity: dict, pin: str) -> None:
        """Rejoin the whole application to the old physical zero and the new zero-based suffix."""
        self.guard()
        l.need(cap is self.cap and identity == self.launch["identity"] and pin == self.service
               and self.stage == "READ" and self.live_ids and len(self.live_ids)+1 == len(self.mapping) == self.confirmed
               and cap.requests == {m["logical_id"] for m in self.mapping}
               and cap.spent == self.spent and cap.native(self.root/"local_read.json") == self.claim_bytes,
               "incomplete_pair")
        self.files.inventory(self.live_ids)
        app_rows = self.files.get("q4_application.jsonl").splitlines()
        previous = None
        for k,(entry,line) in enumerate(zip(self.mapping,app_rows,strict=True)):
            rid = entry["logical_id"]
            d,req,rep,reply = app(self.files,self.launch,rid,l.parse(line),k,previous)
            l.need(d["decision_id"] == self.decision and rep == self.files.get(f"{k}.reply"),
                   "logical_reply")
            if k == 0:
                l.need(req == self.old.request and rep == self.old.answer,"replay_bytes")
                event = self.old.event
            else:
                l.need(rid == self.live_ids[k-1],"suffix_order")
                _,event = l.exchange(self.files,d,req,rep,reply,self.launch,k-1)
            l.same(entry,dict(logical=k,logical_id=rid,domain="new" if k else "old",**event),
                   "physical_map")
            previous = l.sha(rep)
        cap._save("recovered.json",e._wire(self.report()))
        self.stage = "CLOSED"


class ReplayTransport(httpx.AsyncBaseTransport):
    """No underlying network send for turn zero. An ambiguous attempt stays consumed."""

    def __init__(self, recovery: Recovery) -> None:
        self.gate = recovery
        self.forward = httpx.AsyncHTTPTransport(retries=0,trust_env=False)
        self.busy = False

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        l.need(not self.busy,"concurrent_send")
        self.busy = True
        try:
            row,answer = self.gate.begin(request)
            if answer is not None:
                return httpx.Response(200,content=answer,headers={"Content-Type":"application/json"})
            response = await self.forward.handle_async_request(request)
            try:
                l.need(response.status_code == 200,"gateway_status")
                raw = await response.aread()
                self.gate.received(row,request.content,raw)
                return response
            except BaseException:
                await response.aclose()
                raise
        except BaseException:
            self.gate.stage = "UNRESOLVED"
            raise
        finally:
            self.busy = False

    async def aclose(self) -> None:
        await self.forward.aclose()
