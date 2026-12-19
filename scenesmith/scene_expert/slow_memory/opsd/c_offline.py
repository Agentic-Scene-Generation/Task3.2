"""Reserved C commands on a synthetic CPU fixture only. No SDK, model, or live grants."""

from __future__ import annotations

import json
import os
import random
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import Field

from ...memory import experience_v2 as api
from . import c_bridge as bridge
from . import calibration_v2 as c
from . import fast_v2 as f
from .schema import Hash, Job, Nat, check, digest


class Plan(f.F1):
    mode: Literal["scenersi.f2.c.offline.2"]
    donor_manifest: Hash
    lattice: Literal[3, 5]
    jobs: tuple[Job, Job, Job, Job]
    bank: f.Bank
    registration: c.Registration
    seed: Nat
    expires_ns: Nat
    implementation: Hash


class Allocation(f.F1):
    mode: Literal["synthetic_cpu"]
    job: Job
    gpu: Literal[0]
    stage: c.ArmName


class Approval(f.F1):
    order: Literal["SR-20261217-BF16-F2"]
    purpose: Literal["f1_c_n", "f1_c_p", "f1_c_z", "f1_c_m"]
    plan: Hash
    allocation: Hash
    signature_hex: str = Field(pattern=r"^[0-9a-f]{128}$")

    def message(self) -> bytes:
        """Separate domain and key from all production approvals."""
        return f"offline-only/{self.order}/{self.purpose}/{self.plan}/{self.allocation}".encode()


def _wire(value: object) -> bytes:
    return json.dumps(
        value, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode()


def encode(raw: bytes) -> tuple[int, ...]:
    """Lexical CPU stand-in. Does not assert native tokenizer parity."""
    return tuple(int(digest(w)[:4], 16) for w in re.findall(rb"\w+|[^\w\s]", raw))


def implementation() -> str:
    """Bind both the decision fixture and the entry and comparison code."""
    return digest(
        b"".join(
            Path(x).read_bytes()
            for x in (
                Path(__file__).with_name("entry_v2.py"),
                __file__,
                c.__file__,
                bridge.__file__,
                f.__file__,
                api.__file__,
            )
        )
    )


# Centimetres. A finite action lattice and complete (second display, stand) pairs.
# The reserved strip keeps wall display access clear. There are no seat-facing tests.
GRID = ((-125, 0), (0, 0), (125, 0))
TABLE = (55, 32)  # Half-extents, in centimetres
LAPTOPS = (3, 32, 24)
TABLETS = (4, 22, 16)
OPTIONS = (((125, 0), (255, 140)), ((-125, 0), (-255, 140)), ((0, 0), (260, -125)))
SENSITIVE = (*GRID, (-62, 0), (62, 0))
TASK = b"Place the central laptop display for three laptops. Keep space for a four-tablet table, a headphone stand and wall access."
VIEWS = (
    b"top: empty 600x500 cm; wall strip y>=200",
    b"side: level floor; no overhead obstacles",
)
BUDGET = c.Budget(calls=1, tokens=256, milliseconds=5000)
CODEC = digest(b"offline lexical v1")
READERS = (digest(b"integer-centre-distance"), digest(b"polygon-clearance"))


def receiver(lattice: int) -> bridge.Floor:
    """Retain the three-point null and a separate, predeclared five-point instrument."""
    check(lattice in (3, 5), "unknown action support")
    return bridge.Floor(
        names=("laptop_display", "tablet_display", "stand"),
        required=("laptop_display", "tablet_display", "stand"),
        held=(),
        first_grid=GRID if lattice == 3 else SENSITIVE,
        menu=OPTIONS,
        halves=(TABLE, TABLE, (24, 24)),
        bounds=(-300, -250, 300, 250),
        protected_from_y=200,
        fixed=(),
        views=VIEWS,
        task=TASK,
    )


DONOR = bridge.Floor(
    names=("reading_desk", "bookcase", "reading_lamp"),
    required=("reading_desk", "bookcase", "reading_lamp"),
    held=(),
    first_grid=((-90, 0), (90, 0)),
    menu=(
        ((140, 100), (-160, 95)),
        ((-120, -100), (150, -120)),
        ((-90, 0), (-165, -80)),
    ),
    halves=((48, 30), (35, 19), (15, 15)),
    bounds=(-230, -190, 230, 220),
    protected_from_y=155,
    fixed=((0, -150, 18, 14),),
    views=(
        b"top: 460x410 reading room, fixed pillar at (0,-150), aisle y>=155",
        b"side: empty floor except pillar; daylight from left",
    ),
    task=b"Place a reading desk, leaving room for a bookcase and floor lamp. Preserve the north aisle.",
)


def _supports(items: tuple[int, int, int]) -> bool:
    count, width, depth = items
    return count * width < 2 * TABLE[0] and depth < 2 * TABLE[1]


def _fits(first: tuple[int, int], pair: tuple, polygon: bool) -> bool:
    # Half extents and usable item width are fixed before any arm is registered.
    if not _supports(TABLETS) or pair[0] not in GRID:
        return False
    return receiver(3).fits(first, pair, polygon)


def feasible(point: tuple[int, int], polygon: bool) -> tuple[str, ...]:
    """Return complete alternatives, never a sum of independently feasible parts."""
    check(point in SENSITIVE, "outside synthetic lattice")
    return tuple(
        sorted(digest(_wire(pair)) for pair in OPTIONS if _fits(point, pair, polygon))
    )


def fixture(
    seed: int, floor: bridge.Floor | None = None
) -> tuple[f.Observation, c.Feasibility, bytes]:
    """Construct the one allowed public pre-state, without reading a donor."""
    floor = floor or receiver(3)
    if floor != DONOR:
        check(
            floor == receiver(len(floor.first_grid))
            and _supports(TABLETS)
            and _supports(LAPTOPS),
            "display support",
        )
    registry = f.Registry(
        protocol=f.VERSION, version=0, status="success", available_assets=floor.names
    )
    tools = _wire(
        {"function": f.ADD, "asset": floor.names[0], "centers_cm": floor.first_grid}
    )
    rule = floor.derive(registry, tools)
    context = _wire(
        {
            "seed": seed,
            "temperature": 0,
            "views": [v.decode() for v in floor.views],
            "tools": json.loads(tools),
            "budget": BUDGET.model_dump(),
        }
    )
    frame = digest(context)
    duty = digest(_wire((floor.required, floor.menu)))
    cells = tuple(
        sorted(
            (
                digest(_wire(pair)),
                tuple(
                    (x / 100, y / 100, x / 100, y / 100)
                    for x, y in floor.first_grid
                    if floor.fits((x, y), pair, False)
                ),
            )
            for pair in floor.menu
        )
    )
    fit = c.Feasibility(
        kind="synthetic-translation-v1",
        frame=frame,
        obligation=duty,
        tolerance=digest(b"contact-blocks"),
        asset=floor.names[0],
        readers=READERS,
        cells=cells,
    )
    witnesses = api.WitnessPlan.from_verified(
        [k for k, _ in cells],
        generator_sha=fit.pin,
        tolerance_sha=fit.tolerance,
        obligation_sha=duty,
    )
    images = tuple(map(digest, floor.views))
    state = f.view_pin((), frame, 0, registry.pin, images, floor.pin)
    views = tuple(
        api.View(view=k, scene_version=0, state_sha=state, image_sha=v)
        for k, v in zip(("top", "side"), images, strict=True)
    )
    pre = api.Pre(
        schema=f.VERSION,
        role="furniture.designer",
        stage="furniture",
        phase="request_initial_design",
        prompt_sha=digest(floor.task),
        tools_sha=digest(tools),
        template_sha=digest(b"text fixture v1"),
        policy_sha=digest(b"seeded CPU stub v1"),
        observation_sha=frame,
        history_sha=digest(b""),
        images=images,
        scene_version=0,
        assets_sha=registry.pin,
        instances_sha=state,
        candidates_sha=digest(b""),
        budget_sha=BUDGET.pin,
        opportunity=0,
        obligation_sha=duty,
        witnesses_sha=digest(witnesses.encode()),
        kind="joint",
        duty_sha=digest(floor.names[0].encode()),
        context=api.PublicContext(views=views, applicability=rule),
    )
    obs = f.Observation(
        pre=pre,
        geometry=floor.pin,
        registry=registry,
        instances=(),
        witnesses=witnesses,
        pending=True,
        current=0,
        required_observation=False,
        program_equivalent=False,
    )
    return obs, fit, floor.task + b"\n\n" + context


def register(
    bank: f.Bank, source: api.Source, seed: int, issued: int, lattice: int = 3
) -> c.Registration | None:
    """Decline a non-transferable card before reserving any arm."""
    check(
        source.domain == "synthetic"
        and source.purpose == "C"
        and bank.card.source.domain == "synthetic",
        "CPU only",
    )
    obs, fit, base = fixture(seed, receiver(lattice))
    return c.prepare(
        bank, source, (obs,), BUDGET, base, len(TASK) + 1, issued, CODEC, encode, fit
    )


def _infer(sent: bytes, call: str) -> bytes:
    # The stand-in has no arm label or outcome input. A paired null is expected.
    context = json.loads(sent.rsplit(b"\n", 1)[1])
    x, y = random.Random(context["seed"]).choice(context["tools"]["centers_cm"])
    args = {"asset_id": context["tools"]["asset"], "x": x / 100, "y": y / 100}
    return _wire(
        [
            {
                "id": call,
                "function": {"name": context["tools"]["function"], "arguments": args},
            }
        ]
    )


def _observe(scene: bytes, floor: bridge.Floor) -> f.Outcome:
    item = json.loads(scene)
    pose = f.Measured.model_validate(item["pose"])
    point = (round(100 * pose.x), round(100 * pose.y))
    check(
        point in floor.first_grid
        and (pose.x, pose.y) == tuple(v / 100 for v in point)
        and pose.asset_id == floor.names[0]
        and (pose.yaw, pose.pitch, pose.roll, pose.z) == (0.0, 0.0, 0.0, 0.0),
        "bad fixture pose",
    )
    state = digest(scene)
    reads = []
    for i, reader in enumerate(READERS):
        kept = tuple(
            sorted(
                digest(_wire(pair))
                for pair in floor.menu
                if floor.fits(point, pair, bool(i))
            )
        )
        left, bottom, right, _ = floor.bounds
        w, h = floor.halves[0]
        support = floor == DONOR or _supports(LAPTOPS)
        target = abs(point[0]) <= 125 and point[1] == 0 and support
        guards = f.Guards(
            collision=all(
                abs(point[0] - x) > w + a or abs(point[1] - y) > h + b
                for x, y, a, b in floor.fixed
            ),
            quantity=True,
            support=support,
            passage=point[1] + h < floor.protected_from_y,
            constraints=left < point[0] - w
            and point[0] + w < right
            and point[1] - h > bottom,
        )
        reads.append(
            f.Reading(
                reader=reader,
                state=state,
                guards=guards,
                target=target,
                retained=target,
                survivors=kept,
            )
        )
    check(reads[0].survivors == reads[1].survivors, "conflicting readers")
    return f.Outcome(
        state=state,
        version=1,
        instances=(item["id"],),
        instance_id=item["id"],
        pose=pose,
        reads=tuple(reads),
    )


def _measure(
    floor: bridge.Floor,
    obs: f.Observation,
    proposal: bytes,
    call: str,
    folder: Path | None = None,
) -> f.Trace:
    (command,) = f._read_json(proposal)
    check(
        command["function"]["name"] == f.ADD and command["id"] == call, "wrong dispatch"
    )
    action = f.Pose.model_validate(command["function"]["arguments"])
    pose = f.Measured(
        asset_id=action.asset_id,
        x=action.x,
        y=action.y,
        z=0.0,
        yaw=action.yaw or 0.0,
        pitch=0.0,
        roll=0.0,
    )
    scene = _wire({"id": floor.names[0] + "_0", "pose": pose.model_dump()})
    if folder is not None:
        with (folder / "scene.json").open("xb") as out:
            out.write(scene)
    immediate = _observe(scene, floor)
    actual = immediate.pose
    receipt = _wire(
        [
            {
                "tool_call_id": call,
                "output": {
                    "success": True,
                    "asset_id": actual.asset_id,
                    "object_id": immediate.instance_id,
                    "position": actual.model_dump(include={"x", "y", "z"}),
                    "rotation": actual.model_dump(include={"pitch", "roll", "yaw"}),
                    "has_geometry": True,
                },
            }
        ]
    )
    return f.Trace(
        observation=obs.pin,
        proposal=proposal,
        dispatch=proposal,
        receipts=receipt,
        origin="designer",
        subsequent=(),
        immediate=immediate,
        delivery=_observe(
            (folder / "scene.json").read_bytes() if folder else scene, floor
        ),
    )


def donor_window(source: api.Source, *, recorded: bytes | None = None) -> f.Window:
    """Reproduce the isolated reading-room instrument without any receiver input."""
    check(
        source.domain == "synthetic" and source.purpose == "D", "synthetic donor only"
    )
    obs, fit, raw = fixture(23, DONOR)
    call = "desk_first"
    proposal = _infer(raw, call) if recorded is None else recorded
    t = _measure(DONOR, obs, proposal, call)
    check(t.immediate.slots(obs) == fit.compute(obs, t.immediate), "donor readers")
    return f.Window(
        source=source,
        observations=(obs,),
        traces=(t,),
        completed=10,
        parent_u=digest(b"synthetic D baseline"),
    )


def _validate(tree: Path, stage: str, job: Job) -> tuple[Plan, int]:
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    from .entry_v2 import _pinned

    check(
        os.environ.get("SCENERSI_C_MODE") == "synthetic_cpu"
        and os.environ.get("CUDA_VISIBLE_DEVICES") == ""
        and os.environ["RELEASE_TREE"] == str(tree),
        "not an isolated C rehearsal",
    )
    ctrl = tree / "control"
    plan = Plan.decode(_pinned(ctrl / "PLAN.json", os.environ["C_PLAN_SHA"]))
    grant = Approval.decode(
        _pinned(ctrl / "APPROVAL.json", os.environ["C_APPROVAL_SHA"])
    )
    alloc = Allocation.decode(
        _pinned(ctrl / "ALLOCATION.json", os.environ["C_ALLOCATION_SHA"])
    )
    key = _pinned(tree.parent / "c_fixture_ed25519.pub", os.environ["C_TEST_KEY_SHA"])
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(
            bytes.fromhex(grant.signature_hex), grant.message()
        )
    except InvalidSignature as exc:
        raise ValueError("untrusted CPU grant") from exc
    index = c.ARMS.index(alloc.stage)
    reg = plan.registration
    check(
        grant.purpose == stage == "f1_c_" + alloc.stage.lower()
        and grant.plan == plan.pin
        and grant.allocation == alloc.pin
        and job == plan.jobs[index] == alloc.job
        and all(
            f.unique(tuple(getattr(j, k) for j in plan.jobs))
            for k in ("job", "run", "worker")
        )
        and plan.implementation == implementation()
        and reg.issued <= time.time_ns() < plan.expires_ns,
        "wrong C assignment",
    )
    window, bank = bridge.load(
        tree.parent / "donor",
        plan.donor_manifest,
        DONOR,
    )
    check(
        bank == plan.bank
        and len(window.traces) == 1
        and window
        == donor_window(bank.card.source, recorded=window.traces[0].proposal),
        "substituted card or unverified floor evidence",
    )
    check(
        reg == register(bank, reg.source, plan.seed, reg.issued, plan.lattice)
        and len(set(reg.sent)) == 4,
        "unmatched registration",
    )
    return plan.model_copy(update={"bank": bank}), index


def run(tree: Path, stage: str, job: Job) -> None:
    """One signed local call per stage. No network route, no production ledger."""
    from .entry_v2 import claim_once

    plan, index = _validate(tree, stage, job)
    reg = plan.registration
    obs = reg.observations[-1]
    payload = plan.bank.retrieve(reg.source, obs)
    check(payload is not None, "lost card")
    label = c.ARMS[index]
    request = c.inject(reg.original, reg.offset, label, payload)
    check(digest(request) == reg.sent[index], "send mismatch")
    ledger = tree.parent / "c_fixture_ledger"
    cohort = ledger / reg.pin
    check(
        cohort.resolve() == cohort and (ledger / "runs").resolve() == ledger / "runs",
        "linked rehearsal",
    )
    previous = _records(cohort, plan, index)
    elapsed = previous[-1].end if previous else reg.issued
    check(elapsed <= time.time_ns() < plan.expires_ns, "expired")
    claim_once(ledger / "runs", job.run, plan.pin)
    folder = claim_once(cohort, label, plan.pin)
    _write_arm(folder, plan, job, label, request)
    if index == 3:
        verdict = review_cohort(cohort, plan)
        with (cohort / "qualification.json").open("xb") as stream:
            stream.write(verdict.encode())


def _records(cohort: Path, plan: Plan, count: int) -> tuple[c.Arm, ...]:
    reg = plan.registration
    obs = reg.observations[-1]
    previous = []
    elapsed = reg.issued
    for i, arm in enumerate(c.ARMS[:count]):
        folder = cohort / arm
        check(
            folder.resolve() == folder
            and all(
                (folder / name).resolve() == folder / name
                for name in ("intent", "result.json", "request.bin", "scene.json")
            )
            and (folder / "intent").read_bytes() == plan.pin.encode(),
            "unrelated session",
        )
        prior = c.Arm.decode((folder / "result.json").read_bytes())
        previous_binding = digest((plan.jobs[i].run + plan.pin).encode())
        check(
            prior.arm == arm
            and prior.session == previous_binding
            and prior.cache == digest((previous_binding + "/cache").encode())
            and prior.rng == digest((previous_binding + "/rng").encode())
            and prior.log == digest((previous_binding + "/log").encode())
            and prior.job == plan.jobs[i]
            and prior.pre == obs.pin
            and elapsed <= prior.start <= prior.end < plan.expires_ns
            and prior.missing is None
            and prior.sent == (folder / "request.bin").read_bytes()
            and digest(prior.sent) == reg.sent[i]
            and prior.trace
            and prior.cost.calls == 1
            and prior.cost.tokens
            == len(encode(prior.trace.proposal))
            <= reg.budget.tokens
            and prior.cost.milliseconds
            == (prior.end - prior.start + 999999) // 1000000
            <= reg.budget.milliseconds
            and prior.trace.subsequent == ()
            and prior.trace.action(obs)
            and prior.trace.action(obs)[2] == "call_" + previous_binding[:24]
            and prior.trace
            == _measure(
                receiver(plan.lattice),
                obs,
                prior.trace.proposal,
                "call_" + previous_binding[:24],
            )
            and not prior.trace.harm(obs)
            and prior.trace.delivery
            == prior.trace.immediate
            == _observe((folder / "scene.json").read_bytes(), receiver(plan.lattice)),
            "unverified previous arm",
        )
        elapsed = prior.end
        previous.append(prior)
    return tuple(previous)


def review_cohort(cohort: Path, plan: Plan) -> c.Qualification:
    """Re-open all four actual requests and states, including the last arm."""
    check(cohort.name == plan.registration.pin, "wrong cohort")
    records = _records(cohort, plan, 4)
    cal = c.Calibration(
        registration=plan.registration, arms=records, completed=records[-1].end
    )
    return c.qualify(cal, plan.bank, encode)


def _write_arm(
    folder: Path, plan: Plan, job: Job, label: c.ArmName, request: bytes
) -> None:
    reg = plan.registration
    obs = reg.observations[-1]
    start = time.time_ns()
    check(start < plan.expires_ns, "expired before execution")
    binding = digest((job.run + plan.pin).encode())
    call = "call_" + binding[:24]
    with (folder / "request.bin").open("xb") as out:
        out.write(request)
    sent = (folder / "request.bin").read_bytes()
    check(sent == request, "send drift")
    trace = _measure(receiver(plan.lattice), obs, _infer(sent, call), call, folder)
    end = time.time_ns()
    cost = c.Budget(
        calls=1,
        tokens=len(encode(trace.proposal)),
        milliseconds=(end - start + 999999) // 1000000,
    )
    check(
        start <= end < plan.expires_ns
        and cost.tokens <= reg.budget.tokens
        and cost.milliseconds <= reg.budget.milliseconds
        and trace.action(obs)
        and not trace.harm(obs)
        and trace.immediate == trace.delivery
        and trace.delivery.slots(obs) == reg.fit.compute(obs, trace.delivery),
        "untrusted outcome or exceeded budget",
    )
    record = c.Arm(
        arm=label,
        job=job,
        start=start,
        end=end,
        pre=obs.pin,
        cache=digest((binding + "/cache").encode()),
        session=binding,
        rng=digest((binding + "/rng").encode()),
        log=digest((binding + "/log").encode()),
        sent=request,
        trace=trace,
        cost=cost,
        missing=None,
    )
    with (folder / "result.json").open("xb") as stream:
        stream.write(record.encode())
