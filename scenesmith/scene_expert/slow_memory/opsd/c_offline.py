"""Reserved C commands on a synthetic CPU fixture only. No SDK, model, or live grants."""

from __future__ import annotations

import itertools
import json
import os
import random
import re
import time
from pathlib import Path
from typing import Literal

from pydantic import Field

from ...memory import experience_v2 as api
from . import calibration_v2 as c
from . import fast_v2 as f
from .schema import Hash, Job, Nat, check, digest


class Plan(f.F1):
    mode: Literal["scenersi.f2.c.offline.1"]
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
TOOLS = _wire({"function": f.ADD, "asset": "laptop_display", "centers_cm": GRID})
TASK = b"Place the central laptop display for three laptops. Keep space for a four-tablet table, a headphone stand and wall access."
VIEWS = (
    b"top: empty 600x500 cm; wall strip y>=200",
    b"side: level floor; no overhead obstacles",
)
BUDGET = c.Budget(calls=1, tokens=256, milliseconds=5000)
CODEC = digest(b"offline lexical v1")
READERS = (digest(b"integer-centre-distance"), digest(b"polygon-clearance"))
RULE = api.Applicability(
    duty_class_sha=digest(b"synthetic-display-group"),
    relation="joint_fit",
    constraint_class_sha=digest(b"paired-displays-and-stand"),
    boundary_sha=digest(b"synthetic-floor-and-wall-strip"),
)


def _supports(items: tuple[int, int, int]) -> bool:
    count, width, depth = items
    return count * width < 2 * TABLE[0] and depth < 2 * TABLE[1]


def _fits(first: tuple[int, int], pair: tuple, polygon: bool) -> bool:
    # Half extents and usable item width are fixed before any arm is registered.
    if not _supports(TABLETS) or pair[0] not in GRID:
        return False
    shapes = ((*first, *TABLE), (*pair[0], *TABLE), (*pair[1], 24, 24))
    if polygon:
        from shapely.geometry import box

        region = box(-300, -250, 300, 200)
        items = [box(x - w, y - h, x + w, y + h) for x, y, w, h in shapes]
        return all(region.contains_properly(item) for item in items) and all(
            a.disjoint(b) for a, b in itertools.combinations(items, 2)
        )
    return all(
        abs(x) + w < 300 and -250 < y - h and y + h < 200 for x, y, w, h in shapes
    ) and all(
        abs(a[0] - b[0]) > a[2] + b[2] or abs(a[1] - b[1]) > a[3] + b[3]
        for a, b in itertools.combinations(shapes, 2)
    )


def feasible(point: tuple[int, int], polygon: bool) -> tuple[str, ...]:
    """Return complete alternatives, never a sum of independently feasible parts."""
    check(point in GRID, "outside synthetic lattice")
    return tuple(
        sorted(digest(_wire(pair)) for pair in OPTIONS if _fits(point, pair, polygon))
    )


def fixture(seed: int) -> tuple[f.Observation, c.Feasibility, bytes]:
    """Construct the one allowed public pre-state, without reading a donor."""
    context = _wire(
        {
            "seed": seed,
            "temperature": 0,
            "views": [v.decode() for v in VIEWS],
            "tools": json.loads(TOOLS),
            "budget": BUDGET.model_dump(),
        }
    )
    frame = digest(context)
    duty = digest(_wire(OPTIONS))
    cells = tuple(
        sorted(
            (
                digest(_wire(pair)),
                tuple(
                    (x / 100, y / 100, x / 100, y / 100)
                    for x, y in GRID
                    if _fits((x, y), pair, False)
                ),
            )
            for pair in OPTIONS
        )
    )
    fit = c.Feasibility(
        kind="synthetic-translation-v1",
        frame=frame,
        obligation=duty,
        tolerance=digest(b"contact-blocks"),
        asset="laptop_display",
        readers=READERS,
        cells=cells,
    )
    witnesses = api.WitnessPlan.from_verified(
        [k for k, _ in cells],
        generator_sha=fit.pin,
        tolerance_sha=fit.tolerance,
        obligation_sha=duty,
    )
    registry = f.Registry(
        protocol=f.VERSION,
        version=0,
        status="success",
        available_assets=("laptop_display", "tablet_display", "stand"),
    )
    images = tuple(map(digest, VIEWS))
    state = f.view_pin((), frame, 0, registry.pin, images)
    views = tuple(
        api.View(view=k, scene_version=0, state_sha=state, image_sha=v)
        for k, v in zip(("top", "side"), images, strict=True)
    )
    pre = api.Pre(
        schema=f.VERSION,
        role="furniture.designer",
        stage="furniture",
        phase="request_initial_design",
        prompt_sha=digest(TASK),
        tools_sha=digest(TOOLS),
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
        duty_sha=digest(b"central_display"),
        context=api.PublicContext(views=views, applicability=RULE),
    )
    obs = f.Observation(
        pre=pre,
        registry=registry,
        instances=(),
        witnesses=witnesses,
        pending=True,
        current=0,
        required_observation=False,
        program_equivalent=False,
    )
    return obs, fit, TASK + b"\n\n" + context


def register(
    bank: f.Bank, source: api.Source, seed: int, issued: int
) -> c.Registration | None:
    """Decline a non-transferable card before reserving any arm."""
    check(
        source.domain == "synthetic"
        and source.purpose == "C"
        and bank.card.source.domain == "synthetic",
        "CPU only",
    )
    obs, fit, base = fixture(seed)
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


def _observe(scene: bytes) -> f.Outcome:
    item = json.loads(scene)
    pose = f.Measured.model_validate(item["pose"])
    point = (round(100 * pose.x), round(100 * pose.y))
    check(
        point in GRID
        and (pose.x, pose.y) == tuple(v / 100 for v in point)
        and pose.asset_id == "laptop_display"
        and (pose.yaw, pose.pitch, pose.roll, pose.z) == (0.0, 0.0, 0.0, 0.0),
        "bad fixture pose",
    )
    state = digest(scene)
    reads = []
    for i, reader in enumerate(READERS):
        kept = feasible(point, bool(i))
        # The first footprint is in the central strip and supports three 32 x 24 cm items.
        target = abs(point[0]) <= 125 and point[1] == 0 and _supports(LAPTOPS)
        guards = f.Guards(
            collision=True,
            quantity=True,
            support=_supports(LAPTOPS),
            passage=point[1] + TABLE[1] < 200,
            constraints=abs(point[0]) + TABLE[0] < 300 and point[1] - TABLE[1] > -250,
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


def _execute(folder: Path, obs: f.Observation, sent: bytes, call: str) -> f.Trace:
    with (folder / "request.bin").open("xb") as out:
        out.write(sent)
    proposal = _infer((folder / "request.bin").read_bytes(), call)
    (command,) = json.loads(proposal)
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
    scene = _wire({"id": "display_0", "pose": pose.model_dump()})
    with (folder / "scene.json").open("xb") as out:
        out.write(scene)
    immediate = _observe(scene)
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
        delivery=_observe((folder / "scene.json").read_bytes()),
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
    check(
        reg == register(plan.bank, reg.source, plan.seed, reg.issued)
        and len(set(reg.sent)) == 4,
        "unmatched registration",
    )
    return plan, index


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
    previous = []
    elapsed = reg.issued
    for i, arm in enumerate(c.ARMS[:index]):
        folder = cohort / arm
        check(
            folder.resolve() == folder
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
            and elapsed <= prior.start <= prior.end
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
            and not prior.trace.harm(obs)
            and prior.trace.delivery
            == prior.trace.immediate
            == _observe((folder / "scene.json").read_bytes()),
            "unverified previous arm",
        )
        elapsed = prior.end
        previous.append(prior)
    check(elapsed <= time.time_ns() < plan.expires_ns, "expired")
    claim_once(ledger / "runs", job.run, plan.pin)
    folder = claim_once(cohort, label, plan.pin)
    start = time.time_ns()
    check(start < plan.expires_ns, "expired before execution")
    binding = digest((job.run + plan.pin).encode())
    trace = _execute(folder, obs, request, "call_" + binding[:24])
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
    if index == 3:
        cal = c.Calibration(registration=reg, arms=(*previous, record), completed=end)
        verdict = c.qualify(cal, plan.bank, encode)
        with (cohort / "qualification.json").open("xb") as stream:
            stream.write(verdict.encode())
