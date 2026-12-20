"""Two-stage cold visit. Only an independently signed continuation releases the pending SDK request."""

from __future__ import annotations

import asyncio
import os
import time

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

from control import (
    d_native,
    d_prefix,
    d_prepare,
    d_registered,
    d_render,
)
from control import (
    d_provider as dp,
)
from scenesmith.scene_expert.slow_memory.opsd import entry_v2 as e
from scenesmith.scene_expert.slow_memory.opsd import fast_v2 as f
from scenesmith.scene_expert.slow_memory.opsd.schema import check, digest


def origin(tree, plan, source, data):
    """Bind the original registration before consuming the prefix grant or starting any service."""
    site = dp.validate_site(plan, source, data)
    check(isinstance(site, dp.OriginSite), "wrong release version")
    doc = f._read_json(data)
    geometry = doc["geometry"]
    parent = d_registered.Parent(
        data, tree / "private", geometry["partner"], geometry["table"]
    )
    proof = doc["origin_review"]
    scene, assets = dp.restore(site, parent.root)
    check(
        proof["files"] == parent.files
        and proof["parent"] == digest(parent.initial_bytes)
        and proof["registry"] == digest(e._wire(dp.asset_rows(assets)))
        and plan.readers
        == tuple(
            digest((tree / "control" / p).read_bytes())
            for p in ("d_read_sat.py", "d_read_poly.py")
        )
        and proof["inventory"] == d_render._inventory(scene),
        "unverified origin inputs",
    )
    # Detached frozen images from the PI's empty-parent preflight, indexed in camera order.
    views = tree / "private" / "origin_views"
    check(views.resolve(strict=True) == views, "unbound parent view directory")
    urls = d_render.vision.render_urls(views)
    check(d_render.vision.media(urls) == proof["views"], "unverified origin views")
    check(
        set(proof["assets_required_for_protection"]) <= set(site.visible),
        "unverified protected asset",
    )
    parent.review_reserve_ms = proof["review_reserve_ms"]
    check(
        type(parent.review_reserve_ms) is int
        and 0 < parent.review_reserve_ms < plan.budget.milliseconds,
        "no predeclared signing budget",
    )
    return parent


def verify_continuation(raw, material, key, now):
    """Verify the distinct continuation domain and the exact pre-forward material."""
    doc = f._read_json(raw)
    check(
        set(doc) == {"material", "signature_hex"}
        and e._wire(doc["material"]) == e._wire(material)
        and now < material["deadline_ns"],
        "foreign or expired continuation",
    )
    try:
        Ed25519PublicKey.from_public_bytes(key).verify(
            bytes.fromhex(doc["signature_hex"]),
            b"SceneRSI/cold.3/continue\0" + e._wire(material),
        )
    except InvalidSignature as error:
        raise ValueError("untrusted continuation") from error


async def signed_session(
    cap,
    source,
    data,
    runtime,
    parent,
    receipt,
    key,
    inbox,
    ownership,
):
    """Keep the full global journal. Only the qualified suffix enters the D extraction window."""
    from agents import SQLiteSession

    check(
        parent.draft == data
        and parent.text == source
        and cap.plan.schema_id == "scenersi.f2.cold.3"
        and cap.plan.inputs == digest(data)
        and cap.launch == digest(e._wire(receipt))
        and not cap.rehearsal
        and runtime._transport is None,
        "unbound prefix transport",
    )
    recovery = getattr(cap, "recovery", None)
    check((cap.plan.kind == "f1_d_recover") == (recovery is not None), "wrong visit purpose")
    bridge = d_native.Bridge(cap, runtime)
    cap.prefix_only = True
    service_pin = ownership()
    session = SQLiteSession(cap.plan.job.run, db_path=cap.private / "session.sqlite")

    def activate(journal):
        check(
            cap.prefix_only
            and len(cap.requests) == journal.locked_turn
            and cap.spent == journal.spent,
            "prefix clock drift",
        )
        record = journal.blobs.json(journal.frame)
        result = journal.turns[-1]["opportunity"]
        draft = parent.projected(record, result)
        prepared, programs, _ = d_prepare.build(draft, parent.root)
        site = dp.Site.model_validate_json(e._wire(f._read_json(prepared)["site"]))
        check(
            result["projected"] == digest(draft)
            and list(programs) == result["effective_readers"]
            and set(site.duty.candidates) == set(result["options"]),
            "effective view drift",
        )
        cap._save("effective_draft.json", draft)
        runtime.readers = {
            k: dp.prepared_reader(parent.root, site, k, v) for k, v in programs.items()
        }
        runtime.site = site
        cap.reader_pins = tuple(programs)
        runtime.decision_start = cap.snapshot().pin
        cap.prefix_only = False

    async def approval(journal, request):
        issued = time.time_ns()
        check(
            journal.scope["deadline_ns"] - issued >= parent.review_reserve_ms * 10**6,
            "insufficient signing time",
        )
        prefix_pin, allocation_pin, _ = cap.prefix_authority
        material = {
            "release": cap.plan.pin,
            "prefix_grant": prefix_pin,
            "allocation": allocation_pin,
            "issued_ns": issued,
            "review_reserve_ms": parent.review_reserve_ms,
            "assignment": cap.plan.assignment.pin,
            "job": cap.plan.job.model_dump(),
            "process": os.getpid(),
            "service": service_pin,
            "session": session.session_id,
            "decision": journal.session.decision,
            "checkpoint": journal.first,
            "scope": digest(e._wire(journal.scope)),
            "k0": journal.locked_turn,
            "request": digest(request.content),
            "remaining": journal.seal["remaining"],
            "deadline_ns": journal.scope["deadline_ns"],
            "readers": list(cap.reader_pins),
        }
        if recovery is not None:
            recovery.pending(request, journal)
            material["recovery"] = recovery.continuation()
        encoded = e._wire(material)
        # Write complete bytes before publishing the ready marker to the external signer.
        cap._save("continue_request.json", encoded)
        cap._save("continue_ready.sha256", digest(encoded).encode())

        while not inbox.exists():
            delay = (material["deadline_ns"] - time.time_ns()) / 1e9
            if delay <= 0:
                raise TimeoutError("continuation expired unsent")
            await asyncio.sleep(min(delay, 0.25))
        check(
            inbox.resolve(strict=True) == inbox and inbox.is_file(),
            "invalid grant file",
        )
        raw = inbox.read_bytes()
        verify_continuation(raw, material, key, time.time_ns())
        check(
            ownership() == service_pin
            and session.session_id == journal.scope["session"],
            "ownership drift",
        )
        cap._save("continuation_grant.json", raw)
        verified = time.time_ns()
        cap._save(
            "approval_timing.json",
            e._wire(
                {
                    "issued_ns": issued,
                    "verified_ns": verified,
                    "elapsed_ms": (verified - issued) / 1e6,
                    "remaining_ms": (material["deadline_ns"] - verified) / 1e6,
                }
            ),
        )
        return journal.first

    try:
        check(not await session.get_items(), "nonempty cold session")
        if recovery is not None:
            runtime._transport = recovery.transport(ownership, service_pin)
        journal = await d_prefix.drive(
            runtime,
            parent,
            cap,
            cap.plan.budget,
            parent.seed,
            session,
            approval,
            receipt,
            bridge=bridge,
            activate=activate,
        )
        if not journal.first:
            cap.incomplete = journal.stopped or "NO_OPPORTUNITY"
            cap._save(
                "local_view.json",
                e._wire(
                    {
                        "status": cap.incomplete,
                        "k0": None,
                        "requests": len(cap.requests),
                    }
                ),
            )
            return {}
        check(
            journal.closed
            and journal.spent == cap.spent
            and cap.terminal
            and len(journal.turns) == len(cap.requests),
            "incomplete global ledger",
        )
        cap.snapshot()
        await runtime.deliver(cap.transition)
        cap.snapshot()
        views = []
        deliveries = {}
        for i, tr in enumerate(cap.traces):
            k = cap.trace_turns[i]
            views.append(
                {
                    "global": k,
                    "local": k - journal.locked_turn,
                    "trace": i,
                    "instant": tr.immediate.pin if tr.immediate else None,
                }
            )
            if tr.immediate:
                out = bridge.read(i, "delivery")
                if out:
                    deliveries[i] = (
                        out,
                        tuple(
                            w for w in cap.writes if w.version > tr.immediate.version
                        ),
                    )
                    views[-1]["delivery"] = out.pin
        cap._save(
            "local_view.json",
            e._wire(
                {
                    "status": "RETURNED",
                    "k0": journal.locked_turn,
                    "requests": len(cap.requests),
                    "events": views,
                    "request_map": [
                        {
                            "global": i,
                            "local": i - journal.locked_turn
                            if i >= journal.locked_turn
                            else None,
                            "request": row["request"],
                            "request_id": journal.blobs.json(row["dispatch"])[
                                "request_id"
                            ],
                            "callbacks": [
                                {
                                    "call_id": x["call"]["id"],
                                    "role": x["role"],
                                    "receipt": x["output"],
                                    "before": x["before"],
                                    "after": x["after"],
                                }
                                for x in row["callbacks"]
                            ],
                        }
                        for i, row in enumerate(journal.turns)
                    ],
                }
            ),
        )
        return deliveries
    except BaseException:
        cap.interrupt()
        raise
    finally:
        session.close()
        if recovery is not None:
            runtime._transport = None
