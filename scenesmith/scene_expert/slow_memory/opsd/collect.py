"""Freeze current-policy samples before allowing teacher access."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .schema import (
    Assignment,
    Observation,
    Plan,
    Prompt,
    Sample,
    Step,
    check,
    digest,
    read,
)


def prefixes(prompt: Prompt, generated: tuple[int, ...]) -> Iterator[str]:
    """Hash the effective prompt and exactly y[:j] before admitting y[j]."""
    yield from _prefix_chain(prompt.pin, generated)


def _prefix_chain(state: str, generated: tuple[int, ...]) -> Iterator[str]:
    for token in generated:
        yield state
        state = digest(bytes.fromhex(state) + token.to_bytes(4, "little"))


def select(steps: tuple[Step, ...], observed: bool) -> tuple[int, ...]:
    """Consume pre-token controller states. Never reopen a broken semantic prefix."""
    mask = []
    stopped = False
    for j, step in enumerate(steps):
        action = step.segment in ("tool", "object", "parameter", "observe")
        if step.segment in ("invalid", "unseen", "forced") or (
            action and not observed and step.segment != "observe"
        ):
            stopped = True
        check(not step.active or (action and not stopped), "unsafe action gate")
        if step.active and len(mask) < 128:
            mask.append(j)
    return tuple(mask)


def schedule(plan: Plan) -> list[tuple[Assignment, str]]:
    """Preserve independent pre-registration order."""
    return [
        (a, d) for a in plan.roster if a.role == plan.sampling_role for d in a.decisions
    ]


def gate_steps(
    prompt_pin: str, generated: tuple[int, ...], snapshot: Observation, tokenizer: Path
) -> tuple[Step, ...]:
    """Replay the service grammar using only the public pre-decision snapshot and y[:j]."""
    from ...qwen4.score_adapter import ActionContext, action_gate

    context = ActionContext.from_tokenizer(
        tokenizer,
        list(snapshot.visible_ids),
        snapshot.observed_version,
        snapshot.current_version,
        role="furniture/designer",
    )
    fields = {
        "verb": "tool",
        "object_id": "object",
        "x": "parameter",
        "y": "parameter",
        "yaw": "parameter",
    }
    steps = []
    # No prefix can be open before a tool start or after a tool end. Avoid
    # materializing long reasoning prefixes once per token in those regions.
    opened = closed = False
    for j, prefix in enumerate(_prefix_chain(prompt_pin, generated)):
        field, legal = (
            action_gate(generated[:j], context) if opened and not closed else (None, ())
        )
        opened |= generated[j] == 248058
        closed |= generated[j] == 248059
        # The action_gate is pre-token. Structural delimiters are never labels.
        active = field is not None and generated[j] in legal
        support = digest(b"".join(i.to_bytes(4, "little") for i in legal))
        steps.append(
            Step(
                prefix=prefix,
                support=support,
                active=active,
                segment=fields[field] if active else "format",
                field=field if active else None,
                legal=legal if active else (),
            )
        )
    return tuple(steps)


def check_native_mask(sample: Sample, tokenizer: Path | None = None) -> None:
    """Require the frozen Worker snapshot and exact position coverage, not a selected subset."""
    obs = sample.observation
    check(
        tokenizer is not None
        and obs is not None
        and sample.observation_current
        and obs.current_version == obs.observed_version
        and len(sample.prompt.views) == 2,
        "missing current observation",
    )
    expected = gate_steps(sample.prompt.pin, sample.generated, obs, tokenizer)
    check(len(expected) == len(sample.steps), "incomplete gate")
    for a, b in zip(sample.steps, expected, strict=True):
        check(
            a.active == b.active
            and a.support == b.support
            and a.prefix == b.prefix
            and (not a.active or a == b),
            "unsupported pre-token action field",
        )
    check(sample.mask == select(expected, True), "missing action positions")


def validate(plan: Plan, sample: Sample, index: int, root: Path | None = None) -> None:
    """Validate a native attestation against the independent sampling plan."""
    check(0 <= index < len(schedule(plan)), "unscheduled index")
    task, decision = schedule(plan)[index]
    check(
        (sample.plan, sample.job, sample.policy, sample.task, sample.decision)
        == (plan.pin, plan.job, plan.policy.pin, task.task.pin, decision),
        "stale sampling identity",
    )
    if plan.purpose == "opsd_rollout":
        from ...qwen4 import score_adapter as adapter

        check(
            plan.policy.controller == digest(Path(adapter.__file__).read_bytes())
            and plan.policy.tokenizer == adapter.TOKENIZER
            and plan.policy.engine == adapter.SERVER_SHA,
            "unverified score adapter",
        )
        from .sources import verify_sources

        check(root is not None, "missing private mount")
        verify_sources(root, plan)
        check_native_mask(sample, root / "q4_processor/tokenizer-compat")
    check(plan.start <= sample.sampled < plan.expiry, "sample window")
    check(
        len(sample.generated) == len(sample.steps)
        and len(sample.prompt.ids) + len(sample.generated) <= 32768,
        "token coverage",
    )
    check(
        not sample.observation_current or len(sample.prompt.views) == 2,
        "missing observation",
    )
    check(
        all(
            step.prefix == pin
            for step, pin in zip(
                sample.steps, prefixes(sample.prompt, sample.generated), strict=True
            )
        ),
        "student prefix",
    )
    check(
        sample.mask == select(sample.steps, sample.observation_current), "mask mismatch"
    )


def seal(
    root: Path, plan: Plan, sample_bytes: bytes, worker_sha: str, index: int, now: int
) -> Sample:
    """Exclusive, private seal from separately attested Worker token bytes."""
    from ..repair_wire import _read_json

    check(digest(sample_bytes) == worker_sha, "sample digest")
    _read_json(sample_bytes)
    s = Sample.model_validate_json(sample_bytes)
    check(s.wire() == sample_bytes, "noncanonical sample")
    validate(plan, s, index, root)
    check(s.sampled <= now < plan.expiry, "expired collection")
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    if index:
        check((root / f"{index-1}.student").is_file(), "order")
    with (root / f"{index}.student").open("xb") as out:
        out.write(sample_bytes)
    return s


def reload_samples(root: Path, plan: Plan, pins: tuple[str, ...]) -> tuple[Sample, ...]:
    """Reopen the complete frozen batch, including NOOP replies."""
    check(len(pins) == len(schedule(plan)), "missing registered decision")
    samples = tuple(
        read(root / f"{i}.student", pin, Sample) for i, pin in enumerate(pins)
    )
    for i, s in enumerate(samples):
        validate(plan, s, i, root)
        check(s.pin == pins[i], "canonical seal")
    for keys in ((s.event for s in samples), (s.request for s in samples)):
        check(len(set(keys)) == len(samples), "event reuse")
    check(
        [s.sampled for s in samples] == sorted(s.sampled for s in samples),
        "sampling order",
    )
    return samples
