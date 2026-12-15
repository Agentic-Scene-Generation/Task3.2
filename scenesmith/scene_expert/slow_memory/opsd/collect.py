"""Freeze current-policy samples before allowing teacher access."""

from __future__ import annotations

from pathlib import Path
from typing import Iterator

from .schema import Assignment, Plan, Prompt, Sample, Step, check, digest, read


def prefixes(prompt: Prompt, generated: tuple[int, ...]) -> Iterator[str]:
    """Hash the effective prompt and exactly y[:j] before admitting y[j]."""
    state = prompt.pin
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


def check_native_mask(sample: Sample) -> None:
    """Do not claim observation supervision until the installed gate supports it."""
    from ...qwen4.score_adapter import action_field

    fields = {
        "verb": "tool",
        "object_id": "object",
        "x": "parameter",
        "y": "parameter",
        "yaw": "parameter",
    }
    for j, step in enumerate(sample.steps):
        if step.active:
            check(
                sample.observation_current
                and fields.get(action_field(sample.generated[:j])) == step.segment,
                "unsupported pre-token action field",
            )


def validate(plan: Plan, sample: Sample, index: int) -> None:
    """Validate a native attestation against the independent sampling plan."""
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
        check_native_mask(sample)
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
    validate(plan, s, index)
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
        validate(plan, s, i)
        check(s.pin == pins[i], "canonical seal")
    for keys in ((s.event for s in samples), (s.request for s in samples)):
        check(len(set(keys)) == len(samples), "event reuse")
    check(
        [s.sampled for s in samples] == sorted(s.sampled for s in samples),
        "sampling order",
    )
    return samples
