"""Isolated OPSD intake. Does not route through the official evaluation launcher."""

from pathlib import Path
from typing import Any, Literal

from .schema import Assignment, Hash, Observation, Record, Step, Token, check, digest
from .sources import Audit, NAMESPACE


def prepare_designer(
    root: Path,
    roster: tuple[Assignment, ...],
    selected: Assignment,
    audit: Audit,
    audit_pin: str,
    roots: set[str],
    owner: Any,
) -> tuple[Any, str]:
    """Bind the original description to a fresh native furniture agent before dispatch."""
    from scenesmith.furniture_agents.stateful_furniture_agent import (
        StatefulFurnitureAgent,
    )

    check(
        audit.pin == audit_pin
        and selected in roster
        and selected.task.namespace == NAMESPACE
        and roots
        and {a.task.shell for a in roster} <= roots,
        "unassigned intake",
    )
    description = audit.intake(root, roster, roots)[selected.pin]
    check(
        isinstance(owner, StatefulFurnitureAgent)
        and owner.scene.text_description == description
        and owner.context_image_path is None,
        "wrong scene context",
    )
    from ...qwen4.contract import ALIAS

    check(owner.cfg.openai.model == ALIAS, "non-Q8 designer")
    tools = owner._create_designer_tools()
    check(len({t.name for t in tools}) == len(tools) == 13, "designer registry")
    designer = owner._create_designer_agent(tools)
    instruction = owner.prompt_registry.get_prompt(
        prompt_enum=owner._get_initial_design_prompt_enum(),
        **owner._get_initial_design_prompt_kwargs(),
    )
    check(description in instruction, "original description changed")
    return designer, instruction


class OfflineAction(Record):
    """Non-trainable witness, incompatible with the native Sample format."""

    purpose: Literal["opsd_offline_control"]
    assignment: Hash
    audit: Hash
    request: Hash
    arguments: Hash
    generated: tuple[Token, ...]
    steps: tuple[Step, ...]
    executed: Literal[False]


def capture_offline(
    root: Path,
    roster: tuple[Assignment, ...],
    selected: Assignment,
    audit: Audit,
    audit_pin: str,
    roots: set[str],
    raw: bytes,
    arguments: bytes,
    snapshot: Observation,
    tokenizer: Path,
) -> OfflineAction:
    """Check a captured SDK move against its request. Never replay or seal a write."""
    import json
    import math
    from tokenizers import Tokenizer
    from ..repair_wire import _read_json
    from ...qwen4.score_adapter import TOKENIZER
    from ...prospective_sources import verified_bytes
    from .collect import gate_steps
    from ...qwen4.contract import ALIAS

    request = _read_json(raw)
    check(
        audit.pin == audit_pin
        and selected in roster
        and selected.task.namespace == NAMESPACE
        and {a.task.shell for a in roster} <= roots,
        "capture identity",
    )
    description = audit.intake(root, roster, roots)[selected.pin]
    tools = {t["function"]["name"] for t in request["tools"]}
    messages = request["messages"]
    check(
        request["model"] == ALIAS
        and len(tools) == len(request["tools"]) == 13
        and {"observe_scene", "move_furniture_tool"} <= tools
        and any(
            m["role"] == "user"
            and isinstance(m.get("content"), str)
            and description in m["content"]
            for m in messages
        )
        and json.dumps(messages).count("data:image/png;base64,") == 2,
        "unbound capture",
    )
    values = _read_json(arguments)
    check(
        set(values) == {"object_id", "x", "y", "yaw"}
        and values["object_id"] in snapshot.visible_ids
        and snapshot.current_version == snapshot.observed_version
        and all(
            type(values[k]) in (float, int) and math.isfinite(values[k])
            for k in ("x", "y", "yaw")
        ),
        "invalid offline move",
    )
    text = "</think>\n\n<tool_call>\n<function=move_furniture_tool>\n"
    for key in ("object_id", "x", "y", "yaw"):
        text += f"<parameter={key}>\n{values[key]}\n</parameter>\n"
    tok = Tokenizer.from_buffer(verified_bytes(tokenizer / "tokenizer.json", TOKENIZER))
    ids = tuple(
        tok.encode(text + "</function>\n</tool_call>", add_special_tokens=False).ids
    )
    steps = gate_steps(digest(raw), ids, snapshot, tokenizer)
    check(
        {s.field for s in steps if s.active} == {"verb", "object_id", "x", "y", "yaw"},
        "missing active field",
    )
    return OfflineAction(
        purpose="opsd_offline_control",
        assignment=selected.pin,
        audit=audit_pin,
        request=digest(raw),
        arguments=digest(arguments),
        generated=ids,
        steps=steps,
        executed=False,
    )
