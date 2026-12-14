"""Run a real Agents SDK tool loop. Offline fixture results never qualify a service."""

from __future__ import annotations

import base64
import json
import time
from pathlib import Path

from .contract import ALIAS, require, sha
from .service import record


def images(folder: Path, render_sha: str, hashes: list[str]) -> list[str]:
    """Read immutable, ordered native views without image transformations."""
    from io import BytesIO

    from PIL import Image

    raw = (folder / "render_manifest.json").read_bytes()
    manifest = json.loads(raw)
    require(
        sha(raw) == render_sha
        and manifest["engine"] == "eevee"
        and manifest["resolution"] == 1536
        and manifest["taa_samples"] == 4
        and manifest["samples"] == 4
        and manifest["side"] == "production_default_corner"
        and manifest["render_sha256"]
        == dict(zip(("00_top.png", "01_side.png"), hashes, strict=True))
        and len(hashes) == len(set(hashes)) == 2,
        "view provenance or quality mismatch",
    )
    urls = []
    for name, pin in zip(("00_top.png", "01_side.png"), hashes, strict=True):
        data = (folder / name).read_bytes()
        require(sha(data) == pin, "missing or reordered view")
        with Image.open(BytesIO(data)) as image:
            require(
                image.format == "PNG" and image.size == (1536, 1536),
                "wrong native resolution",
            )
            image.verify()
        urls.append("data:image/png;base64," + base64.b64encode(data).decode())
    return urls


async def sdk_loop(
    output: Path,
    endpoint: str,
    urls: list[str],
    history: list[dict],
    prompt: str,
    trial: int,
) -> dict:
    """A genuine read-only tool, followed by a repair decision and terminal receipt."""
    from agents import (
        Agent,
        ModelSettings,
        OpenAIChatCompletionsModel,
        RunConfig,
        Runner,
        function_tool,
    )
    from openai import AsyncOpenAI, DefaultAsyncHttpxClient

    from scenesmith.agent_utils.thinking import chat_template_kwargs_from_effort
    from scenesmith.scene_expert.routing_dispatch import (
        async_dispatch_hooks,
        routed_invocation,
    )
    from scenesmith.utils.openai import ReasoningPersistenceAsyncOpenAIClient

    started = time.monotonic()
    executed = []
    hashes = [
        sha(base64.b64decode(url.split(",", 1)[1], validate=True)) for url in urls
    ]
    require(len(set(hashes)) == len(hashes) == 2, "two original observations required")

    @function_tool(failure_error_function=None)
    def verify_views(top: int, side: int) -> str:
        """Read the two supplied observations by zero-based top and side indices."""
        require(
            not executed and (top, side) == (0, 1),
            "wrong view indices or duplicate execution",
        )
        receipt = json.dumps(
            {"top": hashes[top], "side": hashes[side], "status": "verified"}
        )
        executed.append(receipt)
        return receipt

    async with AsyncOpenAI(
        api_key="local",
        base_url=endpoint,
        max_retries=0,
        timeout=630,
        http_client=DefaultAsyncHttpxClient(
            event_hooks=async_dispatch_hooks(), trust_env=False, timeout=630
        ),
    ) as client:
        model = OpenAIChatCompletionsModel(
            model=ALIAS,
            openai_client=ReasoningPersistenceAsyncOpenAIClient(client=client),
        )
        agent = Agent(
            name="View audit",
            model=model,
            tools=[verify_views],
            instructions=(
                "Review the last two observations, top then side. Use the available "
                "read-only verification tool once before deciding on a repair. "
                "After verification, return a concise public repair recommendation."
            ),
            model_settings=ModelSettings(
                tool_choice="auto",
                extra_body=chat_template_kwargs_from_effort("off", ALIAS),
            ),
        )
        content = [{"type": "input_text", "text": prompt}]
        content.extend(
            {"type": "input_image", "image_url": url, "detail": "auto"} for url in urls
        )
        with routed_invocation(
            output / "scene_000",
            stage="calibration",
            role="calibration",
            event=f"trial_{trial}",
        ) as decision:
            result = await Runner.run(
                agent,
                [*history, {"role": "user", "content": content}],
                run_config=RunConfig(tracing_disabled=True),
                max_turns=2,
            )
    require(
        len(executed) == 1
        and isinstance(result.final_output, str)
        and result.final_output.strip(),
        "missing execution or terminal decision",
    )
    app = output / "application_dispatch/calibration"
    rows = [json.loads(p.read_bytes()) for p in app.glob("*.dispatch.json")]
    journal = output / "q8_private"
    exchanges = []
    for row in rows:
        if row["decision_id"] == decision:
            rid = row["request_id"]
            exchanges.append(
                tuple(
                    json.loads((journal / f"{rid}.{kind}.bin").read_bytes())
                    for kind in ("request", "response")
                )
            )
    check_loop(exchanges, urls, executed[0], result.final_output)
    receipt = {
        "tool_loop_seconds": time.monotonic() - started,
        "retries": 0,
        "decision": decision,
        "trial": trial,
        "views": hashes,
        "executed": 1,
        "terminal": True,
        "answer_sha256": sha(result.final_output.encode()),
    }
    record(output / f"trial_{trial}.json", receipt)
    return receipt


def check_loop(exchanges: list, urls: list[str], receipt: str, final: str) -> None:
    """Prove automatic selection and exact public argument/result replay at the wire."""
    require(len(exchanges) == 2, "expected exactly two SDK turns")
    (first, action), (follow, stop) = sorted(
        exchanges, key=lambda pair: len(pair[0]["messages"])
    )
    messages = first["messages"]
    require(
        [
            p["image_url"]["url"]
            for p in messages[-1]["content"]
            if p["type"] == "image_url"
        ]
        == urls,
        "images changed in SDK transit",
    )
    require(
        first["tools"] == follow["tools"]
        and all(x.get("tool_choice", "auto") == "auto" for x in (first, follow)),
        "forced or changed tool",
    )
    choice = action["choices"][0]
    require(choice["finish_reason"] == "tool_calls", "missing automatic tool decision")
    (call,) = choice["message"]["tool_calls"]
    fn = call["function"]
    require(
        call["id"]
        and fn["name"] == "verify_views"
        and json.loads(fn["arguments"]) == {"top": 0, "side": 1},
        "wrong tool or parameters",
    )
    require(follow["messages"][:-2] == messages, "mutated prompt or history")
    assistant, tool = follow["messages"][-2:]
    (echo,) = assistant["tool_calls"]
    require(
        assistant["role"] == "assistant"
        and echo["id"] == call["id"]
        and echo["function"] == fn
        and tool["role"] == "tool"
        and tool["tool_call_id"] == call["id"]
        and tool["content"] == receipt,
        "wrong call ID or receipt",
    )
    end = stop["choices"][0]
    require(
        end["finish_reason"] == "stop"
        and not end["message"].get("tool_calls")
        and end["message"]["content"] == final,
        "missing terminal answer",
    )
