"""One Responses API connectivity check using the project's Astra defaults."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import time

from .responses_wire import BASE, INCLUDE, MODEL, decode, validate_body


def check(key: str) -> dict:
    """Send one public test question and return a redacted connection receipt."""
    import httpx
    from openai import OpenAI

    body = dict(
        model=MODEL,
        input="What is the capital of France? Answer in one short sentence.",
        store=False,
        parallel_tool_calls=False,
        reasoning={"effort": "medium"},
        include=INCLUDE,
        max_output_tokens=1024,
    )
    validate_body(body, 1024)
    start = time.perf_counter()
    with httpx.Client(trust_env=False, follow_redirects=False) as http:
        with OpenAI(base_url=BASE, api_key=key, max_retries=0, timeout=60,
                    http_client=http) as client:
            response = client.responses.with_raw_response.create(**body)
            result = response.parse().model_dump(mode="json")
            text, calls, usage = decode(body, result)
            if calls:
                raise ValueError("unexpected tool response")
            return dict(
                endpoint=BASE,
                deployment=MODEL,
                returned_model=result["model"],
                response_id=result["id"],
                request_id=response.headers.get("x-request-id"),
                http_status=response.status_code,
                status=result["status"],
                answer=text,
                input_tokens=usage[0],
                output_tokens=usage[1],
                cached_tokens=usage[2],
                total_tokens=usage[0] + usage[1],
                elapsed_seconds=round(time.perf_counter() - start, 3),
                timestamp=time.time(),
                attempts=1,
            )


def main() -> int:
    """Read credentials from the environment or a local file, never from argv."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--receipt", type=Path)
    args = parser.parse_args()
    if args.receipt and args.receipt.exists():
        parser.error("receipt already exists; review it before making another request")
    key = (args.key_file.read_text("utf-8-sig").strip() if args.key_file
           else os.environ.get("SCENERSI_B_ASTRA_KEY", "").strip())
    if not key:
        parser.error("set SCENERSI_B_ASTRA_KEY or pass --key-file")
    try:
        receipt = check(key)
    except Exception as error:
        # Provider exception strings can contain response bodies or credentials.
        failure = dict(error=type(error).__name__, status=getattr(error, "status_code", None),
                       request_id=getattr(error, "request_id", None), deployment=MODEL,
                       attempts=1)
        print(json.dumps(failure, ensure_ascii=False))
        return 1
    if args.receipt:
        args.receipt.parent.mkdir(parents=True, exist_ok=True)
        with args.receipt.open("x", encoding="utf-8") as stream:
            json.dump(receipt, stream, ensure_ascii=False, indent=2)
    print(json.dumps(receipt, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
