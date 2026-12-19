"""Single-host CPU probe recorder. Local SQLite only, no production authority."""

from __future__ import annotations

import json
import math
import multiprocessing as mp
import os
import random
import sqlite3
import time
from dataclasses import asdict, dataclass, replace
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

import numpy as np

from . import bf16_readonly as ro, bf16_runtime as rt, binding_v2 as b
from .contract import digest, require, sha
from .designer_reply import Decoder, FullReply
from .native_history import Execution, NativeReply


@dataclass(frozen=True)
class Slot:
    """One constrained digit in a self-made reply, never a natural R completion."""

    prefix: bytes
    suffix: bytes
    seed: int

    def pin(self) -> str:
        """Bind the scaffold and random stream before looking at any scores."""
        return digest(["cpu-digit-v1", sha(self.prefix), sha(self.suffix), self.seed])


def _rows(blobs: tuple[bytes, ...]) -> tuple[np.ndarray, ...]:
    arrays = tuple(np.frombuffer(z, dtype=np.float32) for z in blobs)
    require(arrays and all(z.shape == (rt.V,) and np.isfinite(z).all() for z in arrays),
            "raw tensor")
    return arrays


def _serve(pipe: Connection, path: Path, root: Path, plan: ro.Reservation,
           grant: rt.CardGrant, empty: b.FrozenSource, slot: Slot | FullReply) -> None:
    # No torch, model object or returned ScoreStream enters the recording process.
    db = sqlite3.connect(path, timeout=15)
    db.execute("PRAGMA synchronous=FULL")
    db.execute("CREATE TABLE IF NOT EXISTS intent (id TEXT PRIMARY KEY, plan TEXT, pid INTEGER)")
    db.execute("CREATE TABLE IF NOT EXISTS evidence (id TEXT PRIMARY KEY, intent TEXT, "
               "kind TEXT, pin TEXT, raw TEXT, pid INTEGER)")
    key = plan.key()
    owner = False
    needs_execution = isinstance(slot, NativeReply) and slot.capture is not None and slot.capture.ledger is not None
    executed = False
    drawn = None
    decoder = None
    caches: set[str] = set()
    step = 0
    modes = (("student", "incremental"), ("student", "forced"),
             ("teacher", "incremental"), ("teacher", "forced"))

    def save(request: str, kind: str, pin: str, raw: str) -> None:
        db.execute("INSERT INTO evidence VALUES (?,?,?,?,?,?)",
                   (request, key, kind, pin, raw, os.getpid()))

    try:
        pipe.send(os.getpid())
        while True:
            op, args = pipe.recv()
            if op == "stop":
                return
            now = int(time.time())
            if op == "claim":
                require(args == (key,) and plan.start <= now < plan.expiry, "invalid claim")
                with db:
                    first = db.execute("INSERT OR IGNORE INTO intent VALUES (?,?,?)",
                                       (key, plan.pin(), os.getpid())).rowcount == 1
                owner = owner or first
                pipe.send(first)
                continue
            require(owner and plan.start <= now < plan.expiry, "inactive recorder")
            if op == "receipt":
                row = db.execute("SELECT pin FROM evidence WHERE id=? AND intent=?", (*args, key)).fetchone()
                pipe.send(row[0] if row else "")
                continue
            if op == "begin":
                prompt, view, cache = args
                require(isinstance(slot, FullReply) and decoder is None and drawn is None
                        and view.inserted == () and view.layout.reply_coordinates == ()
                        and plan.sampling_sha == slot.pin() and plan.source == empty.pin()
                        and plan.grant == grant.pin() and prompt.receiver == grant.receiver
                        and prompt.images == empty.images and prompt.wire == view.wire
                        and prompt.request == digest([plan.pin(), "draw", ro._layout(view)]),
                        "invalid full request")
                names = slot.context(empty, plan.history, plan.terminal)
                vocab = b.FrozenVocabulary(root)
                origins = slot.origins(vocab, view, empty)
                decoder = Decoder(slot, vocab, names, len(view.prompt), plan.max_tokens)
                pipe.send(True)
                continue
            if op == "token":
                position, prefix_pin, blobs = args
                require(decoder is not None and drawn is None, "generation state")
                row, = _rows(blobs)
                token, done = decoder.step(position, prefix_pin, row)
                if isinstance(slot, NativeReply) and (done or len(decoder.ids) == decoder.limit):
                    partial = vocab.decode(tuple(decoder.ids))
                    label = slot.classify(partial, tuple(decoder.ids), vocab, names)
                    event = [partial.decode(), decoder.trace, origins, label]
                    with db:
                        save(prompt.request + "-attempt", "native_attempt", digest(event),
                             json.dumps(event, separators=(",", ":")))
                    require(label == "SINGLE_ADD", "native outcome " + label)
                if not done:
                    pipe.send((token, None))
                    continue
                raw = decoder.raw()
                drawn = ro.Draw(prompt.request, now, cache, view, tuple(decoder.ids), raw, prompt.receiver)
                caches.add(cache)
                _, ctx, read = ro.bind_draw(plan, grant, empty, drawn, vocab)
                trace = tuple(decoder.trace)
                with db:
                    save(prompt.request, "draw", drawn.pin(), digest(trace))
                    save(read.sample, "sample", read.pin(), sha(raw))
                    save(digest([prompt.request, "origins"]), "origins", digest([origins, trace]),
                         json.dumps([origins, trace], separators=(",", ":")))
                indices = ctx.mask()
                require(len(indices) <= slot.max_selected, "selected row budget")
                require(all(trace[i][3] > 1 and trace[i][2] in grant.fields for i in indices),
                        "grammar-only supervision")
                pipe.send((token, drawn))
                continue
            if op == "draw":
                prompt, view, cache, prefix, blobs = args
                require(isinstance(slot, Slot) and drawn is None and plan.sampling_sha == slot.pin()
                        and plan.source == empty.pin() and empty.reply == b""
                        and plan.grant == grant.pin() and prompt.receiver == grant.receiver
                        and prompt.images == empty.images and prompt.wire == view.wire
                        and prompt.request == digest([plan.pin(), "draw", ro._layout(view)]),
                        "wrong sampler input")
                vocab = b.FrozenVocabulary(root)
                require(prefix == vocab.encode(slot.prefix.decode()), "wrong sampling prefix")
                z, = _rows(blobs)
                # Hash the full output before selecting the ten allowed decimal tokens.
                raw_pin = sha(blobs[0])
                site = len(prefix)
                values = [float(z[vocab.encode(str(i))[0]]) for i in range(10)]
                weights = [math.exp(x - max(values)) for x in values]
                token = random.Random(slot.seed).choices(range(10), weights=weights)[0]
                raw = slot.prefix + str(token).encode() + slot.suffix
                ids = vocab.encode(raw.decode())
                require(ids[:len(prefix)] == prefix and ids[len(prefix)] == vocab.encode(str(token))[0],
                        "digit boundary")
                drawn = ro.Draw(prompt.request, now, cache, view, ids, raw, prompt.receiver)
                caches.add(cache)
                _, ctx, read = ro.bind_draw(plan, grant, empty, drawn, vocab)
                with db:
                    save(prompt.request, "draw", drawn.pin(), raw_pin)
                    save(read.sample, "sample", read.pin(), sha(raw))
                pipe.send(drawn)
                continue
            if op == "executed":
                receipt, = args
                require(needs_execution and not executed and drawn is not None
                        and isinstance(receipt, Execution), "unexpected execution")
                try:
                    receipt.check(drawn.pin(), drawn.raw, names)
                    executed = True
                finally:
                    body = [asdict(receipt), executed]
                    with db:
                        save(drawn.request + "-execution", "execution", digest(body), json.dumps(body))
                        if slot.capture.journal is not None:
                            from .native_attribution import Sample, record

                            sample = Sample(drawn.request, drawn.pin(), drawn.raw, trace, indices)
                            link = record(path.with_name("transition.json"), slot.capture,
                                          sample, receipt)
                            save(drawn.request + "-attribution", "attribution",
                                 digest(link), json.dumps(link))
                pipe.send(True)
                continue
            require(not needs_execution or executed, "missing executed action")
            require(op == "score" and drawn is not None and step < len(modes), "unexpected tap")
            meta, blobs = args
            arm, mode = modes[step]
            indices = ctx.mask()
            require(not meta.logits and meta.receiver == drawn.receiver and meta.ids == drawn.ids
                    and meta.cache not in caches and meta.origin == "synthetic-raw-fp32-causal"
                    and (meta.arm, meta.mode) == (arm, mode)
                    and meta.request == digest([drawn.request, drawn.pin(), read.pin(),
                                                arm, mode, indices, ro._layout(meta.observed)])
                    and len(blobs) == len(indices)
                    and meta.positions == tuple(len(meta.observed.prompt) + i - 1 for i in indices),
                    "tap mismatch")
            caches.add(meta.cache)
            if arm == "student" and decoder is not None:
                require(all(sha(blob) == decoder.trace[i][4]
                            for i, blob in zip(indices, blobs, strict=True)), "generation logit drift")
            elif arm == "student":
                require(site in indices and sha(blobs[indices.index(site)]) == raw_pin,
                        "sampled logit drift")
            pin = replace(meta, logits=_rows(blobs)).pin()
            with db:
                save(meta.request, arm + "-" + mode, pin, digest([sha(z) for z in blobs]))
            step += 1
            pipe.send(True)
    except EOFError:
        return
    except Exception as exc:
        pipe.send(("rejected", type(exc).__name__, str(exc)))
    finally:
        db.close()
        pipe.close()


class Recorder:
    """Spawn a short-lived independent recorder and atomically reserve a local intent."""

    def __init__(self, path: Path, root: Path, plan: ro.Reservation, grant: rt.CardGrant,
                 empty: b.FrozenSource, slot: Slot | FullReply) -> None:
        ctx = mp.get_context("spawn")
        self.pipe, other = ctx.Pipe()
        self.process = ctx.Process(target=_serve, args=(other, path, root, plan, grant, empty, slot))
        self.process.start()
        other.close()
        self.pid = self._receive()
        require(self.pid == self.process.pid and self.pid != os.getpid(), "recorder pid")

    def _receive(self) -> Any:
        require(self.pipe.poll(60), "recorder timeout")
        value = self.pipe.recv()
        if isinstance(value, tuple) and value[0] == "rejected":
            raise ValueError(value[2])
        return value

    def _rpc(self, op: str, *args: Any) -> Any:
        self.pipe.send((op, args))
        return self._receive()

    def now(self) -> int:
        """Return Unix seconds."""
        return int(time.time())

    def claim(self, key: str) -> bool:
        """A durable intent survives a killed reader, even before the first tensor."""
        return self._rpc("claim", key)

    def receipt(self, request: str) -> str:
        """Fetch only a committed receipt from this reservation."""
        return self._rpc("receipt", request)

    def draw(self, prompt: ro.Prompt, view: b.Expansion, cache: str,
             prefix: tuple[int, ...], blobs: tuple[bytes, ...]) -> ro.Draw:
        """Sample only after receiving the unmodified head output."""
        return self._rpc("draw", prompt, view, cache, prefix, blobs)

    def executed(self, receipt: Execution) -> None:
        """Verify one callback against the recorded, unchanged single ADD before scoring."""
        require(self._rpc("executed", receipt) is True, "execution receipt")

    def score(self, meta: ro.Reading, blobs: tuple[bytes, ...]) -> None:
        """Wait for durable raw evidence before returning from the output hook."""
        require(self._rpc("score", meta, blobs) is True, "missing score receipt")

    def begin(self, prompt: ro.Prompt, view: b.Expansion, cache: str) -> None:
        """Open one empty, pre-registered generation."""
        require(self._rpc("begin", prompt, view, cache) is True, "generation start")

    def token(self, position: int, prefix: str, blobs: tuple[bytes, ...]) -> tuple[int, ro.Draw | None]:
        """Commit the current raw head before appending its selected token."""
        return self._rpc("token", position, prefix, blobs)

    def __enter__(self) -> Recorder:
        return self

    def __exit__(self, *_: Any) -> None:
        self.pipe.close()
        self.process.join(10)
        if self.process.is_alive():
            self.process.terminate()
            self.process.join()
