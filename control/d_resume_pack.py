"""Offline PI-side redaction of one recovery. Neither a replay nor an admission."""
from __future__ import annotations

import argparse
import io
from pathlib import Path
import re
import sys
import zipfile

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from control import d_receipt as l
from control import d_resume as d

LIMIT = 8 * 1024**2
REVIEW = {"config.json", "summary.json", "metrics.json", "audit.json", "trace.json", "run.log"}


def checked_pair(tree: Path, private: d.Files, plan: dict, first: bool) -> dict:
    """Recompute counts and joins, retaining only public pins, ordinals and usage."""
    raw = private.get("first_pair.json" if first else "recovered.json")
    report = l.parse(raw)
    old = d.Files(tree / "private/previous")
    spec = (tree / "control/RECOVERY.json").read_bytes()
    l.need(l.sha(spec) == plan["recovery"] == report["recovery"]
           and report["plan"] == l.sha((tree / "control/PLAN.json").read_bytes())
           and report["run"] == d.RUN and plan["job"] == report["job"], "plan_drift")
    prior = d.original(old.root, l.parse(spec)["origin"])
    current = private.doc("policy_run_receipt.json")
    service = l.sha(private.get("service.json"))
    claim = private.doc("local_read.json")
    l.need(claim["old_receipt"] == prior.event["receipt_sha256"]
           and claim["old_id"] == prior.event["request_id"] and claim["job"] == plan["job"]
           and claim["request"] == d.FIRST and claim["answer"] == d.ANSWER
           and claim["recovery"] == plan["recovery"]
           and report["prior_service"] == prior.service != service == report["service"]
           and current["plan_sha256"] == plan["visit"]
           and current["job_uid"] == plan["job"]["job"]
           and current["worker_uid"] == plan["job"]["worker"], "ownership")
    n = l.nat(report["new_calls"], True)
    l.need(n <= d.CALLS and (not first or n == 1)
           and l.nat(report["sdk_receipts"]) == len(report["logical"]) == n+1
           and l.nat(report["local_reads"]) == 1 and l.nat(report["old_resends"]) == 0,
           "counts")
    app = private.get("q4_application.jsonl").splitlines()
    l.need(len(app) >= n+1 and (first or len(app) == n+1), "app_count")
    ordered = []
    ids = []
    prev = None
    for k, item in enumerate(report["logical"]):
        rid = item["logical_id"]
        row, req, rep, reply = d.app(private, current, rid, l.parse(app[k]), k, prev)
        if not k:
            l.need(rid == claim["logical_id"] and req == prior.request
                   and rep == prior.answer, "wrong_replay")
            event = prior.event
        else:
            l.need(l.sha(req) != d.FIRST and (k > 1 or l.sha(req) == d.NEXT), "resend")
            _, event = l.exchange(private, row, req, rep, reply, current, k-1)
        l.same(item, dict(logical=k, logical_id=rid, domain="new" if k else "old", **event),
               "mapping")
        ids.append(rid)
        prev = l.sha(rep)
        ordered.append(dict(logical=k, source=item["domain"], ordinal=event["ordinal"],
                            request=l.sha(req), response=prev, receipt=event["receipt_sha256"],
                            completion=event["completion_tokens"]))
    l.need(len(set(ids+[prior.event["request_id"]])) == n+2, "repeated_id")
    if not first:
        private.inventory(ids[1:])
    spent = sum(x["completion"] for x in ordered[1:])
    at, end = l.nat(report["at_ns"]), l.nat(report["deadline_ns"])
    l.need(plan["start_ns"] <= at < end <= min(plan["expiry_ns"],plan["start_ns"]+d.MS*10**6)
           and l.nat(report["old_completion"]) == d.PRIOR_TOKENS
           and l.nat(report["new_completion"]) == spent <= d.TOKENS, "budget")
    remaining = dict(calls=d.CALLS-n,tokens=d.TOKENS-spent,milliseconds=(end-at)//10**6)
    l.same(report["remaining"], remaining, "remaining")
    return dict(old_resends=0, local_reads=1, new_calls=n, old_completion=d.PRIOR_TOKENS,
                new_completion=spent, at_ns=at, remaining_at_receipt=remaining,
                proof=l.sha(raw), paired=ordered)


def package(tree: Path, mode: str) -> Path:
    """Only export a generated allowlist. Interrupted attempts have no inferred balance."""
    l.need(mode in {"first", "final", "stop"} and tree.resolve(strict=True) == tree, "tree")
    files = d.Files(tree)
    plan_raw = files.get("control/PLAN.json")
    plan = l.parse(plan_raw)
    run = d.RUN
    job = plan["job"]
    l.need(set(job) == {"run","job","worker"} and job["run"] == run
           and all(re.fullmatch(r"[A-Za-z0-9_-]{1,72}",s) for s in job.values())
           and plan["kind"] == "f1_d_recover", "run")
    folder = Path("outputs/scenersi") / run
    private = d.Files(tree/folder/"private")
    out = dict(mode=mode, job=job, plan=l.sha(plan_raw), training=False, promoted=False)
    if mode == "stop":
        out.update(status="UNRESOLVED_STOP", remaining=None, retry=False,
                   local_marker=(private.root/"local_read.json").is_file(),
                   intent_count=len(list(private.root.glob("new.*.intent"))),
                   physical_matches=len(list(private.root.glob("new.*.paired.json"))))
    else:
        out["accounting"] = checked_pair(tree,private,plan,mode=="first")
    if mode != "first" and (tree/folder/"review/evidence_index.json").is_file():
        review = d.Files(tree/folder/"review")
        evidence = review.doc("evidence_index.json")["files"]
        l.need(set(evidence) == REVIEW, "review_list")
        l.same(evidence,{name:l.sha(review.get(name)) for name in REVIEW},"review_index")
        config, summary = review.doc("config.json"), review.doc("summary.json")
        l.need(config["release"] == out["plan"] and config["job"] == job
               and config["purpose"] == plan["kind"] and summary["promoted"] is False
               and summary["status"] in {"UNKNOWN","STOP_HARM","INCOMPLETE","first_placement"},
               "wrong_review")
        metrics = review.doc("metrics.json")
        out.update(source_receipts=evidence, status_at_capture=summary["status"],
                   metrics={k:l.nat(metrics[k]) for k in ("turns","unobserved","completion_tokens")})
        if mode == "final":
            pair = out["accounting"]
            l.need(summary["complete"] is True and metrics["turns"] == 1+pair["new_calls"]
                   and metrics["completion_tokens"] == pair["old_completion"]+pair["new_completion"],
                   "incomplete_final")
    elif mode == "final":
        raise ValueError("missing_final_review")
    name = (folder/"review"/("redacted_"+mode+".json")).as_posix()
    payload = l.encode(out,sort=True)
    index = dict(files={name:l.sha(payload)}, bytes=len(payload), limit=LIMIT, truncated=False,
                 omitted=["all original logs and review bodies, traffic, prompts, callbacks, media, "
                          "signatures, service details, weights, artifacts and databases remain private"])
    stream = io.BytesIO()
    with zipfile.ZipFile(stream,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr(name,payload)
        z.writestr((folder/"review/package_manifest.json").as_posix(),l.encode(index,sort=True))
    data = stream.getvalue()
    l.need(max(len(payload),len(data)) <= LIMIT, "pack_limit")
    path = tree/folder/f"{run}-{mode}.zip"
    with path.open("xb") as f:
        f.write(data)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run",choices=[d.RUN],required=True)
    parser.add_argument("--mode",choices=["first","final","stop"],required=True)
    args = parser.parse_args()
    result = package(Path.cwd().resolve(),args.mode)
    sys.stdout.write(l.sha(result.read_bytes())+"  "+result.name+"\n")
