#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Output throughput on natural text: the 32 prompts of data/natural_prompts.json (16 English, 16 Chinese).

Each prompt goes through the model's chat template (thinking off) with the checkpoint tokenizer, then to SGLang's
/generate as input_ids, streamed, temperature 0, max_new_tokens 256 (stops at EOS), --concurrency requests at a time
(default 1). The first 2 prompts are sent once as a warm-up and not counted. Output throughput = all completion
tokens of the measured requests / wall time of the measured part; per request: TTFT (first chunk with
completion_tokens >= 1), TPOT ((time of the last token - first token) / (completion_tokens - 1)) and the server's
meta_info (it includes the speculative accept length when speculative decoding is on).
Random-token prompts are the worst case for speculative decoding; this is the measurement that shows its effect.
Needs transformers (present in the serving image): run it inside the server container (scripts/run_bench.sh does).

Usage: python3 scripts/api_tests/bench_natural.py --tokenizer <checkpoint dir> --out <file.json> [--concurrency 1]
Exit code: 0 every request succeeded; 1 otherwise; 2 server unreachable.
"""
import argparse
import concurrent.futures as cf
import json
import os
import statistics
import sys
import time
import urllib.error
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402

PROMPTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "natural_prompts.json")


def post_stream(body, timeout):
    """/generate streamed; records the arrival time and meta_info.completion_tokens of every SSE chunk."""
    body = dict(body, stream=True)
    t0 = time.time()
    rec = {"t_start": t0, "chunks": [], "done": False, "last": None, "error": None, "http_status": None}
    req = urllib.request.Request(C.base_url() + "/generate", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            rec["http_status"] = r.status
            for raw in iter(r.readline, b""):
                line = raw.decode("utf-8", errors="replace").rstrip("\r\n")
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    rec["done"] = True
                    break
                obj = json.loads(data)
                rec["chunks"].append((time.time(), int((obj.get("meta_info") or {}).get("completion_tokens") or 0)))
                rec["last"] = obj
    except urllib.error.HTTPError as e:
        rec["http_status"], rec["error"] = e.code, e.read().decode(errors="replace")[:2000]
    except Exception as e:  # noqa: BLE001
        rec["http_status"] = rec["http_status"] or -1
        rec["error"] = repr(e)[:2000]
    return rec


def timing(r):
    t0, ch = r["t_start"], r["chunks"]
    n = ch[-1][1] if ch else 0
    first = next((t for t, c in ch if c >= 1), None)
    last = next((t for t, c in ch if c == n), None) if n else None
    rec = {"http_status": r["http_status"], "done": r["done"], "error": r["error"], "completion_tokens": n,
           "ttft_s": None if first is None else first - t0,
           "tpot_s": None if first is None or n < 2 else (last - first) / (n - 1),
           "e2e_s": None if not ch else ch[-1][0] - t0}
    rec["failed"] = r["http_status"] != 200 or not r["done"] or r["error"] is not None or rec["ttft_s"] is None
    return rec


def percentile(xs, q):
    if not xs:
        return None
    s = sorted(xs)
    k = (len(s) - 1) * q / 100
    lo, hi = int(k), min(int(k) + 1, len(s) - 1)
    return s[lo] + (s[hi] - s[lo]) * (k - lo)


def stats(xs):
    xs = [x for x in xs if x is not None]
    return {"n": len(xs), "mean": statistics.fmean(xs) if xs else None, "p50": percentile(xs, 50),
            "p99": percentile(xs, 99), "min": min(xs) if xs else None, "max": max(xs) if xs else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--timeout", type=float, default=1800.0)
    a = ap.parse_args()
    C.require_server()
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer, trust_remote_code=True)
    prompts = json.load(open(PROMPTS))["prompts"]
    ids = []
    for p in prompts:
        r = tok.apply_chat_template([{"role": "user", "content": p}], tokenize=True, add_generation_prompt=True,
                                    enable_thinking=False)
        ids.append(list(r["input_ids"] if hasattr(r, "keys") else r))

    def one(x):
        r = post_stream({"input_ids": x, "sampling_params": {"max_new_tokens": a.max_new_tokens, "temperature": 0.0}},
                        a.timeout)
        t = timing(r)
        last = r["last"] or {}
        t.update(text=last.get("text"), meta_info=last.get("meta_info"))
        return t

    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        warm = list(ex.map(one, ids[:2]))
        tm = time.time()
        meas = list(ex.map(one, ids))
        te = time.time()
    good = [r for r in meas if not r["failed"]]
    for r, p, x in zip(meas, prompts, ids):
        r.update(prompt=p, input_len=len(x))
    doc = {"utc": C.now_utc(), "endpoint": "/generate (stream)", "concurrency": a.concurrency,
           "sampling_params": {"max_new_tokens": a.max_new_tokens, "temperature": 0},
           "warmup_failed": sum(r["failed"] for r in warm), "measured_requests": len(meas),
           "failed": len(meas) - len(good), "measured_wall_s": te - tm,
           "completion_tokens": sum(r["completion_tokens"] for r in good),
           "output_throughput_tok_s": sum(r["completion_tokens"] for r in good) / (te - tm),
           "ttft_s": stats([r["ttft_s"] for r in good]), "tpot_s": stats([r["tpot_s"] for r in good]), "samples": meas}
    with open(a.out + ".tmp", "w") as f:
        json.dump(doc, f, ensure_ascii=False, indent=1)
    os.replace(a.out + ".tmp", a.out)
    print(json.dumps({k: doc[k] for k in ("failed", "completion_tokens", "output_throughput_tok_s")}))
    return 0 if doc["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
