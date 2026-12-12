#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""API functional tests of a running server, beyond smoke.py (standard library only).

Cases (greedy and thinking off unless noted):
  endpoints   complete_stream   /v1/completions streamed: [DONE], a finish reason, "Tokyo"
              generate          SGLang's native /generate: "Tokyo", meta_info.prompt_tokens > 0
              generate_stream   /generate streamed: last chunk has "Tokyo", [DONE]
  reasoning   think_on / think_on_stream    thinking on: non-empty reasoning_content and "42" in content
              think_off / think_off_stream  thinking off: no reasoning_content and "42" in content
  tools       tools_multi       two tools, a question that needs both: calls {get_weather, get_time}
              tools_stream      tool_choice auto, streamed: a get_weather call with a "city" argument
              tools_required    tool_choice "required": at least one call, valid JSON arguments
              tools_named       tool_choice {"type": "function", "function": {"name": "get_weather"}}
  structured  regex             SGLang's "regex" field: the content fully matches a US phone number
              ebnf              SGLang's "ebnf" field: the content is "yes" or "no"
              json_schema       response_format json_schema: the content parses and has the required fields
  sampling    sampled           temperature 1.0, top_p 0.95, top_k 50, min_p 0.05: HTTP 200 and some output
              default_params    no temperature / top_p in the request: HTTP 200 and some output
              seed_repeat       the same seeded sampled request twice: identical output (device sampler only)
              n2                n=2 sampled: two non-empty choices
              penalty           frequency_penalty 0.5 (served by the host fallback of the device sampler): HTTP 200
              logprobs20        logprobs + top_logprobs 20: 20 alternatives per output token, logprob <= 0
              prompt_logprobs   /generate return_logprob, logprob_start_len 0: input_token_logprobs present
  responses   responses / responses_stream   /v1/responses: output_text has "Paris"; stream has response.completed
  refused     top_k_over_pool   top_k 300 -> HTTP 400 (the device sampler draws from the top 256 tokens)
              top_logprobs_21   top_logprobs_num 21 -> HTTP 400 (at most 20)
              seed_with_n2      sampled request with seed and n=2 -> HTTP 400
              exceeds_context   max_tokens larger than the context -> HTTP 400 with SGLang's own message
  media       mm_<file>         each file of assets/ (answers.json, audio/answers.json), 1 run each (not on 8k-host)
  alive       a plain request after all of the above: HTTP 200
--profile selects the expectations: 1m and 8k (device sampler, prompt logprobs, multimodal) or 8k-host (SGLang's own
sampler, text only: seed_repeat, prompt_logprobs and the media cases are skipped, top_k 300 and top_logprobs 21 are
served, seed with n=2 is refused with another message).

Usage: python3 scripts/api_tests/api_tests.py --profile 1m|8k|8k-host [--out <prefix>] [--cases a,b]
Environment: MIMO_API_BASE (default http://127.0.0.1:30000), MIMO_API_MODEL (default: the first id of /v1/models).
Exit code: 0 no case failed; 1 some case failed; 2 server unreachable or bad arguments.
"""
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C  # noqa: E402
from ask import data_url  # noqa: E402

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "assets")
OFF = {"enable_thinking": False}
ON = {"enable_thinking": True}
CTX = {"1m": 1048576, "8k": 8192, "8k-host": 8192}
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather of a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
TIME = {"type": "function", "function": {
    "name": "get_time", "description": "Get the current local time of a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}
THINK_Q = "What is 12 + 30? Answer with the number only."
SEA = "Write one sentence about the sea."
NUM_WORDS = {"3": "three"}


def chat(content, max_tokens=64, thinking=OFF, **kw):
    kw.setdefault("chat_template_kwargs", thinking)
    return C.post("/v1/chat/completions", C.chat_body(content, max_tokens=max_tokens, **kw))


def text_of(rec):
    return (C.message(rec).get("content") or "").strip()


def args_of(s):
    try:
        v = json.loads(s)
        return v if isinstance(v, dict) else None
    except (ValueError, TypeError):
        return None


def calls_of(rec):
    return [{"name": (c.get("function") or {}).get("name"), "arguments": (c.get("function") or {}).get("arguments")}
            for c in (C.message(rec).get("tool_calls") or [])]


def media_cases():
    out = []
    for name, a in json.load(open(os.path.join(ASSETS, "answers.json"))).items():
        kind = "video_url" if name.endswith(".mp4") else "image_url"
        out.append((name, kind, a["question"], a.get("match"), a.get("match_order"), None))
    for name, a in json.load(open(os.path.join(ASSETS, "audio", "answers.json"))).items():
        match = None
        if "keywords" not in a:
            ans = a["answer"]
            match = [ans, NUM_WORDS[ans]] if ans in NUM_WORDS else ["tone", "beep", "hum", "sine", "buzz", "whistle",
                                                                    "pitch"]
        out.append(("audio/" + name, "audio_url", a["question"], match, None, a.get("keywords")))
    return out


def media_ok(ans, match, order, keywords):
    s = ans.lower()
    if match:
        return any(m.lower() in s for m in match)
    if order:
        pos = 0
        for m in order:
            pos = s.find(m.lower(), pos)
            if pos < 0:
                return False
            pos += len(m)
        return True
    return all(k.lower() in s for k in keywords or [])


def main():
    ap = C.base_argparser(__doc__)
    ap.add_argument("--profile", required=True, choices=sorted(CTX))
    a = ap.parse_args()
    C.require_server()
    host = a.profile == "8k-host"
    s = C.Suite("api_tests", a.out, a.tag or a.profile, meta={"profile": a.profile})
    want = (lambda cid: True) if not a.cases else (lambda cid: cid in a.cases.split(",") or
                                                    any(cid.startswith(c) for c in a.cases.split(",")))

    def check(cid, desc, rec, ok, why, status=200):
        recs = rec if isinstance(rec, list) else [rec]
        good = ok and all(r.get("http_status") == status for r in recs)
        s.add(cid, desc, "pass" if good else "fail", f"HTTP {[r.get('http_status') for r in recs]} {why}", records=recs)

    def refused(cid, desc, rec, keys):
        msg = C.error_text(rec)
        hit = [k for k in keys if k.lower() in msg.lower()]
        check(cid, desc, rec, bool(hit), f"keywords {keys} hit {hit}, message {msg[:160]!r}", status=400)

    def skip(cid, why):
        s.add(cid, why, "info", f"not applicable to {a.profile}: {why}")

    comp = {"model": C.MODEL, "prompt": "The capital city of Japan is", "max_tokens": 16, "temperature": 0}
    if want("complete_stream"):
        rec = C.post_stream("/v1/completions", comp)
        txt = "".join((ch.get("text") or "") for c in rec["chunks"] for ch in (c.get("choices") or []))
        fin = [ch.get("finish_reason") for c in rec["chunks"] for ch in (c.get("choices") or []) if ch.get("finish_reason")]
        check("complete_stream", "/v1/completions stream", rec, rec["done"] and bool(fin) and "Tokyo" in txt,
              f"text {txt[:60]!r} finish {fin} done {rec['done']}")
    gen = {"text": "The capital city of Japan is", "sampling_params": {"max_new_tokens": 16, "temperature": 0}}
    if want("generate"):
        rec = C.post("/generate", gen)
        resp = rec["response"] if isinstance(rec["response"], dict) else {}
        txt, mi = resp.get("text") or "", resp.get("meta_info") or {}
        check("generate", "/generate", rec, "Tokyo" in txt and mi.get("prompt_tokens", 0) > 0,
              f"text {txt[:60]!r} prompt_tokens {mi.get('prompt_tokens')}")
    if want("generate_stream"):
        rec = C.post_stream("/generate", gen)
        last = rec["chunks"][-1] if rec["chunks"] else {}
        check("generate_stream", "/generate stream", rec, rec["done"] and "Tokyo" in (last.get("text") or ""),
              f"last text {(last.get('text') or '')[:60]!r} chunks {len(rec['chunks'])} done {rec['done']}")

    for cid, stream, think in [("think_on", False, ON), ("think_on_stream", True, ON), ("think_off", False, OFF),
                               ("think_off_stream", True, OFF)]:
        if not want(cid):
            continue
        body = C.chat_body(THINK_Q, max_tokens=4096, chat_template_kwargs=think)
        if stream:
            rec = C.post_stream("/v1/chat/completions", body)
            reasoning = C.stream_concat(rec["chunks"], "reasoning_content")
            content = C.stream_concat(rec["chunks"], "content")
            ok = rec["done"]
        else:
            rec = C.post("/v1/chat/completions", body)
            msg = C.message(rec)
            reasoning, content, ok = C.reasoning_of(msg) or "", msg.get("content") or "", True
        ok = ok and "42" in content and (bool(reasoning.strip()) if think is ON else not reasoning.strip())
        check(cid, cid.replace("_", " "), rec, ok, f"reasoning {len(reasoning)} chars, content {content.strip()[:60]!r}")

    if want("tools_multi"):
        rec = chat("Use the tools to get both the current weather in Paris and the current local time in Tokyo.",
                   max_tokens=512, tools=[WEATHER, TIME], tool_choice="auto")
        calls = calls_of(rec)
        check("tools_multi", "two tool calls", rec, {c["name"] for c in calls} == {"get_weather", "get_time"}
              and all("city" in (args_of(c["arguments"]) or {}) for c in calls), f"calls {calls}")
    if want("tools_stream"):
        rec = C.post_stream("/v1/chat/completions", C.chat_body(
            "What is the weather in Paris right now? Use the tool.", max_tokens=512, tools=[WEATHER],
            tool_choice="auto", chat_template_kwargs=OFF))
        calls = C.stream_tool_calls(rec["chunks"])
        check("tools_stream", "streamed tool call", rec, [c["name"] for c in calls] == ["get_weather"]
              and "city" in (args_of(calls[0]["arguments"]) or {}), f"calls {calls}")
    if want("tools_required"):
        rec = chat("What's the weather like in Berlin?", max_tokens=512, tools=[WEATHER, TIME], tool_choice="required")
        calls = calls_of(rec)
        check("tools_required", "tool_choice required", rec, bool(calls) and all(
            c["name"] in ("get_weather", "get_time") and args_of(c["arguments"]) is not None for c in calls),
            f"calls {calls}")
    if want("tools_named"):
        rec = chat("What's the weather like in Berlin?", max_tokens=512, tools=[WEATHER, TIME],
                   tool_choice={"type": "function", "function": {"name": "get_weather"}})
        calls = calls_of(rec)
        check("tools_named", "tool_choice named function", rec, bool(calls) and calls[0]["name"] == "get_weather"
              and "city" in (args_of(calls[0]["arguments"]) or {}), f"calls {calls}")

    if want("regex"):
        pat = r"\(\d{3}\) \d{3}-\d{4}"
        rec = chat("Give a US phone number. Output only the value.", max_tokens=96, regex=pat)
        check("regex", "regex constrained output", rec, re.fullmatch(pat, text_of(rec)) is not None,
              f"content {text_of(rec)!r}")
    if want("ebnf"):
        rec = chat("Is water wet? Answer yes or no. Output only the answer.", max_tokens=96, ebnf='root ::= "yes" | "no"')
        check("ebnf", "EBNF constrained output", rec, text_of(rec) in ("yes", "no"), f"content {text_of(rec)!r}")
    if want("json_schema"):
        schema = {"type": "object", "properties": {"name": {"type": "string"}, "age": {"type": "integer"},
                                                   "city": {"type": "string"}},
                  "required": ["name", "age", "city"], "additionalProperties": False}
        rec = chat("Generate one realistic example of a fictional person as JSON. Output only the JSON.", max_tokens=768,
                   response_format={"type": "json_schema", "json_schema": {"name": "person", "schema": schema,
                                                                           "strict": True}})
        obj = args_of(text_of(rec))
        check("json_schema", "JSON schema output", rec, obj is not None and set(obj) == {"name", "age", "city"}
              and isinstance(obj["age"], int), f"content {text_of(rec)[:80]!r}")

    if want("sampled"):
        rec = chat(SEA, temperature=1.0, top_p=0.95, top_k=50, min_p=0.05)
        check("sampled", "temperature / top_p / top_k / min_p", rec, bool(text_of(rec)), f"text {text_of(rec)[:60]!r}")
    if want("default_params"):
        body = C.chat_body(SEA, max_tokens=64, chat_template_kwargs=OFF)
        body.pop("temperature")
        rec = C.post("/v1/chat/completions", body)
        check("default_params", "no temperature / top_p", rec, bool(text_of(rec)), f"text {text_of(rec)[:60]!r}")
    if want("seed_repeat"):
        if host:
            skip("seed_repeat", "SGLang's own sampler does not apply seeds")
        else:
            recs = [chat(SEA, max_tokens=48, temperature=1.0, top_p=0.95, seed=1234) for _ in range(2)]
            t = [text_of(r) for r in recs]
            check("seed_repeat", "same seed twice", recs, t[0] == t[1] and bool(t[0]), f"texts {t[0][:40]!r} / {t[1][:40]!r}")
    if want("n2"):
        rec = chat(SEA, max_tokens=48, temperature=1.0, n=2)
        chs = (rec["response"].get("choices") or []) if isinstance(rec["response"], dict) else []
        check("n2", "n=2", rec, len(chs) == 2 and all(((c.get("message") or {}).get("content") or "").strip() for c in chs),
              f"{len(chs)} choices")
    if want("penalty"):
        rec = chat(SEA, temperature=1.0, top_p=0.95, frequency_penalty=0.5)
        check("penalty", "frequency_penalty 0.5", rec, bool(text_of(rec)), f"text {text_of(rec)[:60]!r}")
    if want("logprobs20"):
        rec = chat("What is the capital of France? Answer with one word.", max_tokens=8, logprobs=True, top_logprobs=20)
        content = ((C.choice0(rec).get("logprobs") or {}).get("content")) or []
        check("logprobs20", "logprobs + top_logprobs 20", rec, bool(content) and all(
            len(t.get("top_logprobs") or []) == 20 and t.get("logprob", 1) <= 0 for t in content),
            f"{len(content)} tokens, widths {[len(t.get('top_logprobs') or []) for t in content]}")
    if want("prompt_logprobs"):
        if host:
            skip("prompt_logprobs", "the 8k-host profile does not compute prompt logprobs")
        else:
            rec = C.post("/generate", dict(gen, return_logprob=True, logprob_start_len=0))
            mi = (rec["response"] if isinstance(rec["response"], dict) else {}).get("meta_info") or {}
            lp = mi.get("input_token_logprobs") or []
            check("prompt_logprobs", "prompt logprobs", rec, len(lp) >= mi.get("prompt_tokens", 1) - 1 > 0,
                  f"{len(lp)} input logprobs for {mi.get('prompt_tokens')} prompt tokens")

    rbody = {"model": C.MODEL, "input": "What is the capital of France? Answer with one word.", "max_output_tokens": 64,
             "temperature": 0, "chat_template_kwargs": OFF}
    if want("responses"):
        rec = C.post("/v1/responses", rbody)
        resp = rec["response"] if isinstance(rec["response"], dict) else {}
        txt = "".join(c.get("text") or "" for i in resp.get("output") or [] if i.get("type") == "message"
                      for c in i.get("content") or [] if c.get("type") == "output_text")
        check("responses", "/v1/responses", rec, resp.get("status") == "completed" and "Paris" in txt,
              f"status {resp.get('status')} text {txt[:60]!r}")
    if want("responses_stream"):
        rec = C.post_stream("/v1/responses", rbody)
        types = [c.get("type") for c in rec["chunks"]]
        txt = "".join(c.get("delta") or "" for c in rec["chunks"] if c.get("type") == "response.output_text.delta")
        check("responses_stream", "/v1/responses stream", rec, "response.completed" in types and "Paris" in txt,
              f"text {txt[:60]!r}")

    if want("top_k_over_pool"):
        rec = chat("Write one word.", max_tokens=8, temperature=1.0, top_p=0.95, top_k=300)
        if host:
            check("top_k_over_pool", "top_k 300 on SGLang's sampler", rec, True, "served")
        else:
            refused("top_k_over_pool", "top_k 300", rec, ["filter pool"])
    if want("top_logprobs_21"):
        rec = C.post("/generate", dict(gen, return_logprob=True, top_logprobs_num=21))
        if host:
            check("top_logprobs_21", "top_logprobs_num 21 on SGLang's sampler", rec, True, "served")
        else:
            refused("top_logprobs_21", "top_logprobs_num 21", rec, ["at most 20 top logprobs"])
    if want("seed_with_n2"):
        rec = chat("Write one word.", max_tokens=8, temperature=1.0, top_p=0.95, n=2, seed=7)
        refused("seed_with_n2", "seed with n=2", rec, ["sampling_seed is not applied"] if host else ["identical samples"])
    if want("exceeds_context"):
        n = CTX[a.profile] + 16
        rec = chat("Hello", max_tokens=n)
        refused("exceeds_context", "max_tokens over the context", rec, [f"max_completion_tokens is too large: {n}"])

    for name, kind, q, match, order, keywords in media_cases():
        cid = "mm_" + os.path.splitext(os.path.basename(name))[0]
        if not want(cid):
            continue
        if host:
            skip(cid, "the 8k-host profile serves text only")
            continue
        content = [{"type": kind, kind: {"url": data_url(os.path.join(ASSETS, name))}}, {"type": "text", "text": q}]
        rec = chat([{"role": "user", "content": content}], max_tokens=256)
        ans = text_of(rec) or (C.reasoning_of(C.message(rec)) or "")
        check(cid, f"{kind} {name}", rec, media_ok(ans, match, order, keywords), f"answer {ans[:80]!r}")

    rec = chat("What is 2 + 2? Answer with the number only.", max_tokens=8)
    check("alive", "server still serving", rec, "4" in text_of(rec), f"answer {text_of(rec)!r}")
    c = s.counts()
    print(f"api_tests: {c['pass']} pass, {c['fail']} fail, {c['info']} info")
    return s.exit_code()


if __name__ == "__main__":
    sys.exit(main())
