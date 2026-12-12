#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render config/serve_args.json into the server environment and the `python3 -m sglang.launch_server` command line.

  render_serve_args.py --model <checkpoint dir in the container> --cache-dir <cache dir in the container>
                       [--profile 1m] [--spec mtp3] [--file config/serve_args.json] [--format json|env|argv|shell]

* profile: a key of "profiles" (default: "default_profile").
* spec: a key of the profile's "speculative.options" (default: the profile's "speculative.default").
* command line = launch + common_args + profiles.<p>.args + the option's args + tail_args.
* environment = env, then profiles.<p>.env (a null value removes the variable), then cache_env.
* "${HF_SNAPSHOT}" and "${CACHE_DIR}" in any string are substituted.
Formats: json (profile, spec, env, argv), env (KEY=VALUE lines), argv (one argument per line), shell (a copy-and-paste
command with the environment in front). Standard library only.
"""
import argparse
import json
import os
import shlex
import sys


def sub(x, m):
    if isinstance(x, str):
        for k, v in m.items():
            x = x.replace("${" + k + "}", v)
        return x
    if isinstance(x, list):
        return [sub(y, m) for y in x]
    if isinstance(x, dict):
        return {k: sub(v, m) for k, v in x.items()}
    return x


def build(doc, profile, spec, model, cache_dir):
    m = {"HF_SNAPSHOT": model, "CACHE_DIR": cache_dir}
    profile = profile or doc["default_profile"]
    if profile not in doc["profiles"]:
        raise SystemExit(f"unknown profile {profile!r}; choose one of {', '.join(doc['profiles'])}")
    p = doc["profiles"][profile]
    sp = p["speculative"]
    spec = spec or sp["default"]
    if spec not in sp["options"]:
        raise SystemExit(f"profile {profile} has no speculative option {spec!r}; choose one of {', '.join(sp['options'])}")
    argv = (list(doc["launch"]) + list(doc["common_args"]) + list(p["args"]) + list(sp["options"][spec]["args"])
            + list(doc.get("tail_args", [])))
    env = dict(doc["env"])
    for k, v in p.get("env", {}).items():
        if v is None:
            env.pop(k, None)
        else:
            env[k] = v
    env.update(doc.get("cache_env", {}))
    return {"profile": profile, "spec": spec, "env": sub(env, m), "argv": sub(argv, m)}


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--file", default=os.path.join(os.path.dirname(here), "config", "serve_args.json"))
    ap.add_argument("--profile", default=None)
    ap.add_argument("--spec", default=None)
    ap.add_argument("--model", required=True, help="checkpoint directory as the server sees it")
    ap.add_argument("--cache-dir", required=True, help="compile-cache directory as the server sees it")
    ap.add_argument("--format", choices=("json", "env", "argv", "shell"), default="json")
    a = ap.parse_args()
    r = build(json.load(open(a.file)), a.profile, a.spec, a.model, a.cache_dir)
    if a.format == "json":
        print(json.dumps(r, indent=1))
    elif a.format == "env":
        sys.stdout.write("".join(f"{k}={v}\n" for k, v in r["env"].items()))
    elif a.format == "argv":
        sys.stdout.write("".join(x + "\n" for x in r["argv"]))
    else:
        envs = " \\\n  ".join(f"{k}={shlex.quote(v)}" for k, v in r["env"].items())
        argv = r["argv"]
        lines, i = [shlex.join(argv[:3])], 3
        while i < len(argv):
            if i + 1 < len(argv) and argv[i].startswith("--") and not argv[i + 1].startswith("--"):
                lines.append(f"{argv[i]} {shlex.quote(argv[i + 1])}")
                i += 2
            else:
                lines.append(argv[i])
                i += 1
        print(f"env {envs} \\\n  " + " \\\n  ".join(lines))


if __name__ == "__main__":
    main()
