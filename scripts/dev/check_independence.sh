#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Self-containment check: copy this repository alone (without .git) into a temporary directory and verify that it
# does not depend on any other local repository or on the authors' development notes.
#   1. no references to development documents, internal decision / task numbers or development paths
#      (patterns below). patches/ is excluded: the sglang-neuron source carries its own code comments.
#   2. no git commit hashes (7-40 hex digits) outside patches/, except the pinned upstream references a reader
#      needs (ALLOWED_HEX: Hugging Face model revision, sglang-neuron base commit and expected tree, SGLang
#      commit); lines that carry a SHA-256 value and the SHA256SUMS file are not checked
#   3. documentation paths resolve (scripts/dev/check_doc_paths.py)
#   4. every .py passes python3 -m py_compile; 5. every .sh passes bash -n
#   6. generic sensitive-pattern scan is clean (scripts/dev/scan_sensitive.sh)
# Usage: bash scripts/dev/check_independence.sh        Exit code: 0 all pass, 1 otherwise.
set -u
ROOT=$(cd "$(dirname "$0")/../.." && pwd)
SELF=scripts/dev/$(basename "$0")
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT
mkdir "$TMP/repo"
(cd "$ROOT" && tar --exclude=./.git --exclude='*/__pycache__' -cf - .) | (cd "$TMP/repo" && tar -xf -)
cd "$TMP/repo" || exit 1
echo "isolated copy: $(find . -type f | wc -l | tr -d ' ') files"

# Development references: internal decision / task / finding numbers, development paths and file names.
PATTERN='(^|[^A-Za-z0-9_])D-[A-Z0-9]+-[A-Z0-9]+-[0-9]{2}|(^|[^A-Za-z0-9_])[PM][0-9]-T[0-9]{2}|GAP-[A-Z0-9]+-|(^|[^A-Za-z0-9_])OQ-[0-9]'
PATTERN+='|(^|[^A-Za-z0-9_])(AGG|GV)[0-9A-Z]*-R?[0-9]+-[0-9]{2}|decisions\.md|tasks\.json|agent_artifact[s]|\.ss[h]/'
PATTERN+='|wf/phase[s]|reports/P[0-9]|编排者|orchestrator|wf_[0-9a-f]{6}'
fail=0
echo "== 1. development references (patches/ excluded: see docs/development.md)"
hits=$(grep -rnIE --exclude-dir=.git --exclude-dir=patches -- "$PATTERN" . | grep -v "^\./$SELF:" || true)
n=$(printf '%s' "$hits" | grep -c . || true)
[ "$n" -gt 0 ] && { printf '%s\n' "$hits"; fail=1; }
echo "hits=$n"

# Pinned upstream references a reader needs: Hugging Face revision, sglang-neuron base commit and expected tree,
# SGLang commit in the base image.
ALLOWED_HEX='b12f5573350bb1704513fcf119fca48e498b0423 4e2432622bfab2c6663d12286a6813ef1a40bfe6 283aae025ef454b72d21c523eddb34e415715dc1 995208da539cb1e3f013139fda80b6b564e759a9 43881a7 098a6339bbba 95d61d8 a05ad1837fbf'
echo "== 2. commit hashes"
hex=$(grep -rnIoE --exclude-dir=.git --exclude-dir=patches --exclude=SHA256SUMS -- '\b[0-9a-f]{7,40}\b' . | grep -v "^\./$SELF:" \
  | awk -F: -v allow="$ALLOWED_HEX" '{t=$NF; ok=0; n=split(allow, a, " "); for (i = 1; i <= n; i++) if (index(a[i], t) == 1) ok=1}
       t ~ /[a-f]/ && t !~ /^[0-9]+e$/ && !ok {print $1 ":" $2 ":" t}' \
  | while IFS=: read -r f l t; do sed -n "${l}p" "$f" | grep -qiE 'sha-?256' || echo "$f:$l: $t"; done)
nh=$(printf '%s' "$hex" | grep -c . || true)
[ "$nh" -gt 0 ] && { printf '%s\n' "$hex"; fail=1; }
echo "hash_hits=$nh"

echo "== 3. documentation paths"
python3 scripts/dev/check_doc_paths.py || fail=1

echo "== 4. py_compile"
np=0; fp=0
while IFS= read -r -d '' f; do
  np=$((np + 1)); python3 -m py_compile "$f" 2>/dev/null || { fp=$((fp + 1)); echo "FAIL $f"; }
done < <(find . -name '*.py' -type f -print0)
echo "py files=$np fail=$fp"; [ "$fp" -eq 0 ] || fail=1

echo "== 5. bash -n"
ns=0; fs=0
while IFS= read -r -d '' f; do
  ns=$((ns + 1)); bash -n "$f" 2>/dev/null || { fs=$((fs + 1)); echo "FAIL $f"; }
done < <(find . -name '*.sh' -type f -print0)
echo "sh files=$ns fail=$fs"; [ "$fs" -eq 0 ] || fail=1

echo "== 6. sensitive patterns"
find . -name __pycache__ -type d -prune -exec rm -rf {} +
bash scripts/dev/scan_sensitive.sh . || fail=1

echo "== result: $([ "$fail" -eq 0 ] && echo PASS || echo FAIL)"
exit "$fail"
