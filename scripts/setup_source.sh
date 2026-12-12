#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Clone sgl-project/sglang-neuron, check out the pinned base commit, apply patches/sglang-neuron/*.patch with git am
# and check that the result has the tree hash recorded in sources.lock.json. The checkout is installed into the
# container in editable mode each time scripts/serve.sh starts the server (nothing is installed on the host).
# Usage: bash scripts/setup_source.sh
#   SGLANG_NEURON_URL=<url or local clone> overrides the clone source (the base commit and tree are still checked).
# Exit code: 0 done; 4 patch check, clone, git am or tree check failed.
set -uo pipefail
source "$(dirname "$0")/env.sh"
url=${SGLANG_NEURON_URL:-$(lockq 'd["sglang_neuron"]["url"]')}
base=$(lockq 'd["sglang_neuron"]["base_commit"]')
pdir=$REPO_DIR/$(lockq 'd["sglang_neuron"]["patches_dir"]')
want_tree=$(lockq 'd["sglang_neuron"]["expected_tree"]')

# The patch files must be byte-identical to the ones the lock file lists.
python3 - "$REPO_DIR/sources.lock.json" "$pdir" <<'PY' || die 4 "patch files do not match sources.lock.json (re-clone this repository)"
import hashlib, json, os, sys
lock, pdir = json.load(open(sys.argv[1])), sys.argv[2]
want = {p["file"]: p["sha256"] for p in lock["sglang_neuron"]["patches"]}
have = sorted(f for f in os.listdir(pdir) if f.endswith(".patch"))
assert have == sorted(want), f"patch files {have} != {sorted(want)}"
for f in have:
    got = hashlib.sha256(open(os.path.join(pdir, f), "rb").read()).hexdigest()
    assert got == want[f], f"{f}: sha256 {got} != {want[f]}"
print(f"{len(have)} patch files match sources.lock.json")
PY

dir=$SGLANG_NEURON_DIR
g=(git -C "$dir")
if [ -d "$dir/.git" ]; then
  cur=$("${g[@]}" rev-parse 'HEAD^{tree}' 2>/dev/null || true)
  [ "$cur" = "$want_tree" ] || die 4 "$dir exists but its tree is ${cur:-unknown}, not $want_tree; move it away and run again"
  log "$dir is already at the expected tree; skipping clone and patches"
else
  mkdir -p "$(dirname "$dir")"
  log "cloning $url"
  git clone -q "$url" "$dir" || die 4 "git clone failed"
  "${g[@]}" checkout -q -b mimo-v2.6-flash "$base" || die 4 "checkout $base failed"
  n=0
  for p in "$pdir"/*.patch; do
    # A fixed committer identity, so git am does not need user.name / user.email on the instance.
    if ! GIT_COMMITTER_NAME=mimo GIT_COMMITTER_EMAIL=mimo@localhost "${g[@]}" am -q "$p"; then
      "${g[@]}" am --abort 2>/dev/null
      die 4 "git am failed: $(basename "$p")"
    fi
    n=$((n + 1))
  done
  log "applied $n patches"
fi
tree=$("${g[@]}" rev-parse 'HEAD^{tree}')
[ "$tree" = "$want_tree" ] || die 4 "tree $tree != expected $want_tree"
[ -z "$("${g[@]}" status --porcelain --untracked-files=no)" ] || die 4 "$dir has modified tracked files"
log "sglang-neuron tree $tree matches sources.lock.json ($dir)"
