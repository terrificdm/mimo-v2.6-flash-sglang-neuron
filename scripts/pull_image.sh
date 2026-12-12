#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Pull the official SGLang Neuron image by the digest in sources.lock.json (about 41 GB) and check the digest.
# The image is public on Amazon ECR Public; no login is needed.
# Usage: bash scripts/pull_image.sh
# Exit code: 0 pulled and checked; 4 pull failed or the digest does not match.
set -uo pipefail
source "$(dirname "$0")/env.sh"
repo=$(lockq 'd["base_image"]["repository"]'); digest=$(lockq 'd["base_image"]["digest"]')
ref=$repo@$digest
log "docker pull $ref"
docker pull -q "$ref" >/dev/null || die 4 "docker pull $ref failed"
docker image inspect -f '{{join .RepoDigests "\n"}}' "$ref" | grep -qxF "$ref" \
  || die 4 "the pulled image does not carry the digest $digest"
log "base image $ref present (image Id $(docker image inspect -f '{{.Id}}' "$ref"))"
