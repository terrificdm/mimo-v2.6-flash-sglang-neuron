# SPDX-License-Identifier: Apache-2.0
# Serving image for MiMo-V2.6-Flash on sglang-neuron: the official SGLang Neuron image, pinned by digest, plus three
# PyPI wheels, each installed with --no-deps and --require-hashes. No apt packages, no system changes, SGLang is not
# modified. The patched sglang-neuron plugin is not baked in: scripts/serve.sh mounts the checkout made by
# scripts/setup_source.sh and installs it in editable mode when the container starts.
#   openai==2.8.0       the version SGLang 43881a7 pins (python/pyproject.toml); the base image's openai 2.6.1 lacks
#                       ResponseFunctionShellToolCall, so SGLang disables /v1/responses with it
#   torchaudio==2.11.1  log-mel and resampling of audio input (SGLang's mimo_audio processor)
#   decord==0.6.0       video decoding (a backend of SGLang's VideoDecoderWrapper; the wheel bundles FFmpeg)
# Build with scripts/build_image.sh, which also checks the result.
FROM public.ecr.aws/neuron/pytorch-inference-sglang-neuron@sha256:a68587706e73cb4c831c81a6f839a104ae4d12321ab066318f92532b46af6d9a
RUN echo "openai==2.8.0 --hash=sha256:ba975e347f6add2fe13529ccb94d54a578280e960765e5224c34b08d7e029ddf" > /tmp/openai.req && python3 -m pip install --no-cache-dir --no-deps --require-hashes --root-user-action=ignore --disable-pip-version-check -r /tmp/openai.req && rm /tmp/openai.req
RUN printf '%s\n' "torchaudio==2.11.1 --hash=sha256:0173b5b51e1368aa88de3cbe4e98508b5e9df4d8d59356c4e1fbc830c96191ef" "decord==0.6.0 --hash=sha256:51997f20be8958e23b7c4061ba45d0efcd86bffd5fe81c695d0befee0d442976" > /tmp/mm.req && python3 -m pip install --no-cache-dir --no-deps --require-hashes --only-binary=:all: --root-user-action=ignore --disable-pip-version-check -r /tmp/mm.req && rm /tmp/mm.req
