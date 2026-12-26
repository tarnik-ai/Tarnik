#!/usr/bin/env bash
# Shared by the CUDA, Metal and release builds, run from the source root.
set -eu
version=$(tr -d '\r' < VERSION)
if [[ ! $version =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[a-zA-Z0-9.-]+)?$ ]]; then
    echo "Invalid VERSION" >&2
    exit 1
fi
revision=source
if [[ -e .git ]]; then
    revision=$(git rev-parse HEAD)
    revision=${revision:0:7}
    git diff --quiet HEAD -- csrc VERSION || revision+=-dirty
elif [[ ${GITHUB_SHA:-} =~ ^[a-f0-9]{40}$ ]]; then
    # actions/checkout can export a tarball inside minimal build containers.
    revision=${GITHUB_SHA:0:7}
fi
printf '%s-%s-%s\n' "${QWEN4_FORK_OWNER:-tarnik}" "$version" "$revision"
