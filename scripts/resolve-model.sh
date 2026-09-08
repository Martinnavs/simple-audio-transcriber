#!/usr/bin/env bash
# Resolves a MODEL/DUAL_MODEL_A/DUAL_MODEL_B value to a local model
# directory when OFFLINE mode is on, by looking it up in models.env.
# Passes the value through unchanged if it's already a path (contains "/"),
# if OFFLINE isn't set, if models.env is missing, or if there's no matching
# entry - so preset names still work as before in every non-offline case.
set -euo pipefail

name="$1"
models_env="$2"
offline="$3"

if [[ "$name" == */* ]] || [ -z "$offline" ] || [ ! -f "$models_env" ]; then
    echo "$name"
    exit 0
fi

set -a
# shellcheck source=/dev/null
. "$models_env"
set +a

key="MODEL_$(echo "$name" | tr '[:lower:]-' '[:upper:]_')"
resolved="${!key:-}"

if [ -n "$resolved" ]; then
    echo "$resolved"
else
    echo "$name"
fi
