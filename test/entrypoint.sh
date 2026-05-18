#!/usr/bin/env bash
set -euo pipefail

# Use local config by default; allow override: CONFIG_FILE=/path/to/xxx.yaml ./entrypoint.sh ...
CONFIG_FILE="${CONFIG_FILE:-./config/config.yaml}"

if [[ -f "$CONFIG_FILE" ]]; then
  # Read each line as "key: value", ignoring empty lines and comments
  while IFS= read -r line || [[ -n "$line" ]]; do
    # Trim leading/trailing whitespace
    line="$(printf '%s' "$line" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
    [[ -z "$line" || "$line" =~ ^# ]] && continue
    [[ "$line" != *:* ]] && continue

    key="${line%%:*}"; rest="${line#*:}"
    key="$(printf '%s' "$key" | xargs)"
    value="$(printf '%s' "${rest:-}" | sed 's/#.*$//' | xargs)"
    # Remove surrounding quotes
    value="$(printf '%s' "$value" | sed -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//")"

    # Convert key to uppercase environment variable name
    env_name="$(printf '%s' "$key" | tr '[:lower:]-.' '[:upper:]__' | sed 's/[^A-Z0-9_]/_/g')"
    export "$env_name"="$value"
  done < "$CONFIG_FILE"
else
  echo "Config not found: $CONFIG_FILE (skip loading)"
fi

ACCESS_TOKEN="$(gcloud auth print-access-token)"
export ACCESS_TOKEN

# Execute the provided command
exec "$@"