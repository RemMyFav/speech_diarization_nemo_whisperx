#!/usr/bin/env bash
set -euo pipefail

# Path inside container where config/ will be copied
CONFIG_FILE="/app/config/config.yaml"

if [ ! -f "$CONFIG_FILE" ]; then
  echo "Config file not found: $CONFIG_FILE"
  echo "Continuing with existing environment variables."
else
  # Read file line by line
  while IFS= read -r line || [ -n "$line" ]; do
    # Trim leading/trailing whitespace
    line="$(printf '%s' "$line" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"

    # Skip empty lines and comments
    [ -z "$line" ] && continue
    case "$line" in
      \#*) continue ;;
    esac

    # Split at first colon
    if [[ "$line" != *:* ]]; then
      # Not a key:value line — skip
      continue
    fi
    key="${line%%:*}"
    rest="${line#*:}"

    # Trim whitespace around key and value
    key="$(printf '%s' "$key" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"
    value="$(printf '%s' "$rest" | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//')"

    # Remove surrounding quotes (single or double)
    value="$(printf '%s' "$value" | sed -e 's/^"//' -e 's/"$//' -e "s/^'//" -e "s/'$//")"

    # Remove inline comment after value (simple): cut at first #
    value="${value%%#*}"
    # Trim trailing whitespace again
    value="$(printf '%s' "$value" | sed -e 's/[[:space:]]*$//')"

    # Uppercase key and sanitize (replace non-alnum with underscore)
    env_name="$(printf '%s' "$key" | tr '[:lower:]' '[:upper:]' | sed 's/[^A-Z0-9_]/_/g')"

    # Export
    export "$env_name"="$value"
  done < "$CONFIG_FILE"
fi

# For debugging (uncomment if needed)
# echo "Exported env vars from $CONFIG_FILE:"
# env | sort

# Exec the command provided as arguments (so the uvicorn process inherits the env)
if [ "$#" -gt 0 ]; then
  exec "$@"
else
  # No command passed; start a shell for debugging
  exec /bin/bash
fi
