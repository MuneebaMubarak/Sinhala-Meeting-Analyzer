#!/bin/sh
set -e

# If GOOGLE_CREDENTIALS_JSON is set, write it to a file and point the SDK at it.
# This allows the JSON content to be injected as an environment variable (e.g. from
# Azure Container Apps secrets) while still satisfying the SDK's expectation of a
# file path in GOOGLE_APPLICATION_CREDENTIALS.
if [ -n "$GOOGLE_CREDENTIALS_JSON" ]; then
  printf '%s' "$GOOGLE_CREDENTIALS_JSON" | base64 -d > /tmp/gcp-credentials.json
  export GOOGLE_APPLICATION_CREDENTIALS=/tmp/gcp-credentials.json
fi

exec "$@"
