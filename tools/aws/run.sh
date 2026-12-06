#!/usr/bin/env bash
# Run a command in the project container with fresh, short-lived AWS credentials that exist
# only for that one run (nothing is left behind in your shell to expire later).
#
#   tools/aws/run.sh python3 scripts/cloud_jobs.py follow <job-name>
#   tools/aws/run.sh python3 scripts/cloud_jobs.py sagemaker --submit --follow -- --max-updates 50
#
# Needs a current `aws login` (or other CLI credentials) on the host.

set -euo pipefail

ROOT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"

# Stale exports from an earlier `eval export-credentials` would shadow the login session.
unset AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY AWS_SESSION_TOKEN AWS_CREDENTIAL_EXPIRATION

credentials="$(aws configure export-credentials --format env)" || {
    echo "Could not get AWS credentials. Run 'aws login' and retry." >&2
    exit 1
}
eval "$credentials"
exec "$ROOT_DIR/container.sh" run "$@"
