#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

# .env lives one level up from the script
ENV_FILE="$SCRIPT_DIR/../.env"

if [[ -f "$ENV_FILE" ]]; then
  set -a
  # shellcheck disable=SC1091
  source "$ENV_FILE"
  set +a
  echo "✓ loaded $ENV_FILE"
else
  echo "⚠ no .env found at $ENV_FILE, using existing environment"
fi

# Sanity-check required vars
: "${DB_USER:?DB_USER is not set}"
: "${DB_PASSWORD:?DB_PASSWORD is not set}"
: "${DB_NAME:?DB_NAME is not set}"
: "${JWT_KEY:?JWT_KEY is not set}"

# Optional: activate venv (look one level up too, since .env is there)
if [[ -d "$SCRIPT_DIR/../.venv" ]]; then
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/../.venv/bin/activate"
elif [[ -d "$SCRIPT_DIR/.venv" ]]; then
  # shellcheck disable=SC1091
  source "$SCRIPT_DIR/.venv/bin/activate"
fi

# Arguments: first positional is the alembic command (default: upgrade head)
CMD="${1:-upgrade}"
shift || true

case "$CMD" in
  upgrade)
    echo "→ alembic upgrade ${1:-head}"
    alembic upgrade "${1:-head}"
    ;;
  revision)
    MSG="${1:-auto migration}"
    echo "→ alembic revision --autogenerate -m \"$MSG\""
    alembic revision --autogenerate -m "$MSG"
    ;;
  downgrade)
    echo "→ alembic downgrade ${1:--1}"
    alembic downgrade "${1:--1}"
    ;;
  current)
    alembic current
    ;;
  history)
    alembic history --verbose
    ;;
  *)
    echo "→ alembic $CMD $*"
    alembic "$CMD" "$@"
    ;;
esac

echo "✓ done"