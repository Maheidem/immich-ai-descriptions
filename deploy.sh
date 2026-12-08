#!/usr/bin/env bash
# Standardized build, test, and deploy script for immich-custom-ai-desc (Immich AI Hub) on CT101.
#
# Usage:
#   ./deploy.sh               # build -> pytest gate -> recreate container -> healthcheck
#   ./deploy.sh --build-only  # build -> pytest gate (does NOT restart running container)
#   ./deploy.sh --no-test     # build -> recreate container -> healthcheck (skip pytest)
set -euo pipefail

APP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
IMAGE="immich-custom-ai-desc:latest"
SERVICE="custom-ai-desc"
PROJECT="immich"
PORTAINER_STACK_DIR="/var/lib/docker/volumes/portainer_data/_data/compose/6"

BUILD_ONLY=false
RUN_TESTS=true

for arg in "$@"; do
  case "$arg" in
    --build-only) BUILD_ONLY=true ;;
    --no-test)    RUN_TESTS=false ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

echo "==> [1/4] Building $IMAGE from $APP_DIR"
docker build -t "$IMAGE" "$APP_DIR"

if [ "$RUN_TESTS" = true ]; then
  echo "==> [2/4] Running pytest gate inside $IMAGE"
  docker run --rm --entrypoint bash \
    -v "$APP_DIR/tests:/app/tests:ro" \
    "$IMAGE" -c "pip install -q pytest pytest-anyio && pytest -v tests/"
else
  echo "==> [2/4] Skipping pytest (--no-test)"
fi

if [ "$BUILD_ONLY" = true ]; then
  echo "==> Done (--build-only). Live container was NOT restarted."
  exit 0
fi

echo "==> [3/4] Recreating $SERVICE via Portainer stack 6 compose"
docker compose -p "$PROJECT" \
  -f "$PORTAINER_STACK_DIR/docker-compose.yml" \
  --env-file "$PORTAINER_STACK_DIR/stack.env" \
  up -d --no-deps --force-recreate "$SERVICE"

echo "==> [4/4] Verifying health (/ping and /ml-gateway/stats)"
for i in $(seq 1 20); do
  if [ "$(curl -sS -m 2 http://127.0.0.1:8095/ping 2>/dev/null || true)" = "pong" ]; then
    curl -fsS -m 5 http://127.0.0.1:8095/ml-gateway/stats >/dev/null
    echo "==> Deploy verified OK (http://127.0.0.1:8095 healthy)."
    exit 0
  fi
  sleep 1
done

echo "ERROR: $SERVICE failed healthcheck after 20s" >&2
docker logs --tail 30 immich_custom_ai_desc >&2 || true
exit 1
