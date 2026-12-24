#!/usr/bin/env bash
set -euo pipefail

# Reproducible build & bare-metal benchmark runner for bpath-rattle (-O3).
# Requirements:
#   - x86-64 Linux with AVX2, >= 32 GiB RAM, Bazelisk installed as `bazel`
#   - Bootstrapped Rattle compiler at ../rattle/build/rattle
#   - Optional: pass BENCH_HOST=<user@host> to run the binary on a remote
#     bare-metal Linux host (staged under /tmp on tmpfs, cleaned up on exit).

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RATTLE_DIR="$(cd "$ROOT/../rattle" && pwd)"
TIER="${TIER:-}"
BENCH_HOST="${BENCH_HOST:-}"
CPU_CORE="${CPU_CORE:-2}"
EXTRA_ARGS=("$@")

if [[ ! -x "$RATTLE_DIR/build/rattle" ]]; then
  echo "error: missing bootstrapped compiler at $RATTLE_DIR/build/rattle" >&2
  echo "run: (cd $RATTLE_DIR/../antt && rustup target add x86_64-unknown-linux-musl) && (cd $RATTLE_DIR && ./bootstrap.sh)" >&2
  exit 1
fi

BAZEL_FLAGS=()
if [[ -n "$TIER" ]]; then
  BAZEL_FLAGS+=("--define=tier=$TIER")
fi

echo "==> Building //:bpath_bench with Rattle -O3 whole_program=True ${BAZEL_FLAGS[*]:-}"
(cd "$ROOT" && bazel build "${BAZEL_FLAGS[@]}" //:bpath_bench)

BIN="$ROOT/bazel-bin/bench/bpath_bench"
if [[ ! -x "$BIN" ]]; then
  echo "error: expected binary at $BIN" >&2
  exit 1
fi

if [[ -n "$BENCH_HOST" ]]; then
  REMOTE_TMP="$(ssh "$BENCH_HOST" 'mktemp -d /tmp/bpath-rattle.XXXXXX')"
  cleanup() { ssh "$BENCH_HOST" "rm -rf '$REMOTE_TMP'" || true; }
  trap cleanup EXIT
  scp -q "$BIN" "$BENCH_HOST:$REMOTE_TMP/bpath_bench"
  echo "==> Running on $BENCH_HOST (taskset -c $CPU_CORE)"
  ssh "$BENCH_HOST" "chmod +x '$REMOTE_TMP/bpath_bench' && taskset -c '$CPU_CORE' '$REMOTE_TMP/bpath_bench' ${EXTRA_ARGS[*]:-}"
else
  echo "==> Running locally (taskset -c $CPU_CORE)"
  taskset -c "$CPU_CORE" "$BIN" "${EXTRA_ARGS[@]:-}"
fi
