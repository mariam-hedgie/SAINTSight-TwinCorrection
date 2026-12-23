#!/usr/bin/env bash
# Build AMBF + SAINT. Sources come from $SRC_WS/src, output goes to $BUILD_DIR.
#   bash scripts/build.sh              # everything
#   bash scripts/build.sh AMBF         # only AMBF (good first test)
set -eo pipefail
source "$(dirname "$0")/config.sh"
source "/opt/ros/$ROS_DISTRO/setup.bash"

rosdep install --from-paths "$SRC_WS/src" --ignore-src -r -y || \
  echo "WARNING: rosdep could not install every dependency (see above). If the build fails on a missing package, start there." >&2

ARGS=()
[[ -n "${1:-}" ]] && ARGS=(--packages-up-to "$1")
cd "$BUILD_DIR"
colcon build --base-paths "$SRC_WS/src" \
  --build-base "$BUILD_DIR/build" --install-base "$BUILD_DIR/install" \
  --cmake-args -DCMAKE_BUILD_TYPE=Release "${ARGS[@]}"
echo "Built. Load it with: source scripts/env.sh"
