#!/usr/bin/env bash
# Juan's demo: voxel phantom + drill replaying recorded Atracsys motion.
# Opens tmux with two panes. Press Enter in the LEFT pane (AMBF) first, then the right.
# The launch script lives in Juan's repo, at the commit pinned in deps/ros.lock.repos.
set -euo pipefail
source "$(dirname "$0")/config.sh"
SAINT_ROOT="$SRC_WS/src/saint/volumetric_drilling_saint"
DEMO="scripts/tmux/saint_demo.sh"
if [[ ! -f "$SAINT_ROOT/$DEMO" ]]; then
  echo "Not found: $SAINT_ROOT/$DEMO" >&2
  echo "Check out the pinned commits and rebuild: bash scripts/fetch_repos.sh && bash scripts/build.sh" >&2
  exit 1
fi
if [[ ! -f "$BUILD_DIR/install/setup.bash" ]]; then
  echo "No build in $BUILD_DIR. Run: bash scripts/build.sh" >&2
  exit 1
fi
cd "$SAINT_ROOT"
bash "$DEMO" "$BUILD_DIR/install/setup.bash"
