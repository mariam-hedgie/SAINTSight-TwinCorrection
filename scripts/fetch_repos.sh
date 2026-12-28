#!/usr/bin/env bash
# Clone the external repos next to this repo and check out the tested commits.
#   bash scripts/fetch_repos.sh            # exact commits from deps/*.lock.repos (default; also moves existing clones)
#   bash scripts/fetch_repos.sh --latest   # newest commit of each tracked branch (deps/*.repos)
# After --latest: rebuild, check the demo, then bash scripts/freeze_repos.sh and commit the lock files.
# --lock and --pull still work as old names for the default and --latest.
set -euo pipefail
source "$(dirname "$0")/config.sh"
mkdir -p "$SRC_WS/src"
# Shared folders (VM/WSL) are owned by the host user; let git work in them.
git config --global --get-all safe.directory 2>/dev/null | grep -qx '\*' || git config --global --add safe.directory '*'

# import_set <target dir> <branches file> <lock file> <mode>
import_set() {
  local dir="$1" branches="$2" lock="$3" mode="$4"
  if [[ "$mode" == latest ]]; then
    vcs import --recursive "$dir" < "$branches"
    vcs pull "$dir"
  elif [[ -f "$lock" ]]; then
    vcs import --recursive "$dir" < "$lock"
  else
    echo "No $(basename "$lock") yet: using branches from $(basename "$branches"). Run freeze_repos.sh to pin them." >&2
    vcs import --recursive --skip-existing "$dir" < "$branches"
  fi
}

case "${1:-}" in
  ""|--lock)       MODE=lock ;;
  --latest|--pull) MODE=latest ;;
  *) echo "Unknown option: $1 (use --latest, or nothing for the pinned commits)" >&2; exit 1 ;;
esac

import_set "$SRC_WS/src" "$REPO_DIR/deps/ros.repos"   "$REPO_DIR/deps/ros.lock.repos"   "$MODE"
import_set "$LAB_DIR"    "$REPO_DIR/deps/tools.repos" "$REPO_DIR/deps/tools.lock.repos" "$MODE"

echo "Repos ready in $SRC_WS/src and $LAB_DIR ($MODE). Next: bash scripts/build.sh"
[[ "$MODE" == latest ]] && echo "When the demo works on these commits: bash scripts/freeze_repos.sh, then commit deps/*.lock.repos."
exit 0
