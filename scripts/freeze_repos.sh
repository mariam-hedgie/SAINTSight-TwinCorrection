#!/usr/bin/env bash
# Record the exact commits currently checked out, so everyone runs the same code and results
# can be reproduced. Writes deps/ros.lock.repos and deps/tools.lock.repos.
set -euo pipefail
source "$(dirname "$0")/config.sh"

{ echo "# Exact commits, frozen $(date +%F). Refresh with: bash scripts/freeze_repos.sh"
  vcs export --exact "$SRC_WS/src"; } > "$REPO_DIR/deps/ros.lock.repos"

# The tools sit directly in the lab folder, so pin each repo listed in tools.repos.
python3 - "$REPO_DIR/deps/tools.repos" "$LAB_DIR" > "$REPO_DIR/deps/tools.lock.repos" <<'PY'
import subprocess, sys, datetime, yaml
src, lab = sys.argv[1:]
repos = yaml.safe_load(open(src))["repositories"]
for name, r in repos.items():
    r["version"] = subprocess.check_output(
        ["git", "-C", f"{lab}/{name}", "rev-parse", "HEAD"], text=True).strip()
print(f"# Exact commits, frozen {datetime.date.today()}. Refresh with: bash scripts/freeze_repos.sh")
yaml.safe_dump({"repositories": repos}, sys.stdout, sort_keys=False)
PY

echo "Wrote deps/ros.lock.repos and deps/tools.lock.repos. Commit them with your results."
