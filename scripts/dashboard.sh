#!/usr/bin/env bash
# Set up and start the K158 dashboard in one go (safe to re-run: every step is skipped when already done).
#   scripts/dashboard.sh                 install pixi + the sam3 environment, fetch the orthophoto and design file, start on port 8097
#   scripts/dashboard.sh --port 8098     any further arguments are passed to `pixi run dashboard`
#   SKIP_START=1 scripts/dashboard.sh    set up only
# Needs: Linux, a CUDA 12+ driver, and a Hugging Face login with access to ctrl-rwth/hackathon-2026 and facebook/sam3.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

CHALLENGE="challenges/eyes-in-the-sky"
DATA="data/hackathon-2026"
ORTHO="$CHALLENGE/orthophotos/K158_2026-11-05.tif"
DESIGN="$CHALLENGE/design/K158N-DGM-OKD-V2.xml"

step() { printf '\n==> %s\n' "$*"; }

# 1. pixi
export PATH="$HOME/.pixi/bin:$HOME/.local/bin:$PATH"
if ! command -v pixi >/dev/null 2>&1; then
  step "installing pixi"
  curl -fsSL https://pixi.sh/install.sh | bash
fi
echo "pixi $(pixi --version | awk '{print $2}')"

# 1b. Codex CLI
if ! command -v codex >/dev/null 2>&1; then
  step "installing the Codex CLI"
  curl -fsSL https://chatgpt.com/codex/install.sh | sh
fi

# 2. environments (default for hf, sam3 for the dashboard)
step "installing the sam3 environment (first run downloads several GB)"
pixi install -e sam3

# 3. Hugging Face login
step "checking the Hugging Face login"
if ! pixi run hf auth whoami >/dev/null 2>&1; then
  echo "not logged in; paste a token with access to ctrl-rwth/hackathon-2026 and facebook/sam3"
  pixi run hf auth login
fi
pixi run hf auth whoami | head -1

# 4. data (git-ignored; do not commit or publish it)
step "fetching the K158 orthophoto and design surface into $DATA/"
if [[ -f "$DATA/$ORTHO" && -f "$DATA/$DESIGN" ]]; then
  echo "already present"
else
  pixi run hf download ctrl-rwth/hackathon-2026 --repo-type dataset --local-dir "$DATA" \
    --include "$ORTHO" --include "$DESIGN"
fi

# 5. start
if [[ "${SKIP_START:-0}" == "1" ]]; then
  step "setup done (SKIP_START=1); start later with: pixi run dashboard"
  exit 0
fi
step "starting the dashboard (forward the port to open it remotely; Ctrl-C stops)"
exec pixi run dashboard "$@"
