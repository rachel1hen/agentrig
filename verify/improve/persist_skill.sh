#!/usr/bin/env bash
# Move the accumulating skill state in and out of its branch.
#
#   persist_skill.sh load   [<state.yml>]  — load the branch's state, or seed from template
#   persist_skill.sh commit <message>      — commit whatever changed, per stage
#
# The branch never merges itself: the owner reviews the diff and merges when the
# castle score justifies it. A run that dies mid-stage loses nothing, because
# every stage commits as soon as it finishes and the next run starts from there.

set -euo pipefail

BRANCH="${AGENTRIG_SKILL_BRANCH:-skill/auto}"
ARG2="${2:-}"
STATE="${ARG2:-skills/state.yml}"
# Actions masks GITHUB_TOKEN in logs; actions/checkout configures auth for pushes
# when the job carries `contents: write`. Avoid `set -x` here.
git config --global --add safe.directory "$(pwd)" 2>/dev/null || true
git config user.name "agentrig-skill-bot"
git config user.email "agentrig-skill-bot@users.noreply.github.com"
git config advice.detachedHead false

load() {
  local base_ref
  base_ref="$(git rev-parse HEAD)"
  git fetch --quiet origin "$BRANCH" || true
  if git rev-parse --verify --quiet "refs/remotes/origin/$BRANCH" >/dev/null; then
    git checkout --quiet -B "$BRANCH" "refs/remotes/origin/$BRANCH"
    # Sync code/recipes from the triggering commit while keeping accumulated skills/ state.
    if ! git merge --quiet --no-edit "$base_ref" >/dev/null 2>&1; then
      git merge --abort >/dev/null 2>&1 || true
      git checkout --quiet "$base_ref" -- .
      git checkout --quiet HEAD -- skills/ 2>/dev/null || true
    fi
    echo "skill state loaded from $BRANCH"
  else
    git checkout --quiet -B "$BRANCH" "$base_ref"
    echo "no $BRANCH yet; initialized skill branch from $base_ref"
  fi
  local src_state="skills/state.yml"
  if [ -f "$STATE" ]; then
    src_state="$STATE"
  fi
  if [ -f "$src_state" ]; then
    local src_abs dst_abs
    src_abs="$(python3 -c 'import os,sys;print(os.path.realpath(sys.argv[1]))' "$src_state")"
    dst_abs="$(python3 -c 'import os,sys;print(os.path.realpath(sys.argv[1]))' "$STATE")"
    if [ "$src_abs" != "$dst_abs" ]; then
      mkdir -p "$(dirname "$STATE")"
      cp "$src_state" "$STATE"
    fi
  else
    echo "no $STATE yet; starting fresh state"
    mkdir -p "$(dirname "$STATE")"
  fi
}

commit() {
  local message="${ARG2:-skill: checkpoint}"
  git checkout --quiet -B "$BRANCH" >/dev/null 2>&1 || true
  mkdir -p skills
  git add -A skills/ >/dev/null
  for sf in docs/agentrig/SKILL.md .claude/skills/agentrig/SKILL.md docs/agentrig-video/SKILL.md .claude/skills/agentrig-video/SKILL.md; do
    if [ -f "$sf" ]; then
      git add "$sf" >/dev/null
    fi
  done
  if git diff --cached --quiet; then
    echo "no skill changes to commit"
    return 0
  fi
  git commit --quiet -m "$message"
  git push --quiet origin "$BRANCH"
  echo "pushed skill checkpoint: $message"
}

case "${1:-}" in
  load) load ;;
  commit) commit ;;
  *) echo "usage: persist_skill.sh load|commit [message]" >&2; exit 2 ;;
esac