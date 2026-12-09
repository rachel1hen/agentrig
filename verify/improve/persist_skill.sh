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
STATE="${2:?usage: persist_skill.sh load|commit [message]}"
# The token is injected into the remote URL and never echoed; Actions masks it in
# logs and the `set -x` path below is deliberately avoided.
git config user.name "agentrig-skill-bot"
git config user.email "agentrig-skill-bot@users.noreply.github.com"
git config advice.detachedHead false

load() {
  git fetch --quiet origin "$BRANCH" "$(git symbolic-ref --short HEAD)" || true
  if git rev-parse --verify --quiet "refs/remotes/origin/$BRANCH" >/dev/null; then
    git checkout --quiet "$BRANCH"
    git merge --quiet --no-edit "origin/$(git symbolic-ref --short HEAD)" \
      || echo "note: skill branch did not fast-forward to this commit; using it as-is"
    echo "skill state loaded from $BRANCH"
  else
    echo "no $BRANCH yet; starting the skill branch from HEAD"
  fi
  if [ -f skills/state.yml ]; then
    cp skills/state.yml "$STATE"
  else
    return 1
  fi
}

commit() {
  local message="${1:-skill: checkpoint}"
  mkdir -p skills
  git add -A skills/ >/dev/null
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