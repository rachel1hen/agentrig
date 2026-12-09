#!/usr/bin/env bash
# Run the Unity import check inside the unityci editor image on CI.
#
# UNVERIFIED. This account holds no CI-capable Unity seat, so activation has
# never succeeded anywhere, and Unity Personal licences do not cover shared
# runners. This is written to the documented batchmode activation interface
# and should be expected to need iteration on the first run with real
# credentials -- that iteration is the whole remaining task for this lane.
#
# Credentials arrive only as environment variables. They are never printed,
# and Unity's own log is filtered before it reaches the CI log.

set -euo pipefail

cd "$(dirname "$0")/../.."

EDITOR="${AGENTRIG_UNITY:-/opt/unity/Editor/Unity}"
if [ ! -x "$EDITOR" ]; then
  echo "FAIL: no Unity editor at $EDITOR (set AGENTRIG_UNITY to override)"
  exit 1
fi

: "${UNITY_EMAIL:?UNITY_EMAIL must be set}"
: "${UNITY_PASSWORD:?UNITY_PASSWORD must be set}"
: "${UNITY_SERIAL:?UNITY_SERIAL must be set}"

echo "== activating Unity licence =="
LOG="$(mktemp /tmp/unity-activate.XXXXXX.log)"
set +e
"$EDITOR" -batchmode -quit -nographics \
  -username "$UNITY_EMAIL" -password "$UNITY_PASSWORD" -serial "$UNITY_SERIAL" \
  -logFile "$LOG"
rc=$?
set -e
# Defence in depth: Actions masks secret values in logs, and this catches them
# in anything the editor echoes beyond the masked ranges.
sed -e "s/${UNITY_PASSWORD:-__none__}/***/g" \
    -e "s/${UNITY_SERIAL:-__none__}/***/g" "$LOG" | grep -viE '^\s*$' | tail -25
rm -f "$LOG"
if [ "$rc" -ne 0 ]; then
  echo "FAIL: Unity activation exited $rc - check the seat and credentials"
  exit 1
fi

echo "== importing every recipe =="
rc=0
while IFS= read -r m; do
  # Version-aware: every version dir is manifest.yml and stripping /v1 maps
  # biped/v1 and biped/v2 onto the same outdir.
  dir="out/$(echo "$m" | sed 's#recipes/##;s#/manifest.yml##;s#/#_#g')"
  stem="$(python3 -c "import yaml,sys;print(yaml.safe_load(open(sys.argv[1]).read()).get('id','x').split('/')[0])" "$m")"
  echo "::group::unity $stem"
  python3 verify/run_pipeline.py --manifest "$m" --outdir "$dir" --no-judge
  python3 verify/run_unity_import.py --glb "$dir/${stem}.glb" --manifest "$m" \
    --project "$(mktemp -d /tmp/agentrig-unity.XXXX)"
  || rc=1
  echo "::endgroup::"
done < <(find recipes -mindepth 3 -maxdepth 3 -name manifest.yml | sort)
exit $rc