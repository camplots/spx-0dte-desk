#!/bin/sh
# publish_live.sh -- every PUBLISH_MINUTES, rebuilds branch live-data = main + archived live snapshots, pushes only when there is something new.
# Env: GITHUB_REPO (pushes with the deploy key in /deploykey) (owner/name), PUBLISH_MINUTES (30). Archive: /archive/<YYYYMMDD>/<YYYYMMDDTHHMMSS>.csv
set -u
apk add --no-cache git openssh-client >/dev/null
export GIT_SSH_COMMAND="ssh -i /deploykey/id_ed25519 -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=/work-known_hosts"
git config --global user.name "spx-desk-server"; git config --global user.email "spx-desk-server@users.noreply.github.com"
until [ -d /work/.git ] || git clone -q "git@github.com:$GITHUB_REPO.git" /work; do echo "waiting for deploy key"; sleep 300; done
cd /work; git remote set-url origin "git@github.com:$GITHUB_REPO.git"
while true; do
  if git fetch -q origin main && git checkout -q -B live-data origin/main; then
    cp /code/*.py .                                   # the server's code, so the free page builds with the same fixes
    for dir in $(ls -d /archive/2???????/ 2>/dev/null); do
      d=$(basename "$dir"); day="$(echo "$d" | cut -c1-4)-$(echo "$d" | cut -c5-6)-$(echo "$d" | cut -c7-8)"
      rm -f data/series/spx_chain_${day}_s*.csv          # the archive is the full record for this expiry
      for f in "$dir"*.csv; do [ -e "$f" ] && cp "$f" "data/series/spx_chain_${day}_s$(basename "$f" .csv).csv"; done
    done
    mkdir -p logs lab; cp /research/logs/*.csv logs/ 2>/dev/null; cp /research/lab/*.json /research/lab/*.jsonl lab/ 2>/dev/null
    [ -f /research/journal/paper_trades.csv ] && cp /research/journal/paper_trades.csv paper_trades.csv
    for p in *.py data/series logs lab paper_trades.csv; do [ -e "$p" ] && git add -f "$p"; done
    if ! git diff --cached --quiet; then
      git commit -q -m "Live snapshots $(date -u +%Y-%m-%dT%H:%MZ)"
      if [ "$(git rev-parse HEAD^{tree})" != "$(git rev-parse -q --verify origin/live-data^{tree} 2>/dev/null)" ]; then
        git push -q -f origin live-data && echo "pushed live-data $(date -u +%H:%M) UTC"
      fi
    fi
    git fetch -q origin live-data 2>/dev/null
  else
    echo "github fetch failed $(date -u +%H:%M) UTC"
  fi
  sleep $(( ${PUBLISH_MINUTES:-30} * 60 ))
done
