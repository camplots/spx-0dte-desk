#!/bin/sh
# research_daily.sh -- after each close, turns the day's archived snapshots into a research session (logs/<date>.csv), paper trades and re-run rules.
cd /app
while true; do
  for dir in $(ls -d /archive/2???????/ 2>/dev/null | sort); do
    d=$(basename "$dir"); day="$(echo "$d" | cut -c1-4)-$(echo "$d" | cut -c5-6)-$(echo "$d" | cut -c7-8)"
    [ -f "logs/$day.csv" ] || [ -f "lab/failed-$day" ] && continue
    [ "$(TZ=America/New_York date +%Y%m%d%H%M)" -ge "${d}1620" ] || continue
    echo "research: building session $day"
    python store.py settle "$day"
    ARCHIVE_DAY="$dir" python live.py --feed archive_feed:ArchiveFeed --date "$day" --reopt || { rm -f "logs/$day.csv"; touch "lab/failed-$day"; echo "research: $day failed, skipped (delete lab/failed-$day to retry)"; }
    python store.py journal journal/paper_trades.csv
  done
  sleep 600
done
