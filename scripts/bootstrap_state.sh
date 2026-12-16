#!/usr/bin/env bash
# One-time setup for the weekly GitHub Actions job (run from the repo root, after
# `uv run trendpulse train-final` and one local `uv run trendpulse weekly`).
#
# Creates two releases in this repository and uploads:
#   state  the base data the job needs (~4 GB in <2 GB parts) and the current delta
#   live   the latest published predictions (what the dashboard reads)
# Needs the GitHub CLI, logged in with write access (`gh auth login`).
set -euo pipefail

out=data/state-upload
rm -rf "$out"
uv run trendpulse state pack base "$out"
uv run trendpulse state pack delta "$out"
ls -lh "$out"

gh release view state >/dev/null 2>&1 || gh release create state --title "Weekly job state" \
  --notes "Data the weekly job carries between runs. Not a software release." --prerelease
gh release upload state "$out"/*.tar "$out"/*.json --clobber

gh release view live >/dev/null 2>&1 || gh release create live --title "Live predictions" \
  --notes "Latest weekly predictions, read by the dashboard. Updated every Tuesday." --prerelease
gh release upload live data/live/out/*.json data/live/out/*.parquet data/live/out/predictions/*.parquet --clobber
rm -rf "$out"
echo "Done. Add the TRENDPULSE_CONTACT secret: gh secret set TRENDPULSE_CONTACT"
