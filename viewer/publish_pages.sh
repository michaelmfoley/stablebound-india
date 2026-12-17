#!/usr/bin/env sh
# Publish the built viewer to the `gh-pages` branch as a single-commit site.
#
# GitHub Pages serves a branch as static files. The viewer is one self-contained
# HTML file (no external scripts, styles or data), so the site is just
# `index.html` plus an empty `.nojekyll` (which tells Pages not to run Jekyll).
#
# The branch is rebuilt from scratch every time -- one commit, no parent -- so
# its history never grows by two megabytes per rebuild, and the commit message
# records which `main` commit the viewer was built from. Nothing here touches
# the working tree or the current branch: the tree object is assembled through a
# temporary index and committed with plumbing commands.
#
# Usage (normally via `make pages`):
#     viewer/publish_pages.sh [path/to/viewer.html] [branch]
# then
#     git push --force origin gh-pages
set -eu

VIEWER=${1:-out/viewer/stable_boundary_viewer.html}
BRANCH=${2:-gh-pages}
PY=${PY:-python}

[ -f "$VIEWER" ] || { echo "publish_pages: $VIEWER not found; run 'make viewer' first" >&2; exit 2; }

# The build must be reproducible before it is published: rebuild to a temporary
# file and refuse if the bytes differ from the file about to be committed.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
# --- keep the check rebuild out of out/manifest.json (begin, 2026-12-17) --- why: without
# --manifest the rebuild recorded itself in out/manifest.json, replacing the published page's
# entry with tmp/rebuild.html (a file deleted on exit), so the manifest held no checksum for the
# page this script publishes. The rebuild's entry now goes to a manifest in the same temp folder.
"$PY" viewer/build_viewer.py --out "$tmp/rebuild.html" --manifest "$tmp/manifest.json" >/dev/null
# --- keep the check rebuild out of out/manifest.json (end) ---
cmp -s "$VIEWER" "$tmp/rebuild.html" || {
  echo "publish_pages: viewer is not byte-reproducible; not publishing" >&2; exit 1; }

src=$(git rev-parse --short HEAD)
html=$(git hash-object -w "$VIEWER")
empty=$(git hash-object -w /dev/null)
export GIT_INDEX_FILE="$tmp/index"
git update-index --add --cacheinfo "100644,$html,index.html"
git update-index --add --cacheinfo "100644,$empty,.nojekyll"
tree=$(git write-tree)
unset GIT_INDEX_FILE
commit=$(git commit-tree "$tree" -m "Interactive viewer built from $src

Single self-contained HTML file produced by 'make viewer' (viewer/build_viewer.py)
at commit $src of the main branch. This branch is regenerated whole on each
publish and has no history of its own.")
git branch -f "$BRANCH" "$commit"
echo "publish_pages: $BRANCH -> $commit ($(wc -c < "$VIEWER") bytes, built from $src)"
echo "publish_pages: now run  git push --force origin $BRANCH"
