#!/bin/bash
# GitHub -> affine.io auto-deploy. Polls AffineFoundation/affine main; when the tree of website/ changes, builds a release
# under /var/www/affine-site/releases/<UTC stamp> and atomically flips /var/www/affine-site/current.
# Any failure leaves the live site untouched. Safe to run concurrently (flock) and repeatedly (no-op when unchanged).
# Usage: deploy.sh [--force]   (--force redeploys even if the website/ tree is unchanged)
set -euo pipefail
FORCE="$*"; STAGE=
B=/home/operator/affine-site-autodeploy; REPO=$B/repo; W=/var/www/affine-site; REL=$W/releases
SITE_PATH=website; BRANCH=main; KEEP=6
mkdir -p $B; exec 9>$B/.lock; flock -n 9 || exit 0
log(){ echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) $*" | tee -a $B/deploy.log >&2; }
cleanup(){ rc=$?; if [ $rc -ne 0 ]; then log "FAILED rc=$rc (live site untouched)"; fi; if [ -n "$STAGE" ]; then rm -rf "$STAGE"; fi; }
trap cleanup EXIT
cd $REPO
git fetch -q --depth 1 origin $BRANCH
SHA=$(git rev-parse FETCH_HEAD); TREE=$(git rev-parse FETCH_HEAD:$SITE_PATH)
if [ "$FORCE" != "--force" ] && [ -f $B/LAST_TREE ] && [ "$(cat $B/LAST_TREE)" = "$TREE" ] && [ "$(readlink $W/current)" != "$W/empty" ]; then exit 0; fi
STAGE=$(mktemp -d $B/stage.XXXXXX)
git archive FETCH_HEAD $SITE_PATH | tar -x -C $STAGE
S=$STAGE/$SITE_PATH
# not served: sources/tools/QA, and the live documents the validator owns (llms.txt, robots.txt)
rm -rf $S/review $S/__pycache__ $S/llms.txt $S/robots.txt $S/_headers $S/CONTEXT.md $S/README.md
find $S -mindepth 1 \( -name '*.py' -o -name '*.sh' -o -name '*.md' -o -name '.*' -o -name '*.raw' -o -name '*.pyc' \) -prune -exec rm -rf {} +
# cache-busting (t1216u/t1217u 2026-12-13): local .js/.css/.ico/.svg/.png src/href in *.html get ?v=<short sha> (replacing any ?v=...);
# external http(s)://, protocol-relative //, data: and /api/ URLs are left alone.
SHORT=$(git rev-parse --short=7 FETCH_HEAD)
find $S -name '*.html' -type f -print0 | xargs -0 -r perl -pi -e 's{\b(src|href)="(?!https?:|//|/api/|data:)([^"?#]+\.(?:js|css|ico|svg|png))(?:\?v=[^"#]*)?"}{$1="$2?v='"$SHORT"'"}g'
grep -q "chapters.js?v=$SHORT" $S/index.html || { log "validation failed: cache-busting rewrite"; exit 1; }
for f in index.html dashboard.html developers.html site.css site.js base.css chapters.js; do test -s $S/$f || { log "validation failed: $f missing or empty"; exit 1; }; done
grep -q "Open Recursive Intelligence" $S/index.html || { log "validation failed: index.html content"; exit 1; }
STAMP=$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $REL
cp -a $S $REL/$STAMP.tmp && chmod -R a+rX $REL/$STAMP.tmp && mv $REL/$STAMP.tmp $REL/$STAMP
ln -sfn $REL/$STAMP $W/current.tmp && mv -T $W/current.tmp $W/current
echo $TREE > $B/LAST_TREE; echo $SHA > $B/LAST_COMMIT
ls -1d $REL/2*Z | head -n -$KEEP | xargs -r rm -rf
log "deployed commit $SHA tree $TREE -> releases/$STAMP"
