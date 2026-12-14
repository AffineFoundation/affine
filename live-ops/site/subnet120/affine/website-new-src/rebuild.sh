#!/bin/bash
# Rebuild the new affine.io static site from the live public files on this box, then atomically switch
# /home/operator/subnet120/affine/website-new to the new release. A failed build leaves the current release serving.
set -euo pipefail
A=/home/operator/subnet120/affine; SRC=$A/website-new-src; WEB=$A/website; W=/var/www/affine-site; REL=$W/releases   # served from /var/www (caddy cannot read /home/operator)
exec 9>$SRC/.rebuild.lock; flock -n 9 || exit 0
cp $WEB/llms.txt $WEB/mining.json $WEB/site-data.json $WEB/miner-supply.json $WEB/reg-cost-recent.json $SRC/raw/
cp $WEB/public/winner-stats.json $SRC/raw/winner-stats.json
[ -e $SRC/PAUSED ] && { echo "paused (rollback in effect)"; exit 0; }
rm -rf $SRC/site && cp -a $SRC/site-base $SRC/site && $SRC/.venv/bin/python $SRC/src/build.py >/dev/null
# llms.txt and robots.txt stay with the dash (live document, real robots); _headers is a Pages-only file
rm -f $SRC/site/llms.txt $SRC/site/robots.txt $SRC/site/_headers
$SRC/.venv/bin/python $SRC/server/live_api.py $WEB $SRC/site --once && mv $SRC/site/api/live.json $SRC/site/live-snapshot.json && rmdir $SRC/site/api
test -s $SRC/site/index.html && test -s $SRC/site/live/index.html && test -s $SRC/site/docs/index.html
STAMP=$(date -u +%Y%m%dT%H%M%SZ); mkdir -p $REL; cp -a $SRC/site $REL/$STAMP && chmod -R a+rX $REL/$STAMP
ln -sfn $REL/$STAMP $W/current.tmp && mv -T $W/current.tmp $W/current
ls -1d $REL/2* | head -n -6 | xargs -r rm -rf   # keep the 6 newest releases
echo "current -> $STAMP"
