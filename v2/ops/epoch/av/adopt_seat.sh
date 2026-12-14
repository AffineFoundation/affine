#!/bin/bash
# adopt_seat.sh UID HOTKEY BATCH SEAT : epoch prepare_cmd (Validator 2026-12-14). Moves the staged seat uid-hk8-batch8 (prep-epoch1-carry,
# then prep-epoch1-new) to seats/SEAT. Exit 0 when seats/SEAT exists afterwards.
R=/home/operator/sn120-liquid; U=$1; HK=$2; B=$3; SEAT=$4; K="$U-$(echo $HK | cut -c1-8)-$(echo $B | cut -c1-8)"
[ -d $R/seats/$SEAT ] && exit 0
for st in prep-epoch1-carry prep-epoch1-new; do
  if [ -d $R/$st/$K ]; then mv $R/$st/$K $R/seats/$SEAT && exit 0; fi
done
echo "adopt_seat: no staged seat for $K" >&2; exit 3
