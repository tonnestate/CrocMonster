#!/bin/bash
# TC-CV baseline arm: usage tc_cv_b.sh B0|B1 ; starts llama-server via server-8g.sh on port 8096, measures load time, runs tc_cv.sh, stops it.
export LC_ALL=C
ARM=$1; D=<work>; PORT=8096
if [ "$ARM" = B0 ]; then export CROC_VDOT=0 CROC_PREFETCH=off CROC_COLD=0; fi
t0=$(date +%s.%N)
<server-start-8g.sh> $PORT 2h > $D/tc_cv/$ARM.server.log 2>&1 &
for i in $(seq 1 600); do sleep 1; pid=$(pgrep -x llama-server | head -1); [ -n "$pid" ] && curl -s -m 2 http://127.0.0.1:$PORT/health | grep -q ok && break; done
t1=$(date +%s.%N)
pid=$(pgrep -x llama-server | head -1)
CG=/sys/fs/cgroup$(awk -F: '$1=="0"{print $3}' /proc/$pid/cgroup)
echo "LOAD $ARM pid=$pid load_s=$(echo "$t1-$t0"|bc -l) cgroup=$CG preload=$(tr '\0' '\n' < /proc/$pid/environ | grep -E '^(LD_PRELOAD|CROC_VDOT|CROC_PREFETCH|CROC_FA_TILE_MIN)=' | tr '\n' ' ')" > $D/tc_cv/$ARM.load
$D/tc_cv.sh $ARM http://127.0.0.1:$PORT "$CG" "" > $D/tc_cv/$ARM.tsv 2> $D/tc_cv/$ARM.err
kill $pid; for i in $(seq 1 30); do kill -0 $pid 2>/dev/null || break; sleep 1; done
echo "STOPPED $ARM $(date +%T)" >> $D/tc_cv/$ARM.load
