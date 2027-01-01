#!/bin/bash
# Final system validation: usage fv.sh ARM PASS IDS   (ARM R = model-only reference CROC_ROUTER=0, S = complete system; IDS = all | id,id,..)
# One transient unit croc-fv in crocmonster.slice: 4 vCPU quota, 8 GB, no swap. Per request: wall, cgroup CPU-s (whole application),
# receipt fields (route, model calls, tokens, prompt/gen ms), scoring fixed in prereg: whole-word gold match; unanswered rules below.
export LC_ALL=C
ARM=$1; PASS=$2; IDS=$3; H=$(cd "$(dirname "$0")" && pwd); W=${FV_WORK:?}; P=8196
M=/root/q4/model/Qwen3.6-35B-A3B-GQ3T.gguf; DATA=$W/data_$ARM; OUT=$H/${ARM}${PASS}.tsv
ROUTER=1; [ "$ARM" = R ] && ROUTER=0
sb() { du -sb --exclude=models "$DATA" | cut -f1; }
echo "STORE_BEFORE $ARM$PASS bytes=$(sb)" > $H/${ARM}${PASS}.load
t0=$(date +%s.%N)
systemd-run -q --unit croc-fv --slice=crocmonster.slice -p MemoryMax=8G -p MemorySwapMax=0 -p CPUQuota=400% \
  --setenv=ENG_CH=0.5 --setenv=ENG_NTH=4 --setenv=CROC_ADAPT=0.92 --setenv=CROC_ECACHE_MB=3500 --setenv=CROC_ROUTER=$ROUTER \
  $W/crocmonster serve --model $M --data $DATA --port $P 2>>$W/serve_$ARM.log
for i in $(seq 120); do curl -s -m2 localhost:$P/health >/dev/null && break; sleep 1; done
CG=/sys/fs/cgroup/crocmonster.slice/croc-fv.service
echo "READY $ARM$PASS s=$(echo "$(date +%s.%N)-$t0"|bc -l) cgroup=$CG" >> $H/${ARM}${PASS}.load
cg() { awk '/^usage_usec/{print $2}' "$CG/cpu.stat"; }
MEMF=$(mktemp); ( mc=0; ma=0; while :; do c=$(cat "$CG/memory.current" 2>/dev/null || echo 0); a=$(awk '$1=="anon"{print $2}' "$CG/memory.stat" 2>/dev/null || echo 0)
  [ "$c" -gt "$mc" ] && mc=$c; [ "$a" -gt "$ma" ] && ma=$a; echo "$mc $ma" > "$MEMF"; sleep 1; done ) & SAM=$!
chk() { IFS='|' read -ra G <<< "$2"; for g in "${G[@]}"; do echo "$1" | grep -qiwF -- "$g" && return 0; done; return 1; }
printf "arm\tpass\tid\tcategory\tok\twall_s\tcpu_s\troute\tmodel_calls\tcalls_reused\tprompt_tok\treused_tok\tgen_tok\tprompt_ms\tgen_ms\tanswer\n" > $OUT
C0=$(cg); W0=$(date +%s.%N)
tail -n +2 $H/workload.tsv | while IFS=$'\t' read -r id cat gold q; do
  [ "$IDS" != all ] && ! echo ",$IDS," | grep -q ",$id," && continue
  q=$(printf '%b' "$q"); body=$(jq -nc --arg q "$q" '{temperature:0,max_tokens:1024,messages:[{role:"user",content:$q}]}')
  c0=$(cg); w0=$(date +%s.%N)
  r=$(curl -s -m 1500 localhost:$P/v1/chat/completions -H 'Content-Type: application/json' -d "$body")
  w1=$(date +%s.%N); c1=$(cg)
  echo "$r" | jq -c --arg id "$id" '{id:$id, answer, croc:(.croc|del(.steps))}' >> $W/${ARM}${PASS}.jsonl 2>/dev/null
  a=$(echo "$r" | jq -r '.answer // .choices[0].message.content // ""' 2>/dev/null | tr '\n\t' '  ')
  f() { echo "$r" | jq -r ".croc.$1 // \"\"" 2>/dev/null; }
  route=$(f route); gen=$(f generated_tokens)
  if [ -z "$a" ] || echo "$route" | grep -q budget || [ "${gen:-0}" -ge 1024 ] || echo "$a" | grep -qiE "mehrdeutig|nicht im Kontext|keinen Eintrag|Welche Größe ist gemeint"; then ok=UNANSWERED
  elif chk "$a" "$gold"; then ok=PASS; else ok=FAIL; fi
  printf '%s\t%s\t%s\t%s\t%s\t%.2f\t%.2f\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' $ARM $PASS $id $cat $ok "$(echo "$w1-$w0"|bc -l)" "$(echo "($c1-$c0)/1000000"|bc -l)" \
    "$route" "$(f model_calls)" "$(f model_calls_reused)" "$(f prompt_tokens)" "$(f reused_tokens)" "$gen" "$(f prompt_ms)" "$(f gen_ms)" "${a:0:100}" >> $OUT
done
read mc ma < "$MEMF"; kill $SAM 2>/dev/null; rm -f "$MEMF"
echo "SUMMARY $ARM$PASS wall_total_s=$(echo "$(date +%s.%N)-$W0"|bc -l) cpu_total_s=$(echo "($(cg)-$C0)/1000000"|bc -l) mem_current_max_MiB=$((mc/1048576)) anon_max_MiB=$((ma/1048576))" >> $H/${ARM}${PASS}.load
systemctl stop croc-fv; sleep 2
echo "STORE_AFTER $ARM$PASS bytes=$(sb)" >> $H/${ARM}${PASS}.load
