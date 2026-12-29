#!/bin/bash
# TC-CV: one-time CPU-only validation. usage: tc_cv.sh ARM URL CGROUP_DIR AUTH_HEADER_OR_EMPTY
# Per item: wall s, cgroup CPU-s, completion tokens, end-to-end tok/s, server-reported decode/prompt tok/s (if any), PASS/FAIL.
# Background sampler: max cgroup memory.current and anon (bytes) at 1 s.
export LC_ALL=C
ARM=$1; U=$2; CG=$3; AUTH=$4
[ "$AUTH" = "@key" ] && AUTH="Authorization: Bearer $(cat <bearer-key-file>)"
G=<items>/qa_hard.tsv
cg() { awk '/^usage_usec/{print $2}' "$CG/cpu.stat"; }
hb() { awk '/^cpu /{print $2+$3+$4+$7+$8, $2+$3+$4+$5+$6+$7+$8}' /proc/stat; }
MEMF=$(mktemp); ( mc=0; ma=0; while :; do c=$(cat "$CG/memory.current" 2>/dev/null || echo 0); a=$(awk '$1=="anon"{print $2}' "$CG/memory.stat" 2>/dev/null || echo 0)
  [ "$c" -gt "$mc" ] && mc=$c; [ "$a" -gt "$ma" ] && ma=$a; echo "$mc $ma" > "$MEMF"; sleep 1; done ) & SAM=$!
chk() { IFS='|' read -ra W <<< "$2"; for w in "${W[@]}"; do echo "$1" | grep -qiwF -- "$w" && return 0; done; return 1; }
echo -e "arm\titem\tok\twall_s\tcpu_s\thost_busy\ttok\te2e_tok_s\tsrv_decode_tok_s\tsrv_prompt_tok_s\tthought\tanswer"
p=0; n=0; C0=$(cg); W0=$(date +%s.%N)
while IFS=$'\t' read -r q want; do [ -z "$want" ] && continue; n=$((n+1))
  body=$(jq -n --arg q "$q" '{temperature:0,max_tokens:1024,messages:[{role:"user",content:$q}]}')
  c0=$(cg); read b0 t0 <<< "$(hb)"; w0=$(date +%s.%N)
  if [ -n "$AUTH" ]; then r=$(curl -s -m 900 -H "$AUTH" -H 'Content-Type: application/json' "$U/v1/chat/completions" -d "$body")
  else r=$(curl -s -m 900 -H 'Content-Type: application/json' "$U/v1/chat/completions" -d "$body"); fi
  w1=$(date +%s.%N); c1=$(cg); read b1 t1 <<< "$(hb)"
  a=$(echo "$r" | jq -r '.choices[0].message.content // "ERR"' 2>/dev/null | tr '\n\t' '  '); nt=$(echo "$r" | jq -r '.usage.completion_tokens // 0' 2>/dev/null)
  dps=$(echo "$r" | jq -r '.timings.predicted_per_second // ""' 2>/dev/null); pps=$(echo "$r" | jq -r '.timings.prompt_per_second // ""' 2>/dev/null)
  th=$(echo "$r" | jq -r '.adapt.thought // "" | tostring' 2>/dev/null)
  ok=FAIL; chk "$a" "$want" && { ok=PASS; p=$((p+1)); }
  wall=$(echo "$w1-$w0"|bc -l)
  printf '%s\tq%02d(%s)\t%s\t%.2f\t%.2f\t%.3f\t%s\t%.2f\t%s\t%s\t%s\t%s\n' "$ARM" "$n" "$want" "$ok" "$wall" "$(echo "($c1-$c0)/1000000"|bc -l)" \
    "$(echo "($b1-$b0)/($t1-$t0)"|bc -l)" "$nt" "$(echo "$nt/$wall"|bc -l)" "$dps" "$pps" "$th" "${a:0:80}"
done < "$G"
read mc ma < "$MEMF"; kill $SAM 2>/dev/null; rm -f "$MEMF"
printf 'SUMMARY\t%s\t%d/%d\twall_total_s=%.1f\tcpu_total_s=%.1f\tmem_current_max_MiB=%d\tanon_max_MiB=%d\n' "$ARM" "$p" "$n" \
  "$(echo "$(date +%s.%N)-$W0"|bc -l)" "$(echo "($(cg)-$C0)/1000000"|bc -l)" $((mc/1048576)) $((ma/1048576))
