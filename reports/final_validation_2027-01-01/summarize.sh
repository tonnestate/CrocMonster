#!/bin/sh
# summarize.sh FILE.tsv: per-pass totals from fv.sh output (gawk)
gawk -F'\t' 'NR>1{n++; ok[$5]++; if($16 ~ /Keine gepr/) ab++; w+=$6; c+=$7; lat[n]=$6; mc+=$9; mr+=$10; pt+=$11; rt+=$12; gt+=$13; if($9>0){nm++; mpt+=$11; mgt+=$13; pm+=$14; gm+=$15} }
  END{ asort(lat); med=(n%2)?lat[(n+1)/2]:(lat[n/2]+lat[n/2+1])/2;
  printf "items %d PASS %d FAIL %d (abstain %d) UNANSWERED %d\nwall_sum %.1f s, median latency %.2f s\ncpu_sum %.1f s, cpu per correct %.1f s\nmodel_calls %d, calls_reused %d, items_with_model_call %d\nprompt_tok %d (reused %d), gen_tok %d\n",
    n, ok["PASS"], ok["FAIL"], ab, ok["UNANSWERED"], w, med, c, c/(ok["PASS"]?ok["PASS"]:1), mc, mr, nm, pt, rt, gt;
  if(pm>0) printf "prefill %.2f tok/s (%d tok / %.1f s), decode %.2f tok/s (%d tok / %.1f s)\n", mpt/(pm/1000), mpt, pm/1000, mgt/(gm/1000), mgt, gm/1000 }' "$1"
