#!/bin/bash
# RustedDuck standalone vs DuckDB 2.0.1 under identical limits: 4 pinned CPUs (AllowedCPUs=0-3, CPUQuota 400 %), 8 GB, no swap;
# DuckDB threads=4, memory_limit 6GB; RustedDuck release CLI (rd-work 4c355cd1) default threads.
# Parts: (1) TPC-H SF0.1, 22 queries, 1 fresh process per query per engine, on copies of the existing databases;
# (2) operational assessment workload, regression + scale batches at M0/M1/M2 via the existing native-check runner;
# (3) incremental reassessment: not rerun, existing receipts reused (workloads/decision-equivalence-v1/assess-incremental.out).   Output: $W/res/*
export LC_ALL=C
W=<WORK>; R=$W/res; mkdir -p $R
RD=/root/rd-work/target/release/rustedduck; DK=$W/duckdb4; 
export RUSTEDDUCK_MAX_TABLE_ROWS=100000000 RUSTEDDUCK_MAX_RESULT_ROWS=100000000 RUSTEDDUCK_MAX_GROUPS=100000000 RUSTEDDUCK_MAX_FACTOR_ROWS=1000000000
L="systemd-run --scope -q --slice=crocmonster.slice -p MemoryMax=8G -p MemorySwapMax=0 -p CPUQuota=400% -p AllowedCPUs=0-3"
T="/usr/bin/time -o $W/t -f %e\t%U\t%S\t%M"
echo -e "q\tengine\trep\twall_s\tuser_s\tsys_s\tmaxrss_kb\tlines\texit" > $R/tpch.tsv
for q in $(seq -w 1 22); do for rep in 1; do
  mkdir -p $R/rd $R/duck
  $L $T timeout 300 $RD $W/sf01.rd -no-agent -noheader -csv -batch < /root/rd-bench/queries/q$q.sql > $R/rd/q$q.out 2>&1; e=$?
  echo -e "$q\trd\t$rep\t$(cat $W/t)\t$(wc -l < $R/rd/q$q.out)\t$e" >> $R/tpch.tsv
  $L $T timeout 300 $DK $W/sf01p.duckdb -noheader -csv -c "$(cat /root/rd-bench/queries/q$q.sql)" > $R/duck/q$q.out 2>&1; e=$?
  echo -e "$q\tduck\t$rep\t$(cat $W/t)\t$(wc -l < $R/duck/q$q.out)\t$e" >> $R/tpch.tsv
done; done
python3 -I /root/rd-bench/cmp.py $R/rd $R/duck > $R/tpch_cmp.txt
echo -e "level\tengine\twall_s\tuser_s\tsys_s\tmaxrss_kb\tresult" > $R/assess_batches.tsv
for M in M0 M1 M2; do for E in rustedduck duckdb; do B=$RD; [ $E = duckdb ] && B=$DK
(cd $W/$M && $L $T timeout 900 $W/native-check $E $B . $W/run_${M}_${E}_$$ > $R/nc_${M}_$E.txt 2>&1)
  echo -e "$M\t$E\t$(cat $W/t)\t$(tr '\n' ' ' < $R/nc_${M}_$E.txt | cut -c1-200)" >> $R/assess_batches.tsv
done; done
du -b $W/sf01.rd $W/sf01.rd.pages $W/sf01.rd.wal $W/sf01p.duckdb > $R/storage.txt
echo ALLDONE > $R/done
