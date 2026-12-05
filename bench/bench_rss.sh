#!/bin/bash
# 测 Java 进程的 Windows RSS（Working Set）：Java 侧拿不到 /proc，只能用 tasklist 从外部采样。
set -u
cd "$(dirname "$0")"
CP=classes
MAIN=com.Harry_H2O.tacticalyuanyuan.llm.SelfTest

run_one() {
  local label="$1"; shift
  java "$@" -cp "$CP" "$MAIN" > /tmp/_st.log 2>&1 &
  local pid=$!
  local peak=0
  while kill -0 "$pid" 2>/dev/null; do
    # tasklist 输出的 Mem Usage 列形如 123,456 K
    local kb
    kb=$(tasklist /FI "PID eq $pid" /FO CSV /NH 2>/dev/null | awk -F'","' 'NR==1{gsub(/[^0-9]/,"",$5); print $5}')
    if [ -n "${kb:-}" ] && [ "$kb" -gt "$peak" ] 2>/dev/null; then peak=$kb; fi
    sleep 0.02
  done
  wait "$pid"
  local st=$?
  local ms
  ms=$(grep -oE "ƽ�� [0-9.]+ ms/token" /tmp/_st.log | grep -oE "[0-9.]+" | head -1)
  local heap
  heap=$(grep -oE "生成�� [0-9]+ MB" /tmp/_st.log | grep -oE "[0-9]+" | head -1)
  local verdict
  verdict=$(grep -oE "PASS|FAIL" /tmp/_st.log | head -1)
  printf "  %-28s exit=%d  %s  peakRSS=%d MB  heap=%s MB  %s ms/tok\n" \
    "$label" "$st" "${verdict:-?}" $((peak / 1024)) "${heap:-?}" "${ms:-?}"
}

echo "== 峰值内存与延迟（外部采样 Working Set）=="
run_one "默认堆 + SIMD"        --add-modules jdk.incubator.vector
run_one "-Xmx96m + SIMD"       --add-modules jdk.incubator.vector -Xmx96m
run_one "-Xmx128m + SIMD"      --add-modules jdk.incubator.vector -Xmx128m
run_one "-Xmx96m 标量兜底"      -Xmx96m
