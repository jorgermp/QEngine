#!/bin/bash
# qe_create of the built Mistral 5 libraries without a card (CUDA_VISIBLE_DEVICES empty): the 4-card build (build_mistral5_4) beside the 3- and 2-card
# ones. The devices are checked before the model, the model through the shared loader before CUDA: a missing model answers as a model error, a wrong
# device list as a device error, never a CUDA one. Every build has to return NULL. Run where the libraries were built (NG=4, then 3 and 2):
#   bash tests/mistral5_qe_create.sh            (OUT=<dir> for the program and the stderr of every case, default build/m5_qe_create)
set -u
cd "$(dirname "$0")/.." || exit 2
OUT=${OUT:-build/m5_qe_create}
mkdir -p "$OUT"
cc -O2 tests/mistral5_qe_create.c -ldl -o "$OUT/qe_create" || { echo "FAILED: cannot build tests/mistral5_qe_create.c"; exit 2; }
FAIL=0
N=0
# run LIB DEVICES MODEL [ENV=VAR=value ...] WANT...: the stderr must hold every WANT, and none given as '!WANT'. ENV=... is exported for the call
run() {
  local lib="$1" dev="$2" model="$3"; shift 3
  local envs=()
  while [ $# -gt 0 ] && [[ "$1" == ENV=* ]]; do envs+=("${1#ENV=}"); shift; done
  N=$((N + 1))
  echo "--- case $N: $(basename "$(dirname "$lib")") devices='$dev' model='$model' env='${envs[*]-}'"
  ( export CUDA_VISIBLE_DEVICES=""; for e in ${envs[@]+"${envs[@]}"}; do export "$e"; done; "$OUT/qe_create" "$lib" "$model" "$dev" ) > "$OUT/case_$N.out" 2> "$OUT/case_$N.err"
  local rc=$?
  cat "$OUT/case_$N.out" "$OUT/case_$N.err"
  [ $rc -eq 0 ] || { echo "FAILED: exit $rc (expected 0: qe_create returned NULL; 1: an engine)"; FAIL=1; }
  for want in "$@"; do
    if [ "${want#!}" != "$want" ]; then
      if grep -q -- "${want#!}" "$OUT/case_$N.err"; then echo "FAILED: stderr holds '${want#!}'"; FAIL=1; fi
    elif ! grep -q -- "$want" "$OUT/case_$N.err"; then echo "FAILED: stderr lacks '$want'"; FAIL=1; fi
  done
}
[ -d "$OUT/empty-model" ] || mkdir -p "$OUT/empty-model"
for so in build_mistral5_4/libqmistral5.so build_mistral5/libqmistral5.so build_mistral5_2/libqmistral5.so; do
  [ -f "$so" ] || { echo "MISSING $so (run NG=<2|3|4> src/models/mistral5/build.sh)"; FAIL=1; continue; }
  case "$so" in
    build_mistral5_4/*) own="0,1,2,3" word="exactly four cards" other="0,1,2" ;;
    build_mistral5/*)   own="0,1,2" word="exactly three cards" other="0,1,2,3" ;;
    *)                  own="0,1" word="exactly two cards" other="0,1,2" ;;
  esac
  # the devices first: a wrong list is a device error that names what this build runs on, whatever the model
  run "$so" "$other" "/no/such/model-dir" "$word" "--devices $own" "!qe_create returned an engine" "!CUDA-capable" "!cudaError" "!CUDA_ERROR"
  run "$so" "0" "/no/such/model-dir" "$word" "!CUDA-capable" "!cudaError" "!CUDA_ERROR"
  # the right devices (or the empty default): a missing model is a model error, not a CUDA or a device one
  run "$so" "$own" "/no/such/model-dir" "model directory not found: /no/such/model-dir" "qe_create failed" "!CUDA-capable" "!cudaError" "!CUDA_ERROR" "!cards needed"
  run "$so" "" "/no/such/model-dir" "model directory not found: /no/such/model-dir" "qe_create failed" "!CUDA-capable" "!cudaError" "!CUDA_ERROR" "!cards needed"
  run "$so" "$own" "$OUT/empty-model" "no .safetensors file in" "!CUDA-capable" "!cudaError" "!CUDA_ERROR" "!cards needed"
  # the 4-card build refuses the paths that are not ported, before CUDA
  if [ "$own" = "0,1,2,3" ]; then
    run "$so" "$own" "/no/such/model-dir" ENV=M5_KV=copy "M5_KV=copy" "needs the 3-card build" "!CUDA-capable" "!cudaError" "!CUDA_ERROR"
    run "$so" "$own" "/no/such/model-dir" ENV=M5_KV=ram "M5_KV=ram" "needs the 3-card build" "!CUDA-capable" "!cudaError" "!CUDA_ERROR"
    run "$so" "$own" "/no/such/model-dir" ENV=M5_KV_SPLIT=2,1,1,1 "M5_KV_SPLIT" "needs the 3-card build" "!CUDA-capable" "!cudaError" "!CUDA_ERROR"
    run "$so" "$own" "/no/such/model-dir" ENV=M5_COLD=4 "M5_COLD" "not ported to 4 cards" "!CUDA-capable" "!cudaError" "!CUDA_ERROR"
  fi
done
echo "=== $N cases, $([ $FAIL = 0 ] && echo PASSED || echo FAILED) (stderr of every case in $OUT/case_N.err)"
exit $FAIL
