#!/bin/sh
set -eu
case $1 in
  llvm)
    for input in ../../traditional/comparisons/llvm/memory-join.ll calls.ll
    do
      echo "=== $input ==="
      opt-14 -passes='print<memoryssa>' -disable-output < "$input" 2>&1
      opt-14 -passes=gvn -verify-each -S < "$input"
    done ;;
  mlir)
    mlir-opt --one-shot-bufferize=bufferize-function-boundaries versions.mlir ;;
  *) exit 2 ;;
esac
