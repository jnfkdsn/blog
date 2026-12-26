#!/bin/sh
set -eu
cd "$(dirname "$0")"
# LLVM 14, typed pointers. Stdin gives deterministic ModuleID.
opt-14 -S -verify-each -passes='loop-mssa(licm)' < kernel.ll > results/lift.ll
opt-14 -S -verify-each -passes='loop-reduce' < results/lift.ll > results/reduced.ll
opt-14 -disable-output -passes='print<scalar-evolution>' < results/lift.ll 2>results/scev.txt
llc-14 -mcpu=generic -O2 -print-before=loop-reduce -print-after=loop-reduce \
    < results/lift.ll > results/lift.s 2> results/backend.txt
sed 's/mul i64 %i, 3/mul i64 %i, 2/' kernel.ll |
    opt-14 -S -verify-each -passes='loop-mssa(licm)' |
    llc-14 -mcpu=generic -O2 > results/scale2.s
# Avoid printer-dependent trailing blanks and empty final lines.
for f in results/lift.ll results/reduced.ll results/lift.s results/scale2.s \
         results/backend.txt results/scev.txt
do
    sed -i -e 's/[[:space:]]*$//' -e '${/^$/d;}' "$f"
done
