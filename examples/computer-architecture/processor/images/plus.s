.text
    .option norvc
    .option norelax
    .globl _start
_start:
    add  t0, a0, a1
    slt  t1, t0, a0
    slt  t2, a1, zero
    bne  t1, t2, overflow
    addi a0, t0, 0
    addi a1, zero, 0
    ret
overflow:
    addi a0, zero, 0
    addi a1, zero, 2
    ret
