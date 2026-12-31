.text
    .option norvc
    .option norelax
    .globl _start
_start:
    addi t0, zero, 9
    addi t0, t0, 2
    add  t1, t0, t0
    lw   t0, 0(a0)
    add  t2, t0, t1
    ret
