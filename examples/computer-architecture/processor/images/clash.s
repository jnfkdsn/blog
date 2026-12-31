.text
    .option norvc
    .option norelax
    .globl _start
_start:
    addi t0, zero, 7
    sw   a1, 0(a0)
    beq  t0, a2, target
    sw   zero, 4(a0)
    sw   zero, 8(a0)
target:
    lw   t1, 0(a0)
    ret
