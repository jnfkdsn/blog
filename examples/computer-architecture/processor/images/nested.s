.text
    .option norvc
    .option norelax
    .globl _start
_start:
    addi sp, sp, -16
    sw   ra, 12(sp)
    sw   a0, 8(sp)
    jal  ra, twice
    lw   t0, 8(sp)
    add  a0, a0, t0
    lw   ra, 12(sp)
    addi sp, sp, 16
    ret
