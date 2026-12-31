.text
    .option norvc
    .option norelax
    .globl _start
_start:
    lw   a1, 0(a0)
    add  a2, a1, a1
    lw   a3, 4(a0)
    add  a4, a2, a3
    sw   a4, 8(a0)
    ret
