.text
    .option norvc
    .option norelax
    .globl _start
_start:
    sw a1, 0(a0)
    lw t0, 4(a0)
    lw a2, 64(a0)
    lw a3, 0(a0)
    ret
