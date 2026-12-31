.text
    .option norvc
    .option norelax
    .globl _start
_start:
    addi t0, zero, 0
    beq  a1, zero, done
again:
    lw   t1, 0(a0)
    add  t0, t0, t1
    add  a0, a0, a3
    addi a1, a1, -1
    bne  a1, zero, again
done:
    sw   t0, 0(a2)
    sub  a0, t0, zero
    ret
