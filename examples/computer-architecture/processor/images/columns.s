.text
    .option norvc
    .option norelax
    .globl _start
# a0 = base, a1 = rows, a2 = columns, a3 = byte pitch, a4 = stripe height.
# Positive dimensions. Within a stripe, visit one column at a time.
_start:
    addi t0, zero, 0
stripe:
    slt  t1, a1, a4
    beq  t1, zero, full
    addi a4, a1, 0
full:
    addi t1, a2, 0
column:
    addi t2, a0, 0
    addi t3, a4, 0
row:
    lw   t4, 0(t2)
    add  t0, t0, t4
    add  t2, t2, a3
    addi t3, t3, -1
    bne  t3, zero, row
    addi a0, a0, 4
    addi t1, t1, -1
    bne  t1, zero, column
    sub  a1, a1, a4
    addi a0, t2, 4
    # Return from the last column to the first one of the next stripe.
    add  t1, a2, a2
    add  t1, t1, t1
    sub  a0, a0, t1
    bne  a1, zero, stripe
    addi a0, t0, 0
    ret
