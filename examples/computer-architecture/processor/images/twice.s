.text
    .option norvc
    .option norelax
    .globl twice
twice:
    add a0, a0, a0
    ret
