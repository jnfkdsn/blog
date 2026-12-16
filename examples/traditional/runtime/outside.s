# Record the call and deliberately overwrite volatile GPRs except the return value.
.text
.hidden bad_alignment
.globl outside
.type outside, @function
outside:
    movq %rsp, %rax
    andl $15, %eax
    cmpl $8, %eax
    jne .Lmisaligned
    subq $8, %rsp
    call record
    addq $8, %rsp
    movl $90, %r10d
    movl $91, %r11d
    movl $92, %edi
    movl $93, %esi
    movl $94, %edx
    movl $95, %ecx
    movl $96, %r8d
    movl $97, %r9d
    ret
.Lmisaligned:
    movl $1, bad_alignment(%rip)
    xorl %eax, %eax
    ret
.size outside, .-outside
.section .note.GNU-stack,"",@progbits
