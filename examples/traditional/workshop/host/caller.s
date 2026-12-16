# Linux x86-64, SysV. The bridge and callback deliberately do not know the frame.
.text
.globl invoke_test
.type invoke_test, @function
invoke_test:
    pushq %rbp
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $8,%rsp
    movq $1101,%rbp
    movq $1102,%rbx
    movq $1103,%r12
    movq $1104,%r13
    movq $1105,%r14
    movq $1106,%r15
    movq %rdi,%rax
    movq  0(%rax),%rdi
    movq  8(%rax),%rsi
    movq 16(%rax),%rdx
    movq 24(%rax),%rcx
    movq 32(%rax),%r8
    movq 40(%rax),%r9
    call toy_fn_f
    cmpq $1101,%rbp
    jne .Lbad
    cmpq $1102,%rbx
    jne .Lbad
    cmpq $1103,%r12
    jne .Lbad
    cmpq $1104,%r13
    jne .Lbad
    cmpq $1105,%r14
    jne .Lbad
    cmpq $1106,%r15
    je .Lreturn
.Lbad:
    movl $1,bad_save(%rip)
.Lreturn:
    addq $8,%rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    popq %rbp
    ret
.size invoke_test,.-invoke_test

.globl outside
.type outside, @function
outside:
    movq %rsp,%rax
    andl $15,%eax
    cmpl $8,%eax
    jne .Lmisaligned
    subq $8,%rsp
    call record_call
    addq $8,%rsp
    movq $-713,%r10
    ret
.Lmisaligned:
    movl $1,bad_align(%rip)
    movl %edi,%eax
    ret
.size outside,.-outside
.section .note.GNU-stack,"",@progbits
