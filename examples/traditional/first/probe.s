# int probe(int (*fn)(int), int x, long seed). Test selected preserved GPRs.
.text
.globl probe
.type probe, @function
probe:
    pushq %rbx
    pushq %r12
    pushq %r13
    pushq %r14
    pushq %r15
    subq $16, %rsp
    movq %rdx, (%rsp)
    movq %rdx, %rbx
    leaq 1(%rdx), %r12
    leaq 2(%rdx), %r13
    leaq 3(%rdx), %r14
    leaq 4(%rdx), %r15
    movq %rdi, %rax
    movl %esi, %edi
    call *%rax
    movq (%rsp), %rdx
    xorl %eax, %eax
    cmpq %rdx, %rbx
    jne .Lreturn
    incq %rdx
    cmpq %rdx, %r12
    jne .Lreturn
    incq %rdx
    cmpq %rdx, %r13
    jne .Lreturn
    incq %rdx
    cmpq %rdx, %r14
    jne .Lreturn
    incq %rdx
    cmpq %rdx, %r15
    sete %al
.Lreturn:
    addq $16, %rsp
    popq %r15
    popq %r14
    popq %r13
    popq %r12
    popq %rbx
    ret
.size probe, .-probe
.section .note.GNU-stack,"",@progbits
