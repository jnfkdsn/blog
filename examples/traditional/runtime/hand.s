# 18. A handwritten reference for bridge(x) with the same error protocol.
.text
.hidden toy_error
.globl hand_bridge
.type hand_bridge, @function
hand_bridge:
    pushq %rbx
    movl %edi, %ebx
    addl $1, %ebx
    jo .Lfail
    movl $7, %edi
    call outside
    addl %ebx, %eax
    jo .Lfail
    popq %rbx
    ret
.Lfail:
    movl $2, toy_error(%rip)
    xorl %eax, %eax
    popq %rbx
    ret
.size hand_bridge, .-hand_bridge
.section .note.GNU-stack,"",@progbits
