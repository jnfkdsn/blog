	.file	"LLVMDialectModule"
	.section	.rodata.cst16,"aM",@progbits,16
	.p2align	4, 0x0                          # -- Begin function elementwise
.LCPI0_0:
	.long	0                               # 0x0
	.long	1                               # 0x1
	.long	2                               # 0x2
	.long	3                               # 0x3
.LCPI0_1:
	.long	0x3f800000                      # float 1
	.long	0x3f800000                      # float 1
	.long	0x3f800000                      # float 1
	.long	0x3f800000                      # float 1
	.text
	.globl	elementwise
	.p2align	4
	.type	elementwise,@function
elementwise:                            # @elementwise
# %bb.0:
	testq	%rcx, %rcx
	jle	.LBB0_19
# %bb.1:                                # %.lr.ph.preheader
	movq	8(%rsp), %rax
	xorl	%edx, %edx
	movdqa	.LCPI0_0(%rip), %xmm0           # xmm0 = [0,1,2,3]
	movaps	.LCPI0_1(%rip), %xmm1           # xmm1 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	movq	%rcx, %rdi
	jmp	.LBB0_2
	.p2align	4
.LBB0_18:                               # %else18
                                        #   in Loop: Header=BB0_2 Depth=1
	addq	$4, %rdx
	addq	$-4, %rdi
	cmpq	%rcx, %rdx
	jge	.LBB0_19
.LBB0_2:                                # %.lr.ph
                                        # =>This Inner Loop Header: Depth=1
	cmpq	$4, %rdi
	movl	$4, %r8d
	cmovlq	%rdi, %r8
	movd	%r8d, %xmm2
	pshufd	$0, %xmm2, %xmm2                # xmm2 = xmm2[0,0,0,0]
	pcmpgtd	%xmm0, %xmm2
	leaq	(%rsi,%rdx,4), %r9
	movmskps	%xmm2, %r8d
	xorps	%xmm2, %xmm2
	testb	$1, %r8b
	jne	.LBB0_3
# %bb.4:                                # %else
                                        #   in Loop: Header=BB0_2 Depth=1
	testb	$2, %r8b
	jne	.LBB0_5
.LBB0_6:                                # %else3
                                        #   in Loop: Header=BB0_2 Depth=1
	testb	$4, %r8b
	jne	.LBB0_7
.LBB0_8:                                # %else6
                                        #   in Loop: Header=BB0_2 Depth=1
	testb	$8, %r8b
	je	.LBB0_10
.LBB0_9:                                # %cond.load8
                                        #   in Loop: Header=BB0_2 Depth=1
	movss	12(%r9), %xmm3                  # xmm3 = mem[0],zero,zero,zero
	shufps	$228, %xmm2, %xmm3              # xmm3 = xmm3[0,1],xmm2[2,3]
	shufps	$36, %xmm3, %xmm2               # xmm2 = xmm2[0,1],xmm3[2,0]
.LBB0_10:                               # %else9
                                        #   in Loop: Header=BB0_2 Depth=1
	addps	%xmm1, %xmm2
	addps	%xmm2, %xmm2
	leaq	(%rax,%rdx,4), %r9
	testb	$1, %r8b
	jne	.LBB0_11
# %bb.12:                               # %else12
                                        #   in Loop: Header=BB0_2 Depth=1
	testb	$2, %r8b
	jne	.LBB0_13
.LBB0_14:                               # %else14
                                        #   in Loop: Header=BB0_2 Depth=1
	testb	$4, %r8b
	jne	.LBB0_15
.LBB0_16:                               # %else16
                                        #   in Loop: Header=BB0_2 Depth=1
	testb	$8, %r8b
	je	.LBB0_18
	jmp	.LBB0_17
	.p2align	4
.LBB0_3:                                # %cond.load
                                        #   in Loop: Header=BB0_2 Depth=1
	movss	(%r9), %xmm2                    # xmm2 = mem[0],zero,zero,zero
	testb	$2, %r8b
	je	.LBB0_6
.LBB0_5:                                # %cond.load2
                                        #   in Loop: Header=BB0_2 Depth=1
	movss	4(%r9), %xmm3                   # xmm3 = mem[0],zero,zero,zero
	movlhps	%xmm2, %xmm3                    # xmm3 = xmm3[0],xmm2[0]
	shufps	$226, %xmm2, %xmm3              # xmm3 = xmm3[2,0],xmm2[2,3]
	movaps	%xmm3, %xmm2
	testb	$4, %r8b
	je	.LBB0_8
.LBB0_7:                                # %cond.load5
                                        #   in Loop: Header=BB0_2 Depth=1
	movss	8(%r9), %xmm3                   # xmm3 = mem[0],zero,zero,zero
	shufps	$48, %xmm2, %xmm3               # xmm3 = xmm3[0,0],xmm2[3,0]
	shufps	$132, %xmm3, %xmm2              # xmm2 = xmm2[0,1],xmm3[0,2]
	testb	$8, %r8b
	jne	.LBB0_9
	jmp	.LBB0_10
	.p2align	4
.LBB0_11:                               # %cond.store
                                        #   in Loop: Header=BB0_2 Depth=1
	movss	%xmm2, (%r9)
	testb	$2, %r8b
	je	.LBB0_14
.LBB0_13:                               # %cond.store13
                                        #   in Loop: Header=BB0_2 Depth=1
	movaps	%xmm2, %xmm3
	shufps	$85, %xmm2, %xmm3               # xmm3 = xmm3[1,1],xmm2[1,1]
	movss	%xmm3, 4(%r9)
	testb	$4, %r8b
	je	.LBB0_16
.LBB0_15:                               # %cond.store15
                                        #   in Loop: Header=BB0_2 Depth=1
	movaps	%xmm2, %xmm3
	unpckhpd	%xmm2, %xmm3                    # xmm3 = xmm3[1],xmm2[1]
	movss	%xmm3, 8(%r9)
	testb	$8, %r8b
	je	.LBB0_18
.LBB0_17:                               # %cond.store17
                                        #   in Loop: Header=BB0_2 Depth=1
	shufps	$255, %xmm2, %xmm2              # xmm2 = xmm2[3,3,3,3]
	movss	%xmm2, 12(%r9)
	jmp	.LBB0_18
.LBB0_19:                               # %._crit_edge
	retq
.Lfunc_end0:
	.size	elementwise, .Lfunc_end0-elementwise
                                        # -- End function
	.section	.rodata.cst16,"aM",@progbits,16
	.p2align	4, 0x0                          # -- Begin function _mlir_ciface_elementwise
.LCPI1_0:
	.long	0                               # 0x0
	.long	1                               # 0x1
	.long	2                               # 0x2
	.long	3                               # 0x3
.LCPI1_1:
	.long	0x3f800000                      # float 1
	.long	0x3f800000                      # float 1
	.long	0x3f800000                      # float 1
	.long	0x3f800000                      # float 1
	.text
	.globl	_mlir_ciface_elementwise
	.p2align	4
	.type	_mlir_ciface_elementwise,@function
_mlir_ciface_elementwise:               # @_mlir_ciface_elementwise
# %bb.0:
	movq	24(%rdi), %rax
	testq	%rax, %rax
	jle	.LBB1_19
# %bb.1:                                # %.lr.ph.i.preheader
	movq	8(%rdi), %rcx
	movq	8(%rsi), %rdx
	xorl	%esi, %esi
	movdqa	.LCPI1_0(%rip), %xmm0           # xmm0 = [0,1,2,3]
	movaps	.LCPI1_1(%rip), %xmm1           # xmm1 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	movq	%rax, %rdi
	jmp	.LBB1_2
	.p2align	4
.LBB1_18:                               # %else18
                                        #   in Loop: Header=BB1_2 Depth=1
	addq	$4, %rsi
	addq	$-4, %rdi
	cmpq	%rax, %rsi
	jge	.LBB1_19
.LBB1_2:                                # %.lr.ph.i
                                        # =>This Inner Loop Header: Depth=1
	cmpq	$4, %rdi
	movl	$4, %r8d
	cmovlq	%rdi, %r8
	movd	%r8d, %xmm2
	pshufd	$0, %xmm2, %xmm2                # xmm2 = xmm2[0,0,0,0]
	pcmpgtd	%xmm0, %xmm2
	leaq	(%rcx,%rsi,4), %r9
	movmskps	%xmm2, %r8d
	xorps	%xmm2, %xmm2
	testb	$1, %r8b
	jne	.LBB1_3
# %bb.4:                                # %else
                                        #   in Loop: Header=BB1_2 Depth=1
	testb	$2, %r8b
	jne	.LBB1_5
.LBB1_6:                                # %else3
                                        #   in Loop: Header=BB1_2 Depth=1
	testb	$4, %r8b
	jne	.LBB1_7
.LBB1_8:                                # %else6
                                        #   in Loop: Header=BB1_2 Depth=1
	testb	$8, %r8b
	je	.LBB1_10
.LBB1_9:                                # %cond.load8
                                        #   in Loop: Header=BB1_2 Depth=1
	movss	12(%r9), %xmm3                  # xmm3 = mem[0],zero,zero,zero
	shufps	$228, %xmm2, %xmm3              # xmm3 = xmm3[0,1],xmm2[2,3]
	shufps	$36, %xmm3, %xmm2               # xmm2 = xmm2[0,1],xmm3[2,0]
.LBB1_10:                               # %else9
                                        #   in Loop: Header=BB1_2 Depth=1
	addps	%xmm1, %xmm2
	addps	%xmm2, %xmm2
	leaq	(%rdx,%rsi,4), %r9
	testb	$1, %r8b
	jne	.LBB1_11
# %bb.12:                               # %else12
                                        #   in Loop: Header=BB1_2 Depth=1
	testb	$2, %r8b
	jne	.LBB1_13
.LBB1_14:                               # %else14
                                        #   in Loop: Header=BB1_2 Depth=1
	testb	$4, %r8b
	jne	.LBB1_15
.LBB1_16:                               # %else16
                                        #   in Loop: Header=BB1_2 Depth=1
	testb	$8, %r8b
	je	.LBB1_18
	jmp	.LBB1_17
	.p2align	4
.LBB1_3:                                # %cond.load
                                        #   in Loop: Header=BB1_2 Depth=1
	movss	(%r9), %xmm2                    # xmm2 = mem[0],zero,zero,zero
	testb	$2, %r8b
	je	.LBB1_6
.LBB1_5:                                # %cond.load2
                                        #   in Loop: Header=BB1_2 Depth=1
	movss	4(%r9), %xmm3                   # xmm3 = mem[0],zero,zero,zero
	movlhps	%xmm2, %xmm3                    # xmm3 = xmm3[0],xmm2[0]
	shufps	$226, %xmm2, %xmm3              # xmm3 = xmm3[2,0],xmm2[2,3]
	movaps	%xmm3, %xmm2
	testb	$4, %r8b
	je	.LBB1_8
.LBB1_7:                                # %cond.load5
                                        #   in Loop: Header=BB1_2 Depth=1
	movss	8(%r9), %xmm3                   # xmm3 = mem[0],zero,zero,zero
	shufps	$48, %xmm2, %xmm3               # xmm3 = xmm3[0,0],xmm2[3,0]
	shufps	$132, %xmm3, %xmm2              # xmm2 = xmm2[0,1],xmm3[0,2]
	testb	$8, %r8b
	jne	.LBB1_9
	jmp	.LBB1_10
	.p2align	4
.LBB1_11:                               # %cond.store
                                        #   in Loop: Header=BB1_2 Depth=1
	movss	%xmm2, (%r9)
	testb	$2, %r8b
	je	.LBB1_14
.LBB1_13:                               # %cond.store13
                                        #   in Loop: Header=BB1_2 Depth=1
	movaps	%xmm2, %xmm3
	shufps	$85, %xmm2, %xmm3               # xmm3 = xmm3[1,1],xmm2[1,1]
	movss	%xmm3, 4(%r9)
	testb	$4, %r8b
	je	.LBB1_16
.LBB1_15:                               # %cond.store15
                                        #   in Loop: Header=BB1_2 Depth=1
	movaps	%xmm2, %xmm3
	unpckhpd	%xmm2, %xmm3                    # xmm3 = xmm3[1],xmm2[1]
	movss	%xmm3, 8(%r9)
	testb	$8, %r8b
	je	.LBB1_18
.LBB1_17:                               # %cond.store17
                                        #   in Loop: Header=BB1_2 Depth=1
	shufps	$255, %xmm2, %xmm2              # xmm2 = xmm2[3,3,3,3]
	movss	%xmm2, 12(%r9)
	jmp	.LBB1_18
.LBB1_19:                               # %elementwise.exit
	retq
.Lfunc_end1:
	.size	_mlir_ciface_elementwise, .Lfunc_end1-_mlir_ciface_elementwise
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
