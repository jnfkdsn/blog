	.file	"LLVMDialectModule"
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function elementwise
.LCPI0_0:
	.long	0x3f800000                      # float 1
	.text
	.globl	elementwise
	.p2align	4
	.type	elementwise,@function
elementwise:                            # @elementwise
# %bb.0:
	testq	%rcx, %rcx
	jle	.LBB0_8
# %bb.1:                                # %.lr.ph.preheader
	movq	8(%rsp), %rdx
	movl	%ecx, %eax
	andl	$3, %eax
	cmpq	$4, %rcx
	jae	.LBB0_3
# %bb.2:
	xorl	%edi, %edi
	jmp	.LBB0_5
.LBB0_3:                                # %.lr.ph.preheader.new
	movabsq	$9223372036854775804, %rdi      # imm = 0x7FFFFFFFFFFFFFFC
	andq	%rdi, %rcx
	xorl	%edi, %edi
	movss	.LCPI0_0(%rip), %xmm0           # xmm0 = [1.0E+0,0.0E+0,0.0E+0,0.0E+0]
	.p2align	4
.LBB0_4:                                # %.lr.ph
                                        # =>This Inner Loop Header: Depth=1
	movss	(%rsi,%rdi,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, (%rdx,%rdi,4)
	movss	4(%rsi,%rdi,4), %xmm1           # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, 4(%rdx,%rdi,4)
	movss	8(%rsi,%rdi,4), %xmm1           # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, 8(%rdx,%rdi,4)
	movss	12(%rsi,%rdi,4), %xmm1          # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, 12(%rdx,%rdi,4)
	addq	$4, %rdi
	cmpq	%rdi, %rcx
	jne	.LBB0_4
.LBB0_5:                                # %._crit_edge.loopexit.unr-lcssa
	testq	%rax, %rax
	je	.LBB0_8
# %bb.6:                                # %.lr.ph.epil.preheader
	leaq	(%rdx,%rdi,4), %rcx
	leaq	(%rsi,%rdi,4), %rdx
	xorl	%esi, %esi
	movss	.LCPI0_0(%rip), %xmm0           # xmm0 = [1.0E+0,0.0E+0,0.0E+0,0.0E+0]
	.p2align	4
.LBB0_7:                                # %.lr.ph.epil
                                        # =>This Inner Loop Header: Depth=1
	movss	(%rdx,%rsi,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, (%rcx,%rsi,4)
	incq	%rsi
	cmpq	%rsi, %rax
	jne	.LBB0_7
.LBB0_8:                                # %._crit_edge
	retq
.Lfunc_end0:
	.size	elementwise, .Lfunc_end0-elementwise
                                        # -- End function
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0                          # -- Begin function _mlir_ciface_elementwise
.LCPI1_0:
	.long	0x3f800000                      # float 1
	.text
	.globl	_mlir_ciface_elementwise
	.p2align	4
	.type	_mlir_ciface_elementwise,@function
_mlir_ciface_elementwise:               # @_mlir_ciface_elementwise
# %bb.0:
	movq	24(%rdi), %r8
	testq	%r8, %r8
	jle	.LBB1_8
# %bb.1:                                # %.lr.ph.i.preheader
	movq	8(%rdi), %rcx
	movq	8(%rsi), %rdx
	movl	%r8d, %eax
	andl	$3, %eax
	cmpq	$4, %r8
	jae	.LBB1_3
# %bb.2:
	xorl	%esi, %esi
	jmp	.LBB1_5
.LBB1_3:                                # %.lr.ph.i.preheader.new
	movabsq	$9223372036854775804, %rsi      # imm = 0x7FFFFFFFFFFFFFFC
	andq	%rsi, %r8
	xorl	%esi, %esi
	movss	.LCPI1_0(%rip), %xmm0           # xmm0 = [1.0E+0,0.0E+0,0.0E+0,0.0E+0]
	.p2align	4
.LBB1_4:                                # %.lr.ph.i
                                        # =>This Inner Loop Header: Depth=1
	movss	(%rcx,%rsi,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, (%rdx,%rsi,4)
	movss	4(%rcx,%rsi,4), %xmm1           # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, 4(%rdx,%rsi,4)
	movss	8(%rcx,%rsi,4), %xmm1           # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, 8(%rdx,%rsi,4)
	movss	12(%rcx,%rsi,4), %xmm1          # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, 12(%rdx,%rsi,4)
	addq	$4, %rsi
	cmpq	%rsi, %r8
	jne	.LBB1_4
.LBB1_5:                                # %elementwise.exit.loopexit.unr-lcssa
	testq	%rax, %rax
	je	.LBB1_8
# %bb.6:                                # %.lr.ph.i.epil.preheader
	leaq	(%rdx,%rsi,4), %rdx
	leaq	(%rcx,%rsi,4), %rcx
	xorl	%esi, %esi
	movss	.LCPI1_0(%rip), %xmm0           # xmm0 = [1.0E+0,0.0E+0,0.0E+0,0.0E+0]
	.p2align	4
.LBB1_7:                                # %.lr.ph.i.epil
                                        # =>This Inner Loop Header: Depth=1
	movss	(%rcx,%rsi,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, (%rdx,%rsi,4)
	incq	%rsi
	cmpq	%rsi, %rax
	jne	.LBB1_7
.LBB1_8:                                # %elementwise.exit
	retq
.Lfunc_end1:
	.size	_mlir_ciface_elementwise, .Lfunc_end1-_mlir_ciface_elementwise
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
