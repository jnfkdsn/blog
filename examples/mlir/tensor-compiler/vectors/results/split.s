	.file	"LLVMDialectModule"
	.section	.rodata.cst16,"aM",@progbits,16
	.p2align	4, 0x0                          # -- Begin function elementwise
.LCPI0_0:
	.long	0x3f800000                      # float 1
	.long	0x3f800000                      # float 1
	.long	0x3f800000                      # float 1
	.long	0x3f800000                      # float 1
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0
.LCPI0_1:
	.long	0x3f800000                      # float 1
	.text
	.globl	elementwise
	.p2align	4
	.type	elementwise,@function
elementwise:                            # @elementwise
# %bb.0:
	movq	8(%rsp), %rax
	movq	%rcx, %rdx
	andq	$-4, %rdx
	cmpq	$4, %rcx
	jl	.LBB0_6
# %bb.1:                                # %.lr.ph.preheader
	leaq	-1(%rdx), %r9
	movq	%r9, %r8
	shrq	$2, %r8
	incq	%r8
	movl	%r8d, %edi
	andl	$3, %edi
	cmpq	$12, %r9
	jae	.LBB0_15
# %bb.2:
	xorl	%r9d, %r9d
	jmp	.LBB0_3
.LBB0_15:                               # %.lr.ph.preheader.new
	andq	$-4, %r8
	xorl	%r9d, %r9d
	movaps	.LCPI0_0(%rip), %xmm0           # xmm0 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	.p2align	4
.LBB0_16:                               # %.lr.ph
                                        # =>This Inner Loop Header: Depth=1
	movups	(%rsi,%r9,4), %xmm1
	addps	%xmm0, %xmm1
	addps	%xmm1, %xmm1
	movups	%xmm1, (%rax,%r9,4)
	movups	16(%rsi,%r9,4), %xmm1
	addps	%xmm0, %xmm1
	addps	%xmm1, %xmm1
	movups	%xmm1, 16(%rax,%r9,4)
	movups	32(%rsi,%r9,4), %xmm1
	addps	%xmm0, %xmm1
	addps	%xmm1, %xmm1
	movups	%xmm1, 32(%rax,%r9,4)
	movups	48(%rsi,%r9,4), %xmm1
	addps	%xmm0, %xmm1
	addps	%xmm1, %xmm1
	movups	%xmm1, 48(%rax,%r9,4)
	addq	$16, %r9
	addq	$-4, %r8
	jne	.LBB0_16
.LBB0_3:                                # %.preheader.loopexit.unr-lcssa
	testq	%rdi, %rdi
	je	.LBB0_6
# %bb.4:                                # %.lr.ph.epil.preheader
	leaq	(%rax,%r9,4), %r8
	leaq	(%rsi,%r9,4), %r9
	shll	$4, %edi
	xorl	%r10d, %r10d
	movaps	.LCPI0_0(%rip), %xmm0           # xmm0 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	.p2align	4
.LBB0_5:                                # %.lr.ph.epil
                                        # =>This Inner Loop Header: Depth=1
	movups	(%r9,%r10), %xmm1
	addps	%xmm0, %xmm1
	addps	%xmm1, %xmm1
	movups	%xmm1, (%r8,%r10)
	addq	$16, %r10
	cmpq	%r10, %rdi
	jne	.LBB0_5
.LBB0_6:                                # %.preheader
	cmpq	%rcx, %rdx
	je	.LBB0_14
# %bb.7:                                # %.lr.ph3.preheader
	movq	%rdx, %r8
	orq	$1, %r8
	cmpq	%r8, %rcx
	cmovgq	%rcx, %r8
	subq	%rdx, %r8
	cmpq	$8, %r8
	setb	%dil
	movq	%rax, %r9
	subq	%rsi, %r9
	cmpq	$32, %r9
	setb	%r9b
	orb	%dil, %r9b
	je	.LBB0_9
# %bb.8:
	movq	%rdx, %rdi
	jmp	.LBB0_12
.LBB0_9:                                # %vector.ph
	movq	%r8, %r9
	andq	$-8, %r9
	leaq	(%rdx,%r9), %rdi
	leaq	(%rax,%rdx,4), %r10
	addq	$16, %r10
	leaq	(%rsi,%rdx,4), %rdx
	addq	$16, %rdx
	xorl	%r11d, %r11d
	movaps	.LCPI0_0(%rip), %xmm0           # xmm0 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	.p2align	4
.LBB0_10:                               # %vector.body
                                        # =>This Inner Loop Header: Depth=1
	movups	-16(%rdx,%r11,4), %xmm1
	movups	(%rdx,%r11,4), %xmm2
	addps	%xmm0, %xmm1
	addps	%xmm0, %xmm2
	addps	%xmm1, %xmm1
	addps	%xmm2, %xmm2
	movups	%xmm1, -16(%r10,%r11,4)
	movups	%xmm2, (%r10,%r11,4)
	addq	$8, %r11
	cmpq	%r11, %r9
	jne	.LBB0_10
# %bb.11:                               # %middle.block
	cmpq	%r9, %r8
	je	.LBB0_14
.LBB0_12:                               # %.lr.ph3.preheader5
	movss	.LCPI0_1(%rip), %xmm0           # xmm0 = [1.0E+0,0.0E+0,0.0E+0,0.0E+0]
	.p2align	4
.LBB0_13:                               # %.lr.ph3
                                        # =>This Inner Loop Header: Depth=1
	movss	(%rsi,%rdi,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, (%rax,%rdi,4)
	incq	%rdi
	cmpq	%rcx, %rdi
	jl	.LBB0_13
.LBB0_14:                               # %._crit_edge
	retq
.Lfunc_end0:
	.size	elementwise, .Lfunc_end0-elementwise
                                        # -- End function
	.section	.rodata.cst16,"aM",@progbits,16
	.p2align	4, 0x0                          # -- Begin function _mlir_ciface_elementwise
.LCPI1_0:
	.long	0x3f800000                      # float 1
	.long	0x3f800000                      # float 1
	.long	0x3f800000                      # float 1
	.long	0x3f800000                      # float 1
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0
.LCPI1_1:
	.long	0x3f800000                      # float 1
	.text
	.globl	_mlir_ciface_elementwise
	.p2align	4
	.type	_mlir_ciface_elementwise,@function
_mlir_ciface_elementwise:               # @_mlir_ciface_elementwise
# %bb.0:
	movq	8(%rdi), %rax
	movq	24(%rdi), %rcx
	movq	8(%rsi), %rdx
	movq	%rcx, %rsi
	andq	$-4, %rsi
	cmpq	$4, %rcx
	jl	.LBB1_6
# %bb.1:                                # %.lr.ph.i.preheader
	leaq	-1(%rsi), %r9
	movq	%r9, %r8
	shrq	$2, %r8
	incq	%r8
	movl	%r8d, %edi
	andl	$3, %edi
	cmpq	$12, %r9
	jae	.LBB1_15
# %bb.2:
	xorl	%r9d, %r9d
	jmp	.LBB1_3
.LBB1_15:                               # %.lr.ph.i.preheader.new
	andq	$-4, %r8
	xorl	%r9d, %r9d
	movaps	.LCPI1_0(%rip), %xmm0           # xmm0 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	.p2align	4
.LBB1_16:                               # %.lr.ph.i
                                        # =>This Inner Loop Header: Depth=1
	movups	(%rax,%r9,4), %xmm1
	addps	%xmm0, %xmm1
	addps	%xmm1, %xmm1
	movups	%xmm1, (%rdx,%r9,4)
	movups	16(%rax,%r9,4), %xmm1
	addps	%xmm0, %xmm1
	addps	%xmm1, %xmm1
	movups	%xmm1, 16(%rdx,%r9,4)
	movups	32(%rax,%r9,4), %xmm1
	addps	%xmm0, %xmm1
	addps	%xmm1, %xmm1
	movups	%xmm1, 32(%rdx,%r9,4)
	movups	48(%rax,%r9,4), %xmm1
	addps	%xmm0, %xmm1
	addps	%xmm1, %xmm1
	movups	%xmm1, 48(%rdx,%r9,4)
	addq	$16, %r9
	addq	$-4, %r8
	jne	.LBB1_16
.LBB1_3:                                # %.preheader.i.loopexit.unr-lcssa
	testq	%rdi, %rdi
	je	.LBB1_6
# %bb.4:                                # %.lr.ph.i.epil.preheader
	leaq	(%rdx,%r9,4), %r8
	leaq	(%rax,%r9,4), %r9
	shll	$4, %edi
	xorl	%r10d, %r10d
	movaps	.LCPI1_0(%rip), %xmm0           # xmm0 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	.p2align	4
.LBB1_5:                                # %.lr.ph.i.epil
                                        # =>This Inner Loop Header: Depth=1
	movups	(%r9,%r10), %xmm1
	addps	%xmm0, %xmm1
	addps	%xmm1, %xmm1
	movups	%xmm1, (%r8,%r10)
	addq	$16, %r10
	cmpq	%r10, %rdi
	jne	.LBB1_5
.LBB1_6:                                # %.preheader.i
	cmpq	%rcx, %rsi
	je	.LBB1_14
# %bb.7:                                # %.lr.ph3.i.preheader
	movq	%rsi, %r8
	orq	$1, %r8
	cmpq	%r8, %rcx
	cmovgq	%rcx, %r8
	subq	%rsi, %r8
	cmpq	$8, %r8
	setb	%dil
	movq	%rdx, %r9
	subq	%rax, %r9
	cmpq	$32, %r9
	setb	%r9b
	orb	%dil, %r9b
	je	.LBB1_9
# %bb.8:
	movq	%rsi, %rdi
	jmp	.LBB1_12
.LBB1_9:                                # %vector.ph
	movq	%r8, %r9
	andq	$-8, %r9
	leaq	(%rsi,%r9), %rdi
	leaq	(%rdx,%rsi,4), %r10
	addq	$16, %r10
	leaq	(%rax,%rsi,4), %rsi
	addq	$16, %rsi
	xorl	%r11d, %r11d
	movaps	.LCPI1_0(%rip), %xmm0           # xmm0 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	.p2align	4
.LBB1_10:                               # %vector.body
                                        # =>This Inner Loop Header: Depth=1
	movups	-16(%rsi,%r11,4), %xmm1
	movups	(%rsi,%r11,4), %xmm2
	addps	%xmm0, %xmm1
	addps	%xmm0, %xmm2
	addps	%xmm1, %xmm1
	addps	%xmm2, %xmm2
	movups	%xmm1, -16(%r10,%r11,4)
	movups	%xmm2, (%r10,%r11,4)
	addq	$8, %r11
	cmpq	%r11, %r9
	jne	.LBB1_10
# %bb.11:                               # %middle.block
	cmpq	%r9, %r8
	je	.LBB1_14
.LBB1_12:                               # %.lr.ph3.i.preheader25
	movss	.LCPI1_1(%rip), %xmm0           # xmm0 = [1.0E+0,0.0E+0,0.0E+0,0.0E+0]
	.p2align	4
.LBB1_13:                               # %.lr.ph3.i
                                        # =>This Inner Loop Header: Depth=1
	movss	(%rax,%rdi,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, (%rdx,%rdi,4)
	incq	%rdi
	cmpq	%rcx, %rdi
	jl	.LBB1_13
.LBB1_14:                               # %elementwise.exit
	retq
.Lfunc_end1:
	.size	_mlir_ciface_elementwise, .Lfunc_end1-_mlir_ciface_elementwise
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
