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
	testq	%rcx, %rcx
	jle	.LBB0_12
# %bb.1:                                # %.lr.ph.preheader
	movq	8(%rsp), %rax
	cmpq	$8, %rcx
	setb	%dl
	movq	%rax, %rdi
	subq	%rsi, %rdi
	cmpq	$32, %rdi
	setb	%dil
	orb	%dl, %dil
	je	.LBB0_3
# %bb.2:
	xorl	%edx, %edx
	jmp	.LBB0_6
.LBB0_3:                                # %vector.ph
	movabsq	$9223372036854775800, %rdx      # imm = 0x7FFFFFFFFFFFFFF8
	andq	%rcx, %rdx
	xorl	%edi, %edi
	movaps	.LCPI0_0(%rip), %xmm0           # xmm0 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	.p2align	4
.LBB0_4:                                # %vector.body
                                        # =>This Inner Loop Header: Depth=1
	movups	(%rsi,%rdi,4), %xmm1
	movups	16(%rsi,%rdi,4), %xmm2
	addps	%xmm0, %xmm1
	addps	%xmm0, %xmm2
	addps	%xmm1, %xmm1
	addps	%xmm2, %xmm2
	movups	%xmm1, (%rax,%rdi,4)
	movups	%xmm2, 16(%rax,%rdi,4)
	addq	$8, %rdi
	cmpq	%rdi, %rdx
	jne	.LBB0_4
# %bb.5:                                # %middle.block
	cmpq	%rdx, %rcx
	je	.LBB0_12
.LBB0_6:                                # %.lr.ph.preheader2
	movq	%rcx, %r8
	movq	%rdx, %rdi
	andq	$3, %r8
	je	.LBB0_9
# %bb.7:                                # %.lr.ph.prol.preheader
	movss	.LCPI0_1(%rip), %xmm0           # xmm0 = [1.0E+0,0.0E+0,0.0E+0,0.0E+0]
	movq	%rdx, %rdi
	.p2align	4
.LBB0_8:                                # %.lr.ph.prol
                                        # =>This Inner Loop Header: Depth=1
	movss	(%rsi,%rdi,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, (%rax,%rdi,4)
	incq	%rdi
	decq	%r8
	jne	.LBB0_8
.LBB0_9:                                # %.lr.ph.prol.loopexit
	subq	%rcx, %rdx
	cmpq	$-4, %rdx
	ja	.LBB0_12
# %bb.10:                               # %.lr.ph.preheader1
	movss	.LCPI0_1(%rip), %xmm0           # xmm0 = [1.0E+0,0.0E+0,0.0E+0,0.0E+0]
	.p2align	4
.LBB0_11:                               # %.lr.ph
                                        # =>This Inner Loop Header: Depth=1
	movss	(%rsi,%rdi,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, (%rax,%rdi,4)
	movss	4(%rsi,%rdi,4), %xmm1           # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, 4(%rax,%rdi,4)
	movss	8(%rsi,%rdi,4), %xmm1           # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, 8(%rax,%rdi,4)
	movss	12(%rsi,%rdi,4), %xmm1          # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, 12(%rax,%rdi,4)
	addq	$4, %rdi
	cmpq	%rdi, %rcx
	jne	.LBB0_11
.LBB0_12:                               # %._crit_edge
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
	movq	24(%rdi), %rax
	testq	%rax, %rax
	jle	.LBB1_12
# %bb.1:                                # %.lr.ph.i.preheader
	movq	8(%rdi), %rcx
	movq	8(%rsi), %rdx
	cmpq	$8, %rax
	setb	%sil
	movq	%rdx, %rdi
	subq	%rcx, %rdi
	cmpq	$32, %rdi
	setb	%dil
	orb	%sil, %dil
	je	.LBB1_3
# %bb.2:
	xorl	%esi, %esi
	jmp	.LBB1_6
.LBB1_3:                                # %vector.ph
	movabsq	$9223372036854775800, %rsi      # imm = 0x7FFFFFFFFFFFFFF8
	andq	%rax, %rsi
	xorl	%edi, %edi
	movaps	.LCPI1_0(%rip), %xmm0           # xmm0 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	.p2align	4
.LBB1_4:                                # %vector.body
                                        # =>This Inner Loop Header: Depth=1
	movups	(%rcx,%rdi,4), %xmm1
	movups	16(%rcx,%rdi,4), %xmm2
	addps	%xmm0, %xmm1
	addps	%xmm0, %xmm2
	addps	%xmm1, %xmm1
	addps	%xmm2, %xmm2
	movups	%xmm1, (%rdx,%rdi,4)
	movups	%xmm2, 16(%rdx,%rdi,4)
	addq	$8, %rdi
	cmpq	%rdi, %rsi
	jne	.LBB1_4
# %bb.5:                                # %middle.block
	cmpq	%rsi, %rax
	je	.LBB1_12
.LBB1_6:                                # %.lr.ph.i.preheader25
	movq	%rax, %r8
	movq	%rsi, %rdi
	andq	$3, %r8
	je	.LBB1_9
# %bb.7:                                # %.lr.ph.i.prol.preheader
	movss	.LCPI1_1(%rip), %xmm0           # xmm0 = [1.0E+0,0.0E+0,0.0E+0,0.0E+0]
	movq	%rsi, %rdi
	.p2align	4
.LBB1_8:                                # %.lr.ph.i.prol
                                        # =>This Inner Loop Header: Depth=1
	movss	(%rcx,%rdi,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, (%rdx,%rdi,4)
	incq	%rdi
	decq	%r8
	jne	.LBB1_8
.LBB1_9:                                # %.lr.ph.i.prol.loopexit
	subq	%rax, %rsi
	cmpq	$-4, %rsi
	ja	.LBB1_12
# %bb.10:                               # %.lr.ph.i.preheader1
	movss	.LCPI1_1(%rip), %xmm0           # xmm0 = [1.0E+0,0.0E+0,0.0E+0,0.0E+0]
	.p2align	4
.LBB1_11:                               # %.lr.ph.i
                                        # =>This Inner Loop Header: Depth=1
	movss	(%rcx,%rdi,4), %xmm1            # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, (%rdx,%rdi,4)
	movss	4(%rcx,%rdi,4), %xmm1           # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, 4(%rdx,%rdi,4)
	movss	8(%rcx,%rdi,4), %xmm1           # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, 8(%rdx,%rdi,4)
	movss	12(%rcx,%rdi,4), %xmm1          # xmm1 = mem[0],zero,zero,zero
	addss	%xmm0, %xmm1
	addss	%xmm1, %xmm1
	movss	%xmm1, 12(%rdx,%rdi,4)
	addq	$4, %rdi
	cmpq	%rdi, %rax
	jne	.LBB1_11
.LBB1_12:                               # %elementwise.exit
	retq
.Lfunc_end1:
	.size	_mlir_ciface_elementwise, .Lfunc_end1-_mlir_ciface_elementwise
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
