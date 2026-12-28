	.file	"LLVMDialectModule"
	.section	.rodata.cst16,"aM",@progbits,16
	.p2align	4, 0x0                          # -- Begin function elementwise
.LCPI0_0:
	.long	0                               # 0x0
	.long	1                               # 0x1
	.long	2                               # 0x2
	.long	3                               # 0x3
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0
.LCPI0_1:
	.long	0x3f800000                      # float 1
.LCPI0_2:
	.byte	0                               # 0x0
	.byte	1                               # 0x1
	.byte	2                               # 0x2
	.byte	3                               # 0x3
	.text
	.globl	elementwise
	.p2align	4
	.type	elementwise,@function
elementwise:                            # @elementwise
# %bb.0:
	testq	%rcx, %rcx
	jle	.LBB0_3
# %bb.1:                                # %.lr.ph.preheader
	movq	8(%rsp), %rax
	xorl	%edx, %edx
	vpmovsxbd	.LCPI0_2(%rip), %xmm0   # xmm0 = [0,1,2,3]
	vbroadcastss	.LCPI0_1(%rip), %xmm1   # xmm1 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	movq	%rcx, %rdi
	.p2align	4
.LBB0_2:                                # %.lr.ph
                                        # =>This Inner Loop Header: Depth=1
	cmpq	$4, %rdi
	movl	$4, %r8d
	cmovlq	%rdi, %r8
	vpbroadcastd	%r8d, %xmm2
	vpcmpgtd	%xmm0, %xmm2, %k1
	vmovups	(%rsi,%rdx,4), %xmm2 {%k1} {z}
	vaddps	%xmm1, %xmm2, %xmm2
	vaddps	%xmm2, %xmm2, %xmm2
	vmovups	%xmm2, (%rax,%rdx,4) {%k1}
	addq	$4, %rdx
	addq	$-4, %rdi
	cmpq	%rcx, %rdx
	jl	.LBB0_2
.LBB0_3:                                # %._crit_edge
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
	.section	.rodata.cst4,"aM",@progbits,4
	.p2align	2, 0x0
.LCPI1_1:
	.long	0x3f800000                      # float 1
.LCPI1_2:
	.byte	0                               # 0x0
	.byte	1                               # 0x1
	.byte	2                               # 0x2
	.byte	3                               # 0x3
	.text
	.globl	_mlir_ciface_elementwise
	.p2align	4
	.type	_mlir_ciface_elementwise,@function
_mlir_ciface_elementwise:               # @_mlir_ciface_elementwise
# %bb.0:
	movq	24(%rdi), %rax
	testq	%rax, %rax
	jle	.LBB1_3
# %bb.1:                                # %.lr.ph.i.preheader
	movq	8(%rdi), %rcx
	movq	8(%rsi), %rdx
	xorl	%esi, %esi
	vpmovsxbd	.LCPI1_2(%rip), %xmm0   # xmm0 = [0,1,2,3]
	vbroadcastss	.LCPI1_1(%rip), %xmm1   # xmm1 = [1.0E+0,1.0E+0,1.0E+0,1.0E+0]
	movq	%rax, %rdi
	.p2align	4
.LBB1_2:                                # %.lr.ph.i
                                        # =>This Inner Loop Header: Depth=1
	cmpq	$4, %rdi
	movl	$4, %r8d
	cmovlq	%rdi, %r8
	vpbroadcastd	%r8d, %xmm2
	vpcmpgtd	%xmm0, %xmm2, %k1
	vmovups	(%rcx,%rsi,4), %xmm2 {%k1} {z}
	vaddps	%xmm1, %xmm2, %xmm2
	vaddps	%xmm2, %xmm2, %xmm2
	vmovups	%xmm2, (%rdx,%rsi,4) {%k1}
	addq	$4, %rsi
	addq	$-4, %rdi
	cmpq	%rax, %rsi
	jl	.LBB1_2
.LBB1_3:                                # %elementwise.exit
	retq
.Lfunc_end1:
	.size	_mlir_ciface_elementwise, .Lfunc_end1-_mlir_ciface_elementwise
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
