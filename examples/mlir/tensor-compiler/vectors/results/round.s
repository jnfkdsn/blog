	.file	"LLVMDialectModule"
	.text
	.globl	sum                             # -- Begin function sum
	.p2align	4
	.type	sum,@function
sum:                                    # @sum
	.cfi_startproc
# %bb.0:
	movups	(%rsi), %xmm0
	xorps	%xmm1, %xmm1
	addss	%xmm0, %xmm1
	movaps	%xmm0, %xmm2
	shufps	$85, %xmm0, %xmm2               # xmm2 = xmm2[1,1],xmm0[1,1]
	addss	%xmm1, %xmm2
	movaps	%xmm0, %xmm1
	unpckhpd	%xmm0, %xmm1                    # xmm1 = xmm1[1],xmm0[1]
	addss	%xmm2, %xmm1
	shufps	$255, %xmm0, %xmm0              # xmm0 = xmm0[3,3,3,3]
	addss	%xmm1, %xmm0
	retq
.Lfunc_end0:
	.size	sum, .Lfunc_end0-sum
	.cfi_endproc
                                        # -- End function
	.globl	_mlir_ciface_sum                # -- Begin function _mlir_ciface_sum
	.p2align	4
	.type	_mlir_ciface_sum,@function
_mlir_ciface_sum:                       # @_mlir_ciface_sum
	.cfi_startproc
# %bb.0:
	pushq	%rax
	.cfi_def_cfa_offset 16
	movq	32(%rdi), %r8
	movq	24(%rdi), %rcx
	movq	16(%rdi), %rdx
	movq	(%rdi), %rax
	movq	8(%rdi), %rsi
	movq	%rax, %rdi
	callq	sum@PLT
	popq	%rax
	.cfi_def_cfa_offset 8
	retq
.Lfunc_end1:
	.size	_mlir_ciface_sum, .Lfunc_end1-_mlir_ciface_sum
	.cfi_endproc
                                        # -- End function
	.globl	pair                            # -- Begin function pair
	.p2align	4
	.type	pair,@function
pair:                                   # @pair
	.cfi_startproc
# %bb.0:
	movups	(%rsi), %xmm1
	movaps	%xmm1, %xmm2
	unpckhpd	%xmm1, %xmm2                    # xmm2 = xmm2[1],xmm1[1]
	movaps	%xmm1, %xmm0
	addss	%xmm1, %xmm2
	shufps	$85, %xmm1, %xmm1               # xmm1 = xmm1[1,1,1,1]
	shufps	$255, %xmm0, %xmm0              # xmm0 = xmm0[3,3,3,3]
	addss	%xmm1, %xmm0
	addss	%xmm2, %xmm0
	retq
.Lfunc_end2:
	.size	pair, .Lfunc_end2-pair
	.cfi_endproc
                                        # -- End function
	.globl	_mlir_ciface_pair               # -- Begin function _mlir_ciface_pair
	.p2align	4
	.type	_mlir_ciface_pair,@function
_mlir_ciface_pair:                      # @_mlir_ciface_pair
	.cfi_startproc
# %bb.0:
	pushq	%rax
	.cfi_def_cfa_offset 16
	movq	32(%rdi), %r8
	movq	24(%rdi), %rcx
	movq	16(%rdi), %rdx
	movq	(%rdi), %rax
	movq	8(%rdi), %rsi
	movq	%rax, %rdi
	callq	pair@PLT
	popq	%rax
	.cfi_def_cfa_offset 8
	retq
.Lfunc_end3:
	.size	_mlir_ciface_pair, .Lfunc_end3-_mlir_ciface_pair
	.cfi_endproc
                                        # -- End function
	.globl	separate                        # -- Begin function separate
	.p2align	4
	.type	separate,@function
separate:                               # @separate
	.cfi_startproc
# %bb.0:
	mulss	%xmm1, %xmm0
	addss	%xmm2, %xmm0
	retq
.Lfunc_end4:
	.size	separate, .Lfunc_end4-separate
	.cfi_endproc
                                        # -- End function
	.globl	_mlir_ciface_separate           # -- Begin function _mlir_ciface_separate
	.p2align	4
	.type	_mlir_ciface_separate,@function
_mlir_ciface_separate:                  # @_mlir_ciface_separate
	.cfi_startproc
# %bb.0:
	pushq	%rax
	.cfi_def_cfa_offset 16
	callq	separate@PLT
	popq	%rax
	.cfi_def_cfa_offset 8
	retq
.Lfunc_end5:
	.size	_mlir_ciface_separate, .Lfunc_end5-_mlir_ciface_separate
	.cfi_endproc
                                        # -- End function
	.globl	single                          # -- Begin function single
	.p2align	4
	.type	single,@function
single:                                 # @single
	.cfi_startproc
# %bb.0:
	jmp	fmaf@PLT                        # TAILCALL
.Lfunc_end6:
	.size	single, .Lfunc_end6-single
	.cfi_endproc
                                        # -- End function
	.globl	_mlir_ciface_single             # -- Begin function _mlir_ciface_single
	.p2align	4
	.type	_mlir_ciface_single,@function
_mlir_ciface_single:                    # @_mlir_ciface_single
	.cfi_startproc
# %bb.0:
	pushq	%rax
	.cfi_def_cfa_offset 16
	callq	single@PLT
	popq	%rax
	.cfi_def_cfa_offset 8
	retq
.Lfunc_end7:
	.size	_mlir_ciface_single, .Lfunc_end7-_mlir_ciface_single
	.cfi_endproc
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
