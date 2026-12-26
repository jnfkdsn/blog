	.text
	.file	"<stdin>"
	.globl	sample                          # -- Begin function sample
	.p2align	4, 0x90
	.type	sample,@function
sample:                                 # @sample
	.cfi_startproc
# %bb.0:                                # %entry
	testq	%rsi, %rsi
	jle	.LBB0_1
# %bb.2:                                # %pre
	imull	%ecx, %edx
	xorl	%r8d, %r8d
	xorl	%eax, %eax
	.p2align	4, 0x90
.LBB0_3:                                # %loop
                                        # =>This Inner Loop Header: Depth=1
	movl	(%rdi), %ecx
	addl	%edx, %ecx
	addl	%ecx, %eax
	addq	$1, %r8
	addq	$12, %rdi
	cmpq	%rsi, %r8
	jb	.LBB0_3
# %bb.4:                                # %end
	retq
.LBB0_1:
	xorl	%eax, %eax
	retq
.Lfunc_end0:
	.size	sample, .Lfunc_end0-sample
	.cfi_endproc
                                        # -- End function
	.section	".note.GNU-stack","",@progbits
