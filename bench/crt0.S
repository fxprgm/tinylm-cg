/* Bare-metal entry for the emulator benchmark: no OS, no gint. The Go test loads the ELF
   into DRAM (bss is already zero), jumps here and stops at the sleep. */
	.section .text.entry, "ax"
	.global	_start
_start:
	mov.l	1f, r15
	mov.l	2f, r0
	jsr	@r0
	nop
3:	sleep
	bra	3b
	nop
	.align	2
1:	.long	_stack_top
2:	.long	_bench_main
