/* The benchmark lives in DRAM through P1 (cached), like an add-in's data; see crt0.S. */
ENTRY(_start)
SECTIONS
{
	. = 0x8C010000;
	.text : { *(.text.entry) *(.text .text.*) }
	.rodata : { *(.rodata .rodata.*) }
	.data : { *(.data .data.*) }
	.bss : { *(.bss .bss.*) *(COMMON) }
	_stack_top = 0x8C7F0000;
}
