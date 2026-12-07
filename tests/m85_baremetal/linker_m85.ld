ENTRY(Reset_Handler)

MEMORY
{
    CODE (rx)  : ORIGIN = 0x10000000, LENGTH = 64K
    SRAM (rwx) : ORIGIN = 0x20000000, LENGTH = 64K
}

SECTIONS
{
    .text :
    {
        KEEP(*(.isr_vector))
        *(.text*)
        *(.rodata*)
    } > CODE

    .data :
    {
        *(.data*)
    } > SRAM AT > CODE

    .bss :
    {
        *(.bss*)
        *(COMMON)
    } > SRAM
}
