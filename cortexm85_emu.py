#!/usr/bin/env python3
"""
cortexm85_emu.py — Pure-Python ARM Cortex-M85 (ARMv8.1-M Thumb/Thumb-2)
emulator and optional arm-none-eabi toolchain wrapper.

Memory map (MPS3 / Corstone-310 / RA8D1 style):
  - Code Arena : 0x1000_0000 .. 0x1001_0000 (64 KB, RWX)
  - SRAM/Stack : 0x2000_0000 .. 0x2001_0000 (64 KB, RW; SP = 0x2000_FF00)
  - Return LR  : 0xFFFF_FFFC (Thumb bit 0xFFFF_FFFD)

ABI (AAPCS):
  - Arguments in r0, r1
  - Return value in r0
  - Exit via `bx lr` (0x4770) or `pop {..., pc}` when LR == sentinel

Usage:
  python3 cortexm85_emu.py test
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from typing import Any

CODE_BASE = 0x1000_0000
CODE_SIZE = 0x0001_0000
SRAM_BASE = 0x2000_0000
SRAM_SIZE = 0x0001_0000
INIT_SP = SRAM_BASE + SRAM_SIZE - 0x100
RETURN_SENTINEL = 0xFFFF_FFFC

REG_NAMES = [
    "r0", "r1", "r2", "r3", "r4", "r5", "r6", "r7",
    "r8", "r9", "r10", "r11", "r12", "sp", "lr", "pc",
]


def _u32(v: int) -> int:
    return v & 0xFFFF_FFFF


def _s32(v: int) -> int:
    v &= 0xFFFF_FFFF
    return v - 0x1_0000_0000 if (v & 0x8000_0000) else v


def _sign_extend(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    return (val & (sign - 1)) - (val & sign)


def _is_thumb32(hw1: int) -> bool:
    top5 = (hw1 >> 11) & 0x1F
    return top5 in (0x1D, 0x1E, 0x1F)


@dataclass
class M85ExecResult:
    ok: bool
    exit_r0: int
    cycles: int
    fault: str | None = None
    fault_pc: int | None = None
    error: str = ""
    regs: list[int] = field(default_factory=list)
    xpsr: int = 0
    backend: str = "python-cortex-m85"
    trace: list[dict[str, Any]] = field(default_factory=list)
    opcode_hist: dict[str, int] = field(default_factory=dict)


class CortexM85Emulator:
    """Pure-Python ARMv8.1-M (Cortex-M85) Thumb / Thumb-2 emulator."""

    def __init__(self, max_steps: int = 50_000) -> None:
        self.max_steps = max_steps

    def run(
        self,
        code_bytes: bytes,
        r0: int = 0,
        r1: int = 0,
        trace: bool = False,
        trace_limit: int = 200,
    ) -> M85ExecResult:
        if not code_bytes or (len(code_bytes) % 2) != 0 or len(code_bytes) > CODE_SIZE:
            return M85ExecResult(
                ok=False,
                exit_r0=0,
                cycles=0,
                fault="UsageFault",
                fault_pc=CODE_BASE,
                error=f"Invalid Thumb code size {len(code_bytes)} (must be non-empty, 2-byte aligned, <= {CODE_SIZE})",
            )

        code_mem = bytearray(CODE_SIZE)
        code_mem[: len(code_bytes)] = code_bytes
        sram_mem = bytearray(SRAM_SIZE)

        regs = [0] * 16
        regs[0] = _u32(r0)
        regs[1] = _u32(r1)
        regs[13] = INIT_SP
        regs[14] = RETURN_SENTINEL | 1
        regs[15] = CODE_BASE

        # APSR flags: N(31), Z(30), C(29), V(28)
        n_flag = z_flag = c_flag = v_flag = 0
        trace_rows: list[dict[str, Any]] = []
        op_hist: dict[str, int] = {}

        def _xpsr() -> int:
            return (n_flag << 31) | (z_flag << 30) | (c_flag << 29) | (v_flag << 28) | (1 << 24)

        def _set_nz(val: int) -> None:
            nonlocal n_flag, z_flag
            u = _u32(val)
            n_flag = 1 if (u & 0x8000_0000) else 0
            z_flag = 1 if u == 0 else 0

        def _add_with_carry(a: int, b: int, carry_in: int) -> tuple[int, int, int]:
            ua, ub = _u32(a), _u32(b)
            usum = ua + ub + carry_in
            ssum = _s32(ua) + _s32(ub) + carry_in
            res = _u32(usum)
            cout = 1 if usum > 0xFFFF_FFFF else 0
            vout = 1 if (_s32(res) != ssum) else 0
            return res, cout, vout

        def _cond_passed(cond: int) -> bool:
            c = cond & 0xF
            if c == 0x0:
                return z_flag == 1
            if c == 0x1:
                return z_flag == 0
            if c == 0x2:
                return c_flag == 1
            if c == 0x3:
                return c_flag == 0
            if c == 0x4:
                return n_flag == 1
            if c == 0x5:
                return n_flag == 0
            if c == 0x6:
                return v_flag == 1
            if c == 0x7:
                return v_flag == 0
            if c == 0x8:
                return c_flag == 1 and z_flag == 0
            if c == 0x9:
                return c_flag == 0 or z_flag == 1
            if c == 0xA:
                return n_flag == v_flag
            if c == 0xB:
                return n_flag != v_flag
            if c == 0xC:
                return z_flag == 0 and (n_flag == v_flag)
            if c == 0xD:
                return z_flag == 1 or (n_flag != v_flag)
            return True

        def _read_mem(addr: int, size: int) -> tuple[bool, int]:
            addr = _u32(addr)
            if CODE_BASE <= addr and addr + size <= CODE_BASE + CODE_SIZE:
                off = addr - CODE_BASE
                return True, int.from_bytes(code_mem[off : off + size], "little")
            if SRAM_BASE <= addr and addr + size <= SRAM_BASE + SRAM_SIZE:
                off = addr - SRAM_BASE
                return True, int.from_bytes(sram_mem[off : off + size], "little")
            return False, 0

        def _write_mem(addr: int, size: int, val: int) -> bool:
            addr = _u32(addr)
            if SRAM_BASE <= addr and addr + size <= SRAM_BASE + SRAM_SIZE:
                off = addr - SRAM_BASE
                sram_mem[off : off + size] = (val & ((1 << (8 * size)) - 1)).to_bytes(size, "little")
                return True
            return False

        def _fault(kind: str, pc_val: int, msg: str) -> M85ExecResult:
            return M85ExecResult(
                ok=False,
                exit_r0=_s32(regs[0]),
                cycles=cycles,
                fault=kind,
                fault_pc=pc_val,
                error=msg,
                regs=list(regs),
                xpsr=_xpsr(),
                trace=trace_rows,
                opcode_hist=op_hist,
            )

        cycles = 0
        while cycles < self.max_steps:
            pc = regs[15]
            if (pc & ~1) == (RETURN_SENTINEL & ~1):
                return M85ExecResult(
                    ok=True,
                    exit_r0=_s32(regs[0]),
                    cycles=cycles,
                    regs=list(regs),
                    xpsr=_xpsr(),
                    trace=trace_rows,
                    opcode_hist=op_hist,
                )
            if pc < CODE_BASE or pc + 2 > CODE_BASE + len(code_bytes) or (pc & 1):
                return _fault("MemManage", pc, f"Fetch out of code bounds at 0x{pc:08x}")

            off = pc - CODE_BASE
            hw1 = int.from_bytes(code_mem[off : off + 2], "little")
            cycles += 1
            op_label = "UNK"
            next_pc = pc + 2
            insn_val = hw1

            if _is_thumb32(hw1):
                if off + 4 > len(code_bytes):
                    return _fault("MemManage", pc, f"Truncated 32-bit Thumb-2 insn at 0x{pc:08x}")
                hw2 = int.from_bytes(code_mem[off + 2 : off + 4], "little")
                insn_val = (hw1 << 16) | hw2
                next_pc = pc + 4

                # 32-bit Thumb-2 branches & data processing
                if (hw1 & 0xF800) == 0xF000 and (hw2 & 0x8000) == 0x8000:
                    s = (hw1 >> 10) & 1
                    j1 = (hw2 >> 13) & 1
                    j2 = (hw2 >> 11) & 1
                    if (hw2 & 0x5000) == 0x5000:
                        # BL imm24
                        op_label = "BL"
                        i1 = 1 ^ (j1 ^ s)
                        i2 = 1 ^ (j2 ^ s)
                        imm = (s << 24) | (i1 << 23) | (i2 << 22) | ((hw1 & 0x3FF) << 12) | ((hw2 & 0x7FF) << 1)
                        regs[14] = _u32((pc + 4) | 1)
                        next_pc = _u32(pc + 4 + _sign_extend(imm, 25))
                    elif (hw2 & 0x5000) == 0x1000:
                        # B.W unconditional
                        op_label = "B.W"
                        i1 = 1 ^ (j1 ^ s)
                        i2 = 1 ^ (j2 ^ s)
                        imm = (s << 24) | (i1 << 23) | (i2 << 22) | ((hw1 & 0x3FF) << 12) | ((hw2 & 0x7FF) << 1)
                        next_pc = _u32(pc + 4 + _sign_extend(imm, 25))
                    else:
                        # B<cond>.W
                        op_label = "BCOND.W"
                        cond = (hw1 >> 6) & 0xF
                        imm = (s << 20) | (j2 << 19) | (j1 << 18) | ((hw1 & 0x3F) << 12) | ((hw2 & 0x7FF) << 1)
                        if _cond_passed(cond):
                            next_pc = _u32(pc + 4 + _sign_extend(imm, 21))
                elif (hw1 & 0xFB00) == 0xF200 and (hw2 & 0x8000) == 0:
                    # MOVW / MOVT
                    i_bit = (hw1 >> 10) & 1
                    op_sub = (hw1 >> 4) & 0x1F
                    imm4 = hw1 & 0xF
                    imm3 = (hw2 >> 12) & 0x7
                    rd = (hw2 >> 8) & 0xF
                    imm8 = hw2 & 0xFF
                    imm16 = (imm4 << 12) | (i_bit << 11) | (imm3 << 8) | imm8
                    if op_sub == 0x04:
                        op_label = "MOVW"
                        regs[rd] = imm16
                    elif op_sub == 0x0C:
                        op_label = "MOVT"
                        regs[rd] = _u32((regs[rd] & 0xFFFF) | (imm16 << 16))
                    else:
                        return _fault("UsageFault", pc, f"Unsupported Thumb-2 imm16 op 0x{insn_val:08x}")
                elif (hw1 & 0xFFF0) == 0xFB00 and (hw2 & 0x00E0) == 0x0000:
                    # MUL / MLA / MLS
                    rn = hw1 & 0xF
                    ra = (hw2 >> 12) & 0xF
                    rd = (hw2 >> 8) & 0xF
                    rm = hw2 & 0xF
                    op2 = (hw2 >> 4) & 0xF
                    if op2 == 0 and ra == 0xF:
                        op_label = "MUL.W"
                        regs[rd] = _u32(regs[rn] * regs[rm])
                    elif op2 == 0:
                        op_label = "MLA"
                        regs[rd] = _u32(regs[rn] * regs[rm] + regs[ra])
                    elif op2 == 1:
                        op_label = "MLS"
                        regs[rd] = _u32(regs[ra] - regs[rn] * regs[rm])
                    else:
                        return _fault("UsageFault", pc, f"Unsupported Thumb-2 MUL op 0x{insn_val:08x}")
                elif (hw1 & 0xFFD0) == 0xFB90 and (hw2 & 0xF0F0) == 0xF0F0:
                    # SDIV / UDIV
                    rn = hw1 & 0xF
                    rd = (hw2 >> 8) & 0xF
                    rm = hw2 & 0xF
                    is_udiv = bool((hw1 >> 5) & 1)
                    op_label = "UDIV" if is_udiv else "SDIV"
                    if is_udiv:
                        regs[rd] = 0 if regs[rm] == 0 else _u32(regs[rn] // regs[rm])
                    else:
                        a, b = _s32(regs[rn]), _s32(regs[rm])
                        if b == 0:
                            regs[rd] = 0
                        elif a == -0x8000_0000 and b == -1:
                            regs[rd] = 0x8000_0000
                        else:
                            q = int(abs(a) // abs(b))
                            regs[rd] = _u32(-q if (a < 0) ^ (b < 0) else q)
                elif (hw1 & 0xFF70) in (0xF850, 0xF8D0, 0xF840, 0xF8C0):
                    # LDR.W / STR.W imm12 (T3)
                    rn = hw1 & 0xF
                    rt = (hw2 >> 12) & 0xF
                    imm12 = hw2 & 0xFFF
                    is_load = bool((hw1 >> 4) & 1)
                    is_add = bool((hw1 >> 7) & 1)
                    addr = _u32(regs[rn] + (imm12 if is_add else -imm12))
                    if is_load:
                        op_label = "LDR.W"
                        ok_m, val = _read_mem(addr, 4)
                        if not ok_m:
                            return _fault("MemManage", pc, f"Invalid LDR.W at 0x{addr:08x}")
                        if rt == 15:
                            next_pc = val & ~1
                        else:
                            regs[rt] = val
                    else:
                        op_label = "STR.W"
                        if not _write_mem(addr, 4, regs[rt]):
                            return _fault("MemManage", pc, f"Invalid STR.W at 0x{addr:08x}")
                else:
                    return _fault("UsageFault", pc, f"Unsupported 32-bit Thumb-2 insn 0x{insn_val:08x}")
            else:
                # 16-bit Thumb instructions
                top3 = (hw1 >> 13) & 0x7
                if hw1 == 0xBF00:
                    op_label = "NOP"
                elif top3 == 0b000:
                    op = (hw1 >> 11) & 0x3
                    imm5 = (hw1 >> 6) & 0x1F
                    rm = (hw1 >> 3) & 0x7
                    rd = hw1 & 0x7
                    if op == 0b11:
                        # ADD/SUB (3-bit reg or imm3)
                        opc = (hw1 >> 9) & 0x3
                        rn_imm = (hw1 >> 6) & 0x7
                        if opc == 0:
                            op_label = "ADDS"
                            res, c_flag, v_flag = _add_with_carry(regs[rm], regs[rn_imm], 0)
                        elif opc == 1:
                            op_label = "SUBS"
                            res, c_flag, v_flag = _add_with_carry(regs[rm], ~regs[rn_imm], 1)
                        elif opc == 2:
                            op_label = "ADDS"
                            res, c_flag, v_flag = _add_with_carry(regs[rm], rn_imm, 0)
                        else:
                            op_label = "SUBS"
                            res, c_flag, v_flag = _add_with_carry(regs[rm], ~rn_imm, 1)
                        regs[rd] = res
                        _set_nz(res)
                    elif op == 0b00:
                        op_label = "LSLS"
                        if imm5 == 0:
                            regs[rd] = regs[rm]
                        else:
                            c_flag = (regs[rm] >> (32 - imm5)) & 1
                            regs[rd] = _u32(regs[rm] << imm5)
                        _set_nz(regs[rd])
                    elif op == 0b01:
                        op_label = "LSRS"
                        sh = 32 if imm5 == 0 else imm5
                        c_flag = (regs[rm] >> (sh - 1)) & 1
                        regs[rd] = 0 if sh == 32 else _u32(regs[rm] >> sh)
                        _set_nz(regs[rd])
                    elif op == 0b10:
                        op_label = "ASRS"
                        sh = 32 if imm5 == 0 else imm5
                        sval = _s32(regs[rm])
                        c_flag = (regs[rm] >> (sh - 1)) & 1 if sh <= 32 else 0
                        regs[rd] = _u32(-1 if (sh == 32 and sval < 0) else (0 if sh == 32 else (sval >> sh)))
                        _set_nz(regs[rd])
                elif top3 == 0b001:
                    op = (hw1 >> 11) & 0x3
                    rd = (hw1 >> 8) & 0x7
                    imm8 = hw1 & 0xFF
                    if op == 0b00:
                        op_label = "MOVS"
                        regs[rd] = imm8
                        _set_nz(imm8)
                    elif op == 0b01:
                        op_label = "CMP"
                        res, c_flag, v_flag = _add_with_carry(regs[rd], ~imm8, 1)
                        _set_nz(res)
                    elif op == 0b10:
                        op_label = "ADDS"
                        res, c_flag, v_flag = _add_with_carry(regs[rd], imm8, 0)
                        regs[rd] = res
                        _set_nz(res)
                    else:
                        op_label = "SUBS"
                        res, c_flag, v_flag = _add_with_carry(regs[rd], ~imm8, 1)
                        regs[rd] = res
                        _set_nz(res)
                elif (hw1 & 0xFC00) == 0x4000:
                    # Data-processing (16-bit)
                    op = (hw1 >> 6) & 0xF
                    rm = (hw1 >> 3) & 0x7
                    rdn = hw1 & 0x7
                    if op == 0x0:
                        op_label = "ANDS"
                        regs[rdn] = _u32(regs[rdn] & regs[rm])
                        _set_nz(regs[rdn])
                    elif op == 0x1:
                        op_label = "EORS"
                        regs[rdn] = _u32(regs[rdn] ^ regs[rm])
                        _set_nz(regs[rdn])
                    elif op == 0x2:
                        op_label = "LSLS"
                        sh = regs[rm] & 0xFF
                        if sh > 0:
                            c_flag = (regs[rdn] >> (32 - sh)) & 1 if sh <= 32 else 0
                            regs[rdn] = 0 if sh >= 32 else _u32(regs[rdn] << sh)
                        _set_nz(regs[rdn])
                    elif op == 0x3:
                        op_label = "LSRS"
                        sh = regs[rm] & 0xFF
                        if sh > 0:
                            c_flag = (regs[rdn] >> (sh - 1)) & 1 if sh <= 32 else 0
                            regs[rdn] = 0 if sh >= 32 else _u32(regs[rdn] >> sh)
                        _set_nz(regs[rdn])
                    elif op == 0x4:
                        op_label = "ASRS"
                        sh = regs[rm] & 0xFF
                        if sh > 0:
                            sval = _s32(regs[rdn])
                            c_flag = (regs[rdn] >> (sh - 1)) & 1 if sh <= 32 else (1 if sval < 0 else 0)
                            regs[rdn] = _u32((-1 if sval < 0 else 0) if sh >= 32 else (sval >> sh))
                        _set_nz(regs[rdn])
                    elif op == 0x9:
                        op_label = "RSBS"
                        res, c_flag, v_flag = _add_with_carry(0, ~regs[rm], 1)
                        regs[rdn] = res
                        _set_nz(res)
                    elif op == 0xA:
                        op_label = "CMP"
                        res, c_flag, v_flag = _add_with_carry(regs[rdn], ~regs[rm], 1)
                        _set_nz(res)
                    elif op == 0xC:
                        op_label = "ORRS"
                        regs[rdn] = _u32(regs[rdn] | regs[rm])
                        _set_nz(regs[rdn])
                    elif op == 0xD:
                        op_label = "MULS"
                        regs[rdn] = _u32(regs[rdn] * regs[rm])
                        _set_nz(regs[rdn])
                    elif op == 0xE:
                        op_label = "BICS"
                        regs[rdn] = _u32(regs[rdn] & ~regs[rm])
                        _set_nz(regs[rdn])
                    elif op == 0xF:
                        op_label = "MVNS"
                        regs[rdn] = _u32(~regs[rm])
                        _set_nz(regs[rdn])
                    else:
                        return _fault("UsageFault", pc, f"Unsupported 16-bit DP op={op} at 0x{pc:08x}")
                elif (hw1 & 0xFC00) == 0x4400:
                    # Special data & branch exchange: ADD(high), CMP(high), MOV(high), BX, BLX
                    op = (hw1 >> 8) & 0x3
                    rm = (hw1 >> 3) & 0xF
                    rd = ((hw1 >> 4) & 0x8) | (hw1 & 0x7)
                    val_m = (pc + 4) if rm == 15 else regs[rm]
                    if op == 0b00:
                        op_label = "ADD"
                        if rd == 15:
                            next_pc = _u32(regs[15] + 4 + val_m) & ~1
                        else:
                            regs[rd] = _u32(regs[rd] + val_m)
                    elif op == 0b01:
                        op_label = "CMP"
                        res, c_flag, v_flag = _add_with_carry(regs[rd], ~val_m, 1)
                        _set_nz(res)
                    elif op == 0b10:
                        op_label = "MOV"
                        if rd == 15:
                            next_pc = val_m & ~1
                        else:
                            regs[rd] = val_m
                    elif op == 0b11:
                        link = bool((hw1 >> 7) & 1)
                        op_label = "BLX" if link else "BX"
                        if link:
                            regs[14] = _u32((pc + 2) | 1)
                        next_pc = val_m & ~1
                elif (hw1 & 0xF000) in (0x5000, 0x6000, 0x7000, 0x8000, 0x9000):
                    # Load/Store (16-bit)
                    if (hw1 & 0xF000) == 0x6000:
                        is_load = bool((hw1 >> 11) & 1)
                        imm5 = ((hw1 >> 6) & 0x1F) * 4
                        rn = (hw1 >> 3) & 0x7
                        rt = hw1 & 0x7
                        addr = _u32(regs[rn] + imm5)
                        if is_load:
                            op_label = "LDR"
                            ok_m, v = _read_mem(addr, 4)
                            if not ok_m:
                                return _fault("MemManage", pc, f"Invalid LDR at 0x{addr:08x}")
                            regs[rt] = v
                        else:
                            op_label = "STR"
                            if not _write_mem(addr, 4, regs[rt]):
                                return _fault("MemManage", pc, f"Invalid STR at 0x{addr:08x}")
                    elif (hw1 & 0xF000) == 0x9000:
                        is_load = bool((hw1 >> 11) & 1)
                        rt = (hw1 >> 8) & 0x7
                        imm8 = (hw1 & 0xFF) * 4
                        addr = _u32(regs[13] + imm8)
                        if is_load:
                            op_label = "LDR_SP"
                            ok_m, v = _read_mem(addr, 4)
                            if not ok_m:
                                return _fault("MemManage", pc, f"Invalid SP LDR at 0x{addr:08x}")
                            regs[rt] = v
                        else:
                            op_label = "STR_SP"
                            if not _write_mem(addr, 4, regs[rt]):
                                return _fault("MemManage", pc, f"Invalid SP STR at 0x{addr:08x}")
                    else:
                        return _fault("UsageFault", pc, f"Unsupported load/store 0x{hw1:04x}")
                elif (hw1 & 0xF600) == 0xB400:
                    # PUSH / POP
                    is_pop = bool((hw1 >> 11) & 1)
                    extra = bool((hw1 >> 8) & 1)
                    reg_mask = hw1 & 0xFF
                    if not is_pop:
                        op_label = "PUSH"
                        push_list = [i for i in range(8) if (reg_mask >> i) & 1]
                        if extra:
                            push_list.append(14)
                        sp = _u32(regs[13] - 4 * len(push_list))
                        for idx, rnum in enumerate(push_list):
                            if not _write_mem(sp + 4 * idx, 4, regs[rnum]):
                                return _fault("MemManage", pc, f"Stack overflow PUSH at 0x{sp:08x}")
                        regs[13] = sp
                    else:
                        op_label = "POP"
                        pop_list = [i for i in range(8) if (reg_mask >> i) & 1]
                        if extra:
                            pop_list.append(15)
                        sp = regs[13]
                        for idx, rnum in enumerate(pop_list):
                            ok_m, v = _read_mem(sp + 4 * idx, 4)
                            if not ok_m:
                                return _fault("MemManage", pc, f"Stack underflow POP at 0x{sp:08x}")
                            if rnum == 15:
                                next_pc = v & ~1
                            else:
                                regs[rnum] = v
                        regs[13] = _u32(sp + 4 * len(pop_list))
                elif (hw1 & 0xFF00) == 0xB000:
                    # ADD/SUB SP, imm7*4
                    imm7 = (hw1 & 0x7F) * 4
                    if (hw1 >> 7) & 1:
                        op_label = "SUB_SP"
                        regs[13] = _u32(regs[13] - imm7)
                    else:
                        op_label = "ADD_SP"
                        regs[13] = _u32(regs[13] + imm7)
                elif (hw1 & 0xF000) == 0xD000:
                    cond = (hw1 >> 8) & 0xF
                    if cond >= 0xE:
                        return _fault("UsageFault", pc, f"SVC/UDF trap 0x{hw1:04x}")
                    op_label = "BCOND"
                    if _cond_passed(cond):
                        next_pc = _u32(pc + 4 + (_sign_extend(hw1 & 0xFF, 8) << 1))
                elif (hw1 & 0xF800) == 0xE000:
                    op_label = "B"
                    next_pc = _u32(pc + 4 + (_sign_extend(hw1 & 0x7FF, 11) << 1))
                else:
                    return _fault("UsageFault", pc, f"Unsupported 16-bit Thumb insn 0x{hw1:04x}")

            op_hist[op_label] = op_hist.get(op_label, 0) + 1
            if trace and len(trace_rows) < trace_limit:
                trace_rows.append({
                    "cycle": cycles,
                    "pc": pc,
                    "insn": insn_val,
                    "op": op_label,
                    "r0": _s32(regs[0]),
                    "r1": _s32(regs[1]),
                    "sp": regs[13],
                    "next_pc": next_pc,
                })
            regs[15] = next_pc

        return _fault("Watchdog", regs[15], f"Exceeded max_steps={self.max_steps}")


def run_m85(
    code_bytes: bytes,
    r0: int = 0,
    r1: int = 0,
    max_steps: int = 50_000,
    trace: bool = False,
    trace_limit: int = 200,
) -> M85ExecResult:
    return CortexM85Emulator(max_steps=max_steps).run(
        code_bytes, r0=r0, r1=r1, trace=trace, trace_limit=trace_limit
    )


def compile_c_to_m85_bin(c_source: str, opt: str = "-O2") -> bytes:
    """Compile a freestanding C function into a raw Thumb-2 Cortex-M85 .bin."""
    cc = shutil.which("arm-none-eabi-gcc")
    objcopy = shutil.which("arm-none-eabi-objcopy")
    if not cc or not objcopy:
        raise RuntimeError(
            "arm-none-eabi-gcc and arm-none-eabi-objcopy are required to compile C to Cortex-M85."
        )
    with tempfile.TemporaryDirectory() as tmp:
        c_path = os.path.join(tmp, "kernel.c")
        obj_path = os.path.join(tmp, "kernel.o")
        elf_path = os.path.join(tmp, "kernel.elf")
        bin_path = os.path.join(tmp, "kernel.bin")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(c_source)
        c_flag = "-mcpu=cortex-m85"
        res_cc = subprocess.run(
            [
                cc, c_flag, "-mthumb", opt,
                "-ffreestanding", "-nostdlib", "-c", c_path, "-o", obj_path,
            ],
            capture_output=True,
            text=True,
        )
        if res_cc.returncode != 0:
            c_flag = "-march=armv8.1-m.main"
            subprocess.run(
                [
                    cc, c_flag, "-mthumb", opt,
                    "-ffreestanding", "-nostdlib", "-c", c_path, "-o", obj_path,
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        subprocess.run(
            [
                cc, c_flag, "-mthumb", "-nostdlib",
                "-Wl,-Ttext=0x10000000", obj_path, "-o", elf_path,
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        subprocess.run([objcopy, "-O", "binary", elf_path, bin_path], check=True)
        with open(bin_path, "rb") as f:
            return f.read()


def disassemble_m85(code_bytes: bytes) -> str:
    """Disassemble Thumb/Thumb-2 binary via arm-none-eabi-objdump or halfword fallback."""
    objdump = shutil.which("arm-none-eabi-objdump")
    if objdump:
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "prog.bin")
            with open(p, "wb") as f:
                f.write(code_bytes)
            proc = subprocess.run(
                [objdump, "-D", "-b", "binary", "-m", "arm", "-M", "force-thumb", p],
                capture_output=True,
                text=True,
            )
            if proc.returncode == 0 and proc.stdout:
                return proc.stdout

    lines = [f"0x{CODE_BASE:08x} <cortex-m85-thumb>:"]
    off = 0
    while off + 2 <= len(code_bytes):
        hw1 = int.from_bytes(code_bytes[off : off + 2], "little")
        if _is_thumb32(hw1) and off + 4 <= len(code_bytes):
            hw2 = int.from_bytes(code_bytes[off + 2 : off + 4], "little")
            lines.append(f"  {CODE_BASE + off:08x}:  {hw1:04x} {hw2:04x}   (thumb32)")
            off += 4
        else:
            lines.append(f"  {CODE_BASE + off:08x}:  {hw1:04x}        (thumb16)")
            off += 2
    return "\n".join(lines)


def self_test() -> bool:
    """Run built-in Cortex-M85 emulator verification tests."""
    emu = CortexM85Emulator()
    checks = []

    # 1. add r0, r0, r1 (0x4408); bx lr (0x4770)
    res_add = emu.run(bytes.fromhex("08447047"), r0=4, r1=5)
    checks.append(("add(4,5)==9", res_add.ok and res_add.exit_r0 == 9))

    # 2. sdiv r0, r0, r1 (0xfb90 0xf0f1); bx lr (0x4770)
    res_div = emu.run(bytes.fromhex("90fbf1f07047"), r0=-42, r1=6)
    checks.append(("sdiv(-42,6)==-7", res_div.ok and res_div.exit_r0 == -7))

    # 3. gcd(r0, r1):
    # loop: cmp r1, #0 (0x2900); beq done (0xd006); sdiv r2, r0, r1 (0xfb90 0xf2f1);
    #       mls r2, r2, r1, r0 (0xfb02 0x0211); mov r0, r1 (0x4608); mov r1, r2 (0x4611); b loop (0xe7f6)
    # done: bx lr (0x4770)
    gcd_hex = "002906d090fbf1f202fb110208461146f6e77047"
    res_gcd = emu.run(bytes.fromhex(gcd_hex), r0=48, r1=18, trace=True)
    checks.append(("gcd(48,18)==6", res_gcd.ok and res_gcd.exit_r0 == 6))

    # 4. push {r4, lr} (0xb510); movs r4, #10 (0x240a); adds r0, r0, r4 (0x1900); pop {r4, pc} (0xbd10)
    res_stack = emu.run(bytes.fromhex("10b50a24001910bd"), r0=32)
    checks.append(("push/pop(32+10)==42", res_stack.ok and res_stack.exit_r0 == 42))

    # 5. Trap on invalid 16-bit UDF (0xde00)
    res_trap = emu.run(bytes.fromhex("00de"))
    checks.append(("udf_trap", (not res_trap.ok) and res_trap.fault == "UsageFault"))

    for name, ok in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] cortexm85_emu: {name}")
    return all(ok for _, ok in checks)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "test":
        raise SystemExit(0 if self_test() else 1)
    print("Usage: python3 cortexm85_emu.py test")
