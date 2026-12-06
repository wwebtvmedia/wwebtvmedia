#!/usr/bin/env python3
"""
riscv_emu.py — RV64IM Assembler, Disassembler & SoC Arena Emulator for wwebtvmedia.

Models the asymmetric SoC worker execution environment:
  - Dynamic Code Arena (RWX): 0x8010_0000
  - Shared Mailbox / Stack (RW): 0x8100_0000
  - Epilogue return sentinel in ra: 0xFFFF_FFFF_FFFF_FFFC
  - Watchdog cycle limit + PMP bounds + trap capture (mcause, mepc, mtval)

Supports:
  1. Built-in pure-Python RV64IM emulator (works everywhere, zero extra deps).
  2. Optional `qemu-riscv64` backend (when installed, e.g. on Vast.ai).
  3. `riscv64-unknown-elf-as` / `gcc` / `objcopy` / `objdump` wrappers.
"""

from __future__ import annotations

import argparse
import os
import shutil
import struct
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

ARENA_BASE = 0x8010_0000
ARENA_SIZE = 0x0001_0000  # 64 KB RWX
MAILBOX_BASE = 0x8100_0000
MAILBOX_SIZE = 0x0001_0000  # 64 KB RW (includes worker stack at top)
STACK_TOP = MAILBOX_BASE + MAILBOX_SIZE - 0x100
RET_SENTINEL = 0xFFFF_FFFF_FFFF_FFFC
RET_INSN = 0x00008067  # jalr x0, 0(ra)

MASK32 = 0xFFFF_FFFF
MASK64 = 0xFFFF_FFFF_FFFF_FFFF


def sext(val: int, bits: int) -> int:
    sign = 1 << (bits - 1)
    val &= (1 << bits) - 1
    return (val ^ sign) - sign


def u64(val: int) -> int:
    return val & MASK64


def s64(val: int) -> int:
    return sext(val, 64)


def s32(val: int) -> int:
    return sext(val, 32)


def _trunc_div(a: int, b: int) -> int:
    """Exact integer division truncated toward zero (avoids float64 >2^53 precision loss)."""
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _find_tool(candidates: List[str]) -> Optional[str]:
    for name in candidates:
        path = shutil.which(name)
        if path:
            return path
    return None


def assemble_rv64(asm_text: str, march: str = "rv64im") -> bytes:
    """Assemble RV64 assembly into raw 32-bit little-endian instruction bytes."""
    as_bin = _find_tool(["riscv64-unknown-elf-as", "riscv64-linux-gnu-as"])
    objcopy = _find_tool(["riscv64-unknown-elf-objcopy", "riscv64-linux-gnu-objcopy"])
    if not as_bin or not objcopy:
        raise RuntimeError("riscv64 assembler/objcopy not found in PATH.")

    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "prog.s")
        obj = os.path.join(tmp, "prog.o")
        out = os.path.join(tmp, "prog.bin")
        with open(src, "w", encoding="utf-8") as f:
            f.write(asm_text)
            if not asm_text.endswith("\n"):
                f.write("\n")

        res = subprocess.run(
            [as_bin, f"-march={march}", "-mabi=lp64", src, "-o", obj],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"Assembler error:\n{res.stderr.strip()}")

        res2 = subprocess.run(
            [objcopy, "-O", "binary", "--only-section=.text", obj, out],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        if res2.returncode != 0:
            raise RuntimeError(f"objcopy error:\n{res2.stderr.strip()}")

        with open(out, "rb") as f:
            return f.read()


def compile_c_to_rv64_bin(c_source: str, march: str = "rv64im", opt: str = "-O2") -> bytes:
    """Compile standalone C code with -fPIC into raw 32-bit RV64 instruction bytes."""
    gcc = _find_tool(["riscv64-unknown-elf-gcc", "riscv64-linux-gnu-gcc"])
    objcopy = _find_tool(["riscv64-unknown-elf-objcopy", "riscv64-linux-gnu-objcopy"])
    if not gcc or not objcopy:
        raise RuntimeError("riscv64 gcc/objcopy not found in PATH.")

    with tempfile.TemporaryDirectory() as tmp:
        src = os.path.join(tmp, "prog.c")
        obj = os.path.join(tmp, "prog.o")
        out = os.path.join(tmp, "prog.bin")
        with open(src, "w", encoding="utf-8") as f:
            f.write(c_source)

        res = subprocess.run(
            [gcc, opt, "-fPIC", "-ffreestanding", "-nostdlib",
             f"-march={march}", "-mabi=lp64", "-c", src, "-o", obj],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        if res.returncode != 0:
            raise RuntimeError(f"GCC error:\n{res.stderr.strip()}")

        res2 = subprocess.run(
            [objcopy, "-O", "binary", "--only-section=.text", obj, out],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        if res2.returncode != 0:
            raise RuntimeError(f"objcopy error:\n{res2.stderr.strip()}")

        with open(out, "rb") as f:
            return f.read()


def disassemble_rv64(code_bytes: bytes) -> str:
    """Disassemble raw 32-bit RV64 binary bytes using objdump."""
    objdump = _find_tool(["riscv64-unknown-elf-objdump", "riscv64-linux-gnu-objdump"])
    if not objdump:
        words = [
            f"0x{ARENA_BASE + i:08x}: 0x{int.from_bytes(code_bytes[i:i+4], 'little'):08x}"
            for i in range(0, len(code_bytes) - (len(code_bytes) % 4), 4)
        ]
        return "\n".join(words)

    with tempfile.TemporaryDirectory() as tmp:
        raw = os.path.join(tmp, "prog.bin")
        with open(raw, "wb") as f:
            f.write(code_bytes)
        res = subprocess.run(
            [objdump, "-D", "-b", "binary", "-m", "riscv:rv64",
             f"--adjust-vma=0x{ARENA_BASE:x}", raw],
            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
        )
        return res.stdout if res.returncode == 0 else res.stderr


_OPCODE_NAMES = {
    0x37: "LUI", 0x17: "AUIPC", 0x6F: "JAL", 0x67: "JALR",
    0x63: "BRANCH", 0x03: "LOAD", 0x23: "STORE", 0x13: "OP-IMM",
    0x1B: "OP-IMM-32", 0x33: "OP", 0x3B: "OP-32", 0x0F: "FENCE",
    0x73: "SYSTEM",
}


@dataclass
class ExecResult:
    ok: bool
    exit_a0: int
    cycles: int
    mcause: Optional[int] = None
    mepc: Optional[int] = None
    mtval: Optional[int] = None
    error: str = ""
    regs: List[int] = field(default_factory=list)
    backend: str = "python-rv64im"
    trace: List[Dict[str, Any]] = field(default_factory=list)
    opcode_hist: Dict[str, int] = field(default_factory=dict)


class RV64Emulator:
    """Pure-Python RV64IM SoC Arena emulator with PMP bounds and trap capture."""

    def __init__(self, max_steps: int = 50_000):
        self.max_steps = max_steps
        self.arena = bytearray(ARENA_SIZE)
        self.mailbox = bytearray(MAILBOX_SIZE)
        self.regs = [0] * 32
        self.pc = ARENA_BASE

    def _mem_region(self, addr: int, size: int, write: bool = False, execute: bool = False):
        addr = u64(addr)
        if ARENA_BASE <= addr and addr + size <= ARENA_BASE + ARENA_SIZE:
            return self.arena, addr - ARENA_BASE
        if MAILBOX_BASE <= addr and addr + size <= MAILBOX_BASE + MAILBOX_SIZE:
            if execute:
                raise PermissionError(f"NX fault at 0x{addr:x}")
            return self.mailbox, addr - MAILBOX_BASE
        kind = "execute" if execute else ("write" if write else "read")
        raise PermissionError(f"PMP {kind} fault at 0x{addr:x}")

    def read_u(self, addr: int, size: int, execute: bool = False) -> int:
        buf, off = self._mem_region(addr, size, write=False, execute=execute)
        return int.from_bytes(buf[off:off + size], "little")

    def write_u(self, addr: int, size: int, val: int) -> None:
        buf, off = self._mem_region(addr, size, write=True, execute=False)
        buf[off:off + size] = (val & ((1 << (8 * size)) - 1)).to_bytes(size, "little")

    def run(self, code_bytes: bytes, a0: int = 0, a1: int = 0, a2: int = 0,
            append_ret: bool = True, trace: bool = False,
            trace_limit: int = 200) -> ExecResult:
        if len(code_bytes) % 4 != 0:
            return ExecResult(
                ok=False, exit_a0=0, cycles=0, mcause=2, mepc=ARENA_BASE,
                mtval=len(code_bytes), error=f"Code length {len(code_bytes)} not 4-byte aligned",
            )
        payload = bytearray(code_bytes)
        if append_ret and (len(payload) < 4 or int.from_bytes(payload[-4:], "little") != RET_INSN):
            payload.extend(RET_INSN.to_bytes(4, "little"))

        if len(payload) > ARENA_SIZE:
            return ExecResult(ok=False, exit_a0=0, cycles=0, error="Binary exceeds ARENA_SIZE")

        self.arena[:] = b"\x00" * ARENA_SIZE
        self.mailbox[:] = b"\x00" * MAILBOX_SIZE
        self.arena[:len(payload)] = payload

        self.regs = [0] * 32
        self.regs[1] = RET_SENTINEL   # ra
        self.regs[2] = STACK_TOP      # sp
        self.regs[10] = u64(a0)       # a0
        self.regs[11] = u64(a1)       # a1
        self.regs[12] = u64(a2)       # a2
        self.pc = ARENA_BASE
        trace_log: List[Dict[str, Any]] = []
        hist: Dict[str, int] = {}

        for step in range(1, self.max_steps + 1):
            if self.pc == RET_SENTINEL:
                return ExecResult(
                    ok=True, exit_a0=s64(self.regs[10]), cycles=step - 1,
                    regs=list(self.regs), trace=trace_log, opcode_hist=hist,
                )

            cur_pc = self.pc
            try:
                insn = self.read_u(cur_pc, 4, execute=True)
            except PermissionError as exc:
                return ExecResult(
                    ok=False, exit_a0=0, cycles=step, mcause=1,
                    mepc=cur_pc, mtval=cur_pc, error=str(exc),
                    regs=list(self.regs), trace=trace_log, opcode_hist=hist,
                )

            if trace:
                op_name = _OPCODE_NAMES.get(insn & 0x7F, f"0x{insn & 0x7F:02x}")
                hist[op_name] = hist.get(op_name, 0) + 1

            try:
                halted = self._step(insn)
            except ValueError as exc:
                return ExecResult(
                    ok=False, exit_a0=0, cycles=step, mcause=2,
                    mepc=cur_pc, mtval=insn, error=str(exc),
                    regs=list(self.regs), trace=trace_log, opcode_hist=hist,
                )
            except PermissionError as exc:
                return ExecResult(
                    ok=False, exit_a0=0, cycles=step, mcause=5,
                    mepc=cur_pc, mtval=insn, error=str(exc),
                    regs=list(self.regs), trace=trace_log, opcode_hist=hist,
                )

            self.regs[0] = 0
            if trace and len(trace_log) < trace_limit:
                rd = (insn >> 7) & 0x1F
                trace_log.append({
                    "cycle": step,
                    "pc": cur_pc,
                    "insn": insn,
                    "op": _OPCODE_NAMES.get(insn & 0x7F, f"0x{insn & 0x7F:02x}"),
                    "rd": rd,
                    "rd_val": s64(self.regs[rd]),
                    "a0": s64(self.regs[10]),
                    "a1": s64(self.regs[11]),
                    "next_pc": self.pc,
                })
            if halted:
                return ExecResult(
                    ok=True, exit_a0=s64(self.regs[10]), cycles=step,
                    regs=list(self.regs), trace=trace_log, opcode_hist=hist,
                )

        return ExecResult(
            ok=False, exit_a0=0, cycles=self.max_steps, mcause=7,
            mepc=self.pc, mtval=0, error="Watchdog timeout (max_steps exceeded)",
            regs=list(self.regs), trace=trace_log, opcode_hist=hist,
        )

    def _step(self, insn: int) -> bool:
        opcode = insn & 0x7F
        rd = (insn >> 7) & 0x1F
        funct3 = (insn >> 12) & 0x7
        rs1 = (insn >> 15) & 0x1F
        rs2 = (insn >> 20) & 0x1F
        funct7 = (insn >> 25) & 0x7F
        r1 = self.regs[rs1]
        r2 = self.regs[rs2]
        next_pc = u64(self.pc + 4)

        if opcode == 0x37:  # LUI
            self.regs[rd] = u64(sext(insn & 0xFFFFF000, 32))
        elif opcode == 0x17:  # AUIPC
            self.regs[rd] = u64(self.pc + sext(insn & 0xFFFFF000, 32))
        elif opcode == 0x6F:  # JAL
            imm = (
                ((insn >> 31) & 1) << 20
                | ((insn >> 12) & 0xFF) << 12
                | ((insn >> 20) & 1) << 11
                | ((insn >> 21) & 0x3FF) << 1
            )
            self.regs[rd] = next_pc
            self.pc = u64(self.pc + sext(imm, 21))
            return False
        elif opcode == 0x67 and funct3 == 0:  # JALR
            imm = sext(insn >> 20, 12)
            target = u64((r1 + imm) & ~1)
            self.regs[rd] = next_pc
            self.pc = target
            return self.pc == RET_SENTINEL
        elif opcode == 0x63:  # BRANCH
            imm = (
                ((insn >> 31) & 1) << 12
                | ((insn >> 7) & 1) << 11
                | ((insn >> 25) & 0x3F) << 5
                | ((insn >> 8) & 0xF) << 1
            )
            off = sext(imm, 13)
            sr1, sr2 = s64(r1), s64(r2)
            taken = (
                (funct3 == 0 and r1 == r2)
                or (funct3 == 1 and r1 != r2)
                or (funct3 == 4 and sr1 < sr2)
                or (funct3 == 5 and sr1 >= sr2)
                or (funct3 == 6 and r1 < r2)
                or (funct3 == 7 and r1 >= r2)
            )
            if funct3 in (2, 3):
                raise ValueError(f"Illegal branch funct3={funct3}")
            self.pc = u64(self.pc + off) if taken else next_pc
            return False
        elif opcode == 0x03:  # LOAD
            addr = u64(r1 + sext(insn >> 20, 12))
            if funct3 == 0:
                self.regs[rd] = u64(sext(self.read_u(addr, 1), 8))
            elif funct3 == 1:
                self.regs[rd] = u64(sext(self.read_u(addr, 2), 16))
            elif funct3 == 2:
                self.regs[rd] = u64(sext(self.read_u(addr, 4), 32))
            elif funct3 == 3:
                self.regs[rd] = self.read_u(addr, 8)
            elif funct3 == 4:
                self.regs[rd] = self.read_u(addr, 1)
            elif funct3 == 5:
                self.regs[rd] = self.read_u(addr, 2)
            elif funct3 == 6:
                self.regs[rd] = self.read_u(addr, 4)
            else:
                raise ValueError(f"Illegal load funct3={funct3}")
        elif opcode == 0x23:  # STORE
            imm = (((insn >> 25) & 0x7F) << 5) | ((insn >> 7) & 0x1F)
            addr = u64(r1 + sext(imm, 12))
            if funct3 == 0:
                self.write_u(addr, 1, r2)
            elif funct3 == 1:
                self.write_u(addr, 2, r2)
            elif funct3 == 2:
                self.write_u(addr, 4, r2)
            elif funct3 == 3:
                self.write_u(addr, 8, r2)
            else:
                raise ValueError(f"Illegal store funct3={funct3}")
        elif opcode == 0x13:  # OP-IMM
            imm = sext(insn >> 20, 12)
            shamt = (insn >> 20) & 0x3F
            if funct3 == 0:
                self.regs[rd] = u64(r1 + imm)
            elif funct3 == 1 and (insn >> 26) == 0:
                self.regs[rd] = u64(r1 << shamt)
            elif funct3 == 2:
                self.regs[rd] = 1 if s64(r1) < imm else 0
            elif funct3 == 3:
                self.regs[rd] = 1 if r1 < u64(imm) else 0
            elif funct3 == 4:
                self.regs[rd] = u64(r1 ^ imm)
            elif funct3 == 5 and (insn >> 26) == 0:
                self.regs[rd] = u64(r1 >> shamt)
            elif funct3 == 5 and (insn >> 26) == 0x10:
                self.regs[rd] = u64(s64(r1) >> shamt)
            elif funct3 == 6:
                self.regs[rd] = u64(r1 | imm)
            elif funct3 == 7:
                self.regs[rd] = u64(r1 & imm)
            else:
                raise ValueError(f"Illegal OP-IMM funct3={funct3}")
        elif opcode == 0x1B:  # OP-IMM-32
            imm = sext(insn >> 20, 12)
            shamt = (insn >> 20) & 0x1F
            w1 = r1 & MASK32
            if funct3 == 0:
                self.regs[rd] = u64(s32(w1 + imm))
            elif funct3 == 1 and funct7 == 0:
                self.regs[rd] = u64(s32(w1 << shamt))
            elif funct3 == 5 and funct7 == 0:
                self.regs[rd] = u64(s32(w1 >> shamt))
            elif funct3 == 5 and funct7 == 0x20:
                self.regs[rd] = u64(s32(s32(w1) >> shamt))
            else:
                raise ValueError(f"Illegal OP-IMM-32 funct3={funct3} funct7={funct7}")
        elif opcode == 0x33:  # OP
            shamt = r2 & 0x3F
            if funct7 == 0x01:  # RV64M
                sr1, sr2 = s64(r1), s64(r2)
                if funct3 == 0:
                    self.regs[rd] = u64(sr1 * sr2)
                elif funct3 == 1:
                    self.regs[rd] = u64((sr1 * sr2) >> 64)
                elif funct3 == 2:
                    self.regs[rd] = u64((sr1 * r2) >> 64)
                elif funct3 == 3:
                    self.regs[rd] = u64((r1 * r2) >> 64)
                elif funct3 == 4:
                    self.regs[rd] = u64(-1 if r2 == 0 else (-(1 << 63) if sr1 == -(1 << 63) and sr2 == -1 else _trunc_div(sr1, sr2)))
                elif funct3 == 5:
                    self.regs[rd] = MASK64 if r2 == 0 else u64(r1 // r2)
                elif funct3 == 6:
                    if r2 == 0:
                        self.regs[rd] = r1
                    elif sr1 == -(1 << 63) and sr2 == -1:
                        self.regs[rd] = 0
                    else:
                        q = _trunc_div(sr1, sr2)
                        self.regs[rd] = u64(sr1 - q * sr2)
                elif funct3 == 7:
                    self.regs[rd] = r1 if r2 == 0 else u64(r1 % r2)
            elif funct3 == 0 and funct7 == 0:
                self.regs[rd] = u64(r1 + r2)
            elif funct3 == 0 and funct7 == 0x20:
                self.regs[rd] = u64(r1 - r2)
            elif funct3 == 1 and funct7 == 0:
                self.regs[rd] = u64(r1 << shamt)
            elif funct3 == 2 and funct7 == 0:
                self.regs[rd] = 1 if s64(r1) < s64(r2) else 0
            elif funct3 == 3 and funct7 == 0:
                self.regs[rd] = 1 if r1 < r2 else 0
            elif funct3 == 4 and funct7 == 0:
                self.regs[rd] = u64(r1 ^ r2)
            elif funct3 == 5 and funct7 == 0:
                self.regs[rd] = u64(r1 >> shamt)
            elif funct3 == 5 and funct7 == 0x20:
                self.regs[rd] = u64(s64(r1) >> shamt)
            elif funct3 == 6 and funct7 == 0:
                self.regs[rd] = u64(r1 | r2)
            elif funct3 == 7 and funct7 == 0:
                self.regs[rd] = u64(r1 & r2)
            else:
                raise ValueError(f"Illegal OP funct3={funct3} funct7={funct7}")
        elif opcode == 0x3B:  # OP-32
            w1, w2 = r1 & MASK32, r2 & MASK32
            shamt = r2 & 0x1F
            if funct7 == 0x01:
                sw1, sw2 = s32(w1), s32(w2)
                if funct3 == 0:
                    self.regs[rd] = u64(s32(sw1 * sw2))
                elif funct3 == 4:
                    self.regs[rd] = u64(-1 if w2 == 0 else s32(_trunc_div(sw1, sw2)))
                elif funct3 == 5:
                    self.regs[rd] = MASK64 if w2 == 0 else u64(s32(w1 // w2))
                elif funct3 == 6:
                    self.regs[rd] = u64(s32(w1)) if w2 == 0 else u64(s32(sw1 - _trunc_div(sw1, sw2) * sw2))
                elif funct3 == 7:
                    self.regs[rd] = u64(s32(w1)) if w2 == 0 else u64(s32(w1 % w2))
                else:
                    raise ValueError(f"Illegal OP-32 M funct3={funct3}")
            elif funct3 == 0 and funct7 == 0:
                self.regs[rd] = u64(s32(w1 + w2))
            elif funct3 == 0 and funct7 == 0x20:
                self.regs[rd] = u64(s32(w1 - w2))
            elif funct3 == 1 and funct7 == 0:
                self.regs[rd] = u64(s32(w1 << shamt))
            elif funct3 == 5 and funct7 == 0:
                self.regs[rd] = u64(s32(w1 >> shamt))
            elif funct3 == 5 and funct7 == 0x20:
                self.regs[rd] = u64(s32(s32(w1) >> shamt))
            else:
                raise ValueError(f"Illegal OP-32 funct3={funct3} funct7={funct7}")
        elif opcode == 0x0F:  # FENCE / FENCE.I
            pass
        elif opcode == 0x73:  # SYSTEM (ECALL / EBREAK -> halt cleanly in worker mode)
            return True
        else:
            raise ValueError(f"Illegal instruction 0x{insn:08x} (opcode=0x{opcode:02x})")

        self.pc = next_pc
        return False


def run_qemu_rv64(code_bytes: bytes, a0: int = 0, a1: int = 0) -> ExecResult:
    """Execute raw RV64IM bytes under qemu-riscv64 if installed (e.g. on Vast.ai)."""
    qemu = shutil.which("qemu-riscv64")
    gcc = _find_tool(["riscv64-linux-gnu-gcc", "riscv64-unknown-elf-gcc"])
    if not qemu or not gcc:
        raise RuntimeError("qemu-riscv64 and riscv64 gcc are required for qemu backend.")

    payload = bytearray(code_bytes)
    if len(payload) < 4 or int.from_bytes(payload[-4:], "little") != RET_INSN:
        payload.extend(RET_INSN.to_bytes(4, "little"))

    words_c = ", ".join(f"0x{int.from_bytes(payload[i:i+4], 'little'):08x}u"
                        for i in range(0, len(payload), 4))
    harness = f"""
    #include <stdint.h>
    #include <sys/mman.h>
    #include <string.h>
    typedef long (*fn_t)(long, long);
    int main(void) {{
        uint32_t code[] = {{ {words_c} }};
        void *mem = mmap(0, 4096, PROT_READ|PROT_WRITE|PROT_EXEC, MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        memcpy(mem, code, sizeof(code));
        __builtin___clear_cache((char*)mem, (char*)mem + sizeof(code));
        return (int)((fn_t)mem)({a0}L, {a1}L);
    }}
    """
    with tempfile.TemporaryDirectory() as tmp:
        c_path = os.path.join(tmp, "harness.c")
        elf_path = os.path.join(tmp, "harness")
        with open(c_path, "w", encoding="utf-8") as f:
            f.write(harness)
        comp = subprocess.run([gcc, "-static", c_path, "-o", elf_path],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if comp.returncode != 0:
            return ExecResult(ok=False, exit_a0=0, cycles=0, error=comp.stderr.strip(), backend="qemu-riscv64")
        res = subprocess.run([qemu, elf_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=10)
        return ExecResult(ok=True, exit_a0=res.returncode, cycles=-1, backend="qemu-riscv64")


def run_rv64(code_bytes: bytes, a0: int = 0, a1: int = 0, backend: str = "auto",
             max_steps: int = 50_000, trace: bool = False,
             trace_limit: int = 200) -> ExecResult:
    """Execute raw 32-bit RV64IM instruction bytes using the requested backend."""
    if backend == "qemu":
        return run_qemu_rv64(code_bytes, a0=a0, a1=a1)
    emu = RV64Emulator(max_steps=max_steps)
    return emu.run(code_bytes, a0=a0, a1=a1, trace=trace, trace_limit=trace_limit)


def self_test() -> bool:
    """Verify assembler + RV64IM emulator (and qemu-riscv64 if available)."""
    c_add = "long add_mul(long a, long b) { return (a + b) * 3; }"
    raw = compile_c_to_rv64_bin(c_add)
    res = run_rv64(raw, a0=4, a1=5, backend="python")
    assert res.ok and res.exit_a0 == 27, f"add_mul failed: {res}"

    c_sum = "long sum_to(long n) { long s = 0; for (long i = 1; i <= n; i++) s += i; return s; }"
    raw_sum = compile_c_to_rv64_bin(c_sum)
    res_sum = run_rv64(raw_sum, a0=10, backend="python")
    assert res_sum.ok and res_sum.exit_a0 == 55, f"sum_to failed: {res_sum}"

    # Trap test: illegal instruction 0x00000000
    bad = b"\x00\x00\x00\x00"
    res_bad = run_rv64(bad, backend="python")
    assert not res_bad.ok and res_bad.mcause == 2, f"trap test failed: {res_bad}"

    print(f"[python-rv64im] OK (add_mul(4,5)={res.exit_a0} in {res.cycles} cycles, "
          f"sum_to(10)={res_sum.exit_a0} in {res_sum.cycles} cycles, illegal-insn trap mcause={res_bad.mcause})")

    if shutil.which("qemu-riscv64") and _find_tool(["riscv64-linux-gnu-gcc"]):
        qres = run_rv64(raw, a0=4, a1=5, backend="qemu")
        assert qres.ok and qres.exit_a0 == 27, f"qemu test failed: {qres}"
        print(f"[qemu-riscv64]  OK (add_mul(4,5)={qres.exit_a0})")
    else:
        print("[qemu-riscv64]  skipped locally (not installed; enabled on Vast.ai)")
    return True


def main() -> int:
    p = argparse.ArgumentParser(description="RV64IM assembler & emulator for wwebtvmedia")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("test", help="Run emulator self-tests")

    p_run = sub.add_parser("run-hex", help="Execute hex-encoded 32-bit RV64IM words")
    p_run.add_argument("hex_bytes")
    p_run.add_argument("--a0", type=int, default=0)
    p_run.add_argument("--a1", type=int, default=0)
    p_run.add_argument("--backend", choices=["auto", "python", "qemu"], default="auto")
    p_run.add_argument("--disasm", action="store_true")

    args = p.parse_args()
    if args.cmd == "test":
        return 0 if self_test() else 1
    raw = bytes.fromhex(args.hex_bytes.strip())
    if args.disasm:
        print(disassemble_rv64(raw))
    res = run_rv64(raw, a0=args.a0, a1=args.a1, backend=args.backend)
    print(res)
    return 0 if res.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
