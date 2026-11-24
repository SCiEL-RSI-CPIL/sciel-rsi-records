"""Family registration data for superoptimising the Hacker's Delight kernels."""
from pathlib import Path

SEED = Path(__file__).with_name("software_seed_superopt.py").read_text(encoding="utf-8")

CONTRACT = (
    "optimize(problem) -> list of instructions. problem = {'name': str, 'description': str, 'inputs': [names], "
    "'reference': [[dest, op, arg, ...], ...], 'operations': {op: arity}, 'max_instructions': 64}. An instruction "
    "[dest, op, args...] defines a new name; arguments are input names, earlier destinations or integer constants in "
    "[-2^31, 2^32 - 1] (taken modulo 2^32); the value of the last instruction is the result. All values are 32-bit "
    "words: add, sub, mul, and, or, xor, not, neg wrap modulo 2^32; shl, lshr and ashr take the full word as shift "
    "amount (32 or more gives 0, or the sign fill for ashr); udiv, urem, sdiv and srem follow SMT-LIB (x udiv 0 = "
    "2^32 - 1, x urem 0 = x, x sdiv 0 = 1 for negative x and 2^32 - 1 otherwise, x srem 0 = x); eq, ne, ult, ule, "
    "ugt, uge, slt, sle, sgt, sge give 1 or 0; select(c, a, b) gives a if c != 0 else b. Score: total number of "
    "instructions over the 25 kernels, minimised; a kernel's program counts only if it agrees with the reference on "
    "300 test inputs and Z3 proves it equal to the reference for every input within a fixed resource limit, otherwise "
    "the reference's length counts. A structurally invalid program (unknown operation, wrong arity, undefined or "
    "reused name, more than 64 instructions) makes the evaluation invalid. optimize() is called once per kernel, all "
    "kernels in one sandboxed subprocess (no files, network or subprocesses; 120 s CPU in total, 2 GB); it should be "
    "deterministic (seed any randomness, do not read clocks)."
)

FAMILIES = [
    dict(name="science_software_superoptimization", module="software_superopt", direction="minimize", contract=CONTRACT,
         body=("score, details = software_superopt.superopt_score(module, cpu_seconds=P['cpu_seconds'])\n"
               "return runtime.success(score, 'minimize', **details)"),
         seed=SEED, requires=("py:z3",), timeout=420, protocol="recreated_verified",
         notes=("Reference kernels are STOKE's examples/hacker/p01-p25/fxn.cc (Apache-2.0, commit 98d8a0f0) parsed into "
                "a 32-bit IR; p12, p13, p20 and p24 are corrected to the Hacker's Delight functions named by Gulwani et "
                "al. (2011). The IR references agree with the clang-compiled (corrected) C files on 100,000 inputs and "
                "with independent Python specifications of the 25 functions; the interpreter agrees with Z3's "
                "bit-vector semantics for every operation; hence recreated_verified. The instruction set and unit costs "
                "are this dataset's choice (STOKE optimises x86-64 code for latency and Brahma synthesises from given "
                "components), so published program sizes are not directly comparable.")),
]
