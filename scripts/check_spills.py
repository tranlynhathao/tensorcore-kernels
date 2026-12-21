"""Fails when a kernel spills registers, unless it is listed below with a byte budget.

    python3 scripts/check_spills.py build.log

The log is a build with -DTCK_PTXAS_VERBOSE=ON. Every kernel must use no local memory, except the
ones in ALLOWED, whose spills were measured and found to pay off; a listed kernel that spills more
than its budget fails too.
"""

import re
import sys

# Mangled-name fragment -> largest spill (stores or loads, bytes) accepted.
ALLOWED = {
    # Attention, head_dim 64, 128 rows per block, limited to 128 registers so that two blocks share
    # an SM. ptxas keeps a few loop invariants in local memory (about three local loads per warp
    # and key tile); the kernel still takes 12% less time than with one block per SM
    # (docs/attention.md).
    "AttnConfigILi64ELi128ELi64ELi8ELi1ELi2EE": 96,
}

FUNC = re.compile(r"Function properties for (\S+)")
SPILL = re.compile(r"(\d+) bytes spill stores, (\d+) bytes spill loads")


def main(path: str) -> int:
    failures, accepted, kernels = [], [], 0
    name = None
    with open(path, encoding="utf-8", errors="replace") as log:
        for line in log:
            m = FUNC.search(line)
            if m:
                name = m.group(1)
                continue
            m = SPILL.search(line)
            if not m or name is None:
                continue
            kernels += 1
            worst = max(int(m.group(1)), int(m.group(2)))
            if worst > 0:
                budget = next((b for key, b in ALLOWED.items() if key in name), None)
                entry = f"{worst:4d} bytes  {name}"
                (accepted if budget is not None and worst <= budget else failures).append(entry)
            name = None
    if kernels == 0:
        print("no ptxas function properties found: build with -DTCK_PTXAS_VERBOSE=ON")
        return 1
    for entry in accepted:
        print("spill within budget:", entry)
    for entry in failures:
        print("SPILL:", entry)
    print(f"{kernels} kernels, {len(accepted)} with accepted spills, {len(failures)} failing")
    return 1 if failures else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1]))
