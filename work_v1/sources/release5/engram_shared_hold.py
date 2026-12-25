"""ds5b's DeepSeek engram holder (ENGRAM_TOOL in ds5b's rc.env): `hold` counts against the floor only the table pages
that are not yet locked by another holder (coordinator 12-23: a second holder of the same table was refused at 45.3 GiB
against the floor of 50 although every page was already pinned and so not in MemAvailable).

python3 -I engram_shared_hold.py hold TABLE [--threads N] [--once] [--floor-gib G]
    Before the lock: maps TABLE, fills the page table entries of the pages already in RAM (MADV_POPULATE_READ on the
    resident runs, no disk read) and reads /proc/self/pagemap. A present file page that is not mapped by this process
    alone is mapped by another one too: those pages count as locked by another holder when host Mlocked covers them,
    and only the rest of the table counts against the floor. When it cannot be told (pagemap or populate unavailable,
    more than MAX_RUNS resident runs, more mapped elsewhere than host Mlocked) the whole table counts, today's check.
    Then the shared tool's hold, unchanged. Pages only in the page cache are in MemAvailable and count in full.
python3 -I engram_shared_hold.py probe TABLE
    prints "locked_elsewhere BYTES SIZE" ("unknown" when it cannot be told); for proof runs.
stage and drop: the shared engram_resident.py unchanged (BANZ_ENGRAM_BASE_TOOL, default the deploy copy).
"""
from __future__ import annotations

import ctypes
import importlib.util
import os
import sys
import types

BASE_TOOL = "/mnt/fastmodels/banz-f1/tools/dsv41_serve/engram_resident.py"
PAGE = os.sysconf("SC_PAGE_SIZE")
MADV_POPULATE_READ = 22
MAX_RUNS = 65536
PAGEMAP_CHUNK = 1 << 20  # pagemap entries a read (8 MiB)
LOW_BIT = bytes(b & 1 for b in range(256))  # mincore: bit 0 resident, the rest reserved
# pagemap entry top byte: bit 63 present (0x80), 61 file page (0x20), 56 mapped by this process alone (0x01)
SHARED_TOP = bytes(1 if b & 0xA1 == 0xA0 else 0 for b in range(256))
PRESENT_TOP = bytes(1 if b & 0x80 else 0 for b in range(256))


def load_base() -> types.ModuleType:
    path = os.environ.get("BANZ_ENGRAM_BASE_TOOL", BASE_TOOL)
    spec = importlib.util.spec_from_file_location("engram_resident", path)
    if spec is None or spec.loader is None:
        raise SystemExit("REFUSED: no engram tool at %s (set BANZ_ENGRAM_BASE_TOOL)" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ER = load_base()


def shared_pages(top: bytes) -> int:
    """Pagemap top bytes of present file pages that another process maps too."""
    return top.translate(SHARED_TOP).count(1)


def resident_runs(vec: bytes) -> list[tuple[int, int]] | None:
    """[start, end) page runs of a 0/1 residency vector; None past MAX_RUNS (too fragmented to fill quickly)."""
    runs: list[tuple[int, int]] = []
    pos = vec.find(1)
    while pos >= 0:
        end = vec.find(0, pos)
        end = len(vec) if end < 0 else end
        runs.append((pos, end))
        if len(runs) > MAX_RUNS:
            return None
        pos = vec.find(1, end)
    return runs


def pagemap_shared(base: int, npages: int) -> int | None:
    """Pages of [base, base + npages pages) present and mapped elsewhere too; None when pagemap shows nothing present."""
    first, shared, present = base // PAGE, 0, 0
    fd = os.open("/proc/self/pagemap", os.O_RDONLY)
    try:
        for off in range(0, npages, PAGEMAP_CHUNK):
            n = min(PAGEMAP_CHUNK, npages - off)
            raw = os.pread(fd, n * 8, (first + off) * 8)
            if len(raw) != n * 8:
                return None
            shared += shared_pages(raw[7::8])
            present += raw[7::8].translate(PRESENT_TOP).count(1)
    finally:
        os.close(fd)
    return shared if present else None


def mapped_shared(libc: ctypes.CDLL, base: int, size: int) -> int | None:
    """Resident pages of the mapping that another process maps too; None when it cannot be told."""
    npages = (size + PAGE - 1) // PAGE
    vec = (ctypes.c_ubyte * npages)()
    if libc.mincore(base, size, vec) != 0:
        return None
    runs = resident_runs(bytes(vec).translate(LOW_BIT))
    if runs is None:
        return None
    for start, end in runs:
        if libc.madvise(base + start * PAGE, (end - start) * PAGE, MADV_POPULATE_READ) != 0:
            return None
    return pagemap_shared(base, npages) if runs else 0


def locked_elsewhere(path: str, size: int) -> int | None:
    """Bytes of the table in RAM and mapped by another process (a holder); None when it cannot be told."""
    libc = ER.load_libc()
    libc.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p]
    libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    base = ER.map_file(libc, path, size)
    try:
        pages = mapped_shared(libc, base, size)
    finally:
        libc.munmap(base, size)
    return None if pages is None else min(pages * PAGE, size)


def mlocked_bytes(path: str = "/proc/meminfo") -> int:
    with open(path) as f:
        for line in f:
            if line.startswith("Mlocked:"):
                return int(line.split()[1]) * 1024
    raise ER.Refused("no Mlocked line in %s" % path)


def check(path: str, floor: int, available: int, mlocked: int) -> None:
    """Refuses (ER.Refused) when locking `path` would leave less than `floor` of MemAvailable, counting only the pages
    not yet locked by another holder (all of them when that cannot be told)."""
    if not os.path.isfile(path) or os.path.getsize(path) == 0:
        raise ER.Refused("table %s is missing or empty" % path)
    size = os.path.getsize(path)
    seen = locked_elsewhere(path, size)
    told = seen is not None and seen <= mlocked
    held = seen if told else 0
    ER.log("%s; counting %.1f of %.1f GiB against the floor" % (
        "%.1f GiB of the table already locked by another holder" % (held / ER.GIB) if told
        else "pages held by another holder cannot be told (strict check)", (size - held) / ER.GIB, size / ER.GIB))
    ER.check_room(size - held, available, floor, size)


def hold(path: str, threads: int, once: bool, floor: int | None) -> int:
    if floor is not None:
        check(path, floor, ER.mem_available(), mlocked_bytes())
    return ER.hold(path, threads=threads, once=once)


def main(argv: list[str]) -> int:
    try:
        if argv[:1] == ["probe"] and len(argv) == 2:
            size = os.path.getsize(argv[1])
            seen = locked_elsewhere(argv[1], size)
            print("locked_elsewhere %s %d" % ("unknown" if seen is None else seen, size))
            return 0
        if argv[:1] != ["hold"]:
            return ER.main(argv)
        a = ER.parse(argv)
        return hold(a.table, a.threads, a.once, None if a.floor_gib is None else int(a.floor_gib * ER.GIB))
    except (ER.Refused, OSError) as exc:
        sys.stderr.write("REFUSED: engram resident %s: %s\n" % (argv[0] if argv else "", exc))
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
