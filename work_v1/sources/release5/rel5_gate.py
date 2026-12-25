#!/usr/bin/env python3
"""DeepSeek long gate of a staged release5 folder, on cards 0 to 3, or on 4 to 7 through speed4-orch/laneb/lane_b.py.

  rel5_gate.py <new work dir> --model ds5a --counts 8 [--after a_c8] [--preflight]
  rel5_gate.py <new work dir> --model ds5a --soak [--after a_c8] [--preflight]
  rel5_gate.py <new work dir> --model ds5a --speed --arm release,without:mme24 [--preflight]
  rel5_gate.py <new work dir> --model ds5a --arm control --counts 1,2 [--preflight]

--arm control is live ds4a (the reference for 2 chats, and at 1 chat its first case only: 1 chat texts are compared on
the first case after a fresh boot); 1, 3, 4 and 8 chats are judged against ds4a's own gate (longconc/session/core14b,
same case ids at 3). --speed boots each arm once in one session and runs rel5_curve on it (owner 12-23, PLAN.md 3a):
1, 2, 4, 8, 12, 16 and 24 chats at 4K 3 rounds and at 28K and 55K (speed, first word, known answers), chat 25 waiting
in line, and chat memory overflowing to host memory.

The arm is the staged folder's rc.env laid over every live setting (dsattn_live.full_env; live is read through the
harness, so lane b's module and layout keys hold) plus the folder's ARGS.json server flags; nothing else. The counts run through longconc/run_conc.py, its cand arm WITHOUT its 48 row override
(the release's own value counts), all 36 cases at 1, 4, 8, 12, 16 and 24 chats, 15 at 2 and 3 (case_plan); --soak runs soak/run_soak_core13.py (spill soak past 20,000) on the same arm.
--after <run>: boots only after runs/<model>/<run>/conc_cand_n8.json passed in full (CORE_RULES 13: 8 chats first; only an
order, every count of GATE_COUNTS is still judged, coordinator 12-24).
The staged folder's SHA256SUMS and the pinned harness files are checked before anything starts. Before each count and
the soak (20 s) and over its middle, rel5_guard sums builds, tests and other workers on this card set's cores (the live
container's cpuset on cards 0 to 3, 48-67,120-139 on 4 to 7); above 50 percent of a core in total the part is DISTURBED
in <work>/guard.txt and report.txt; kernel threads and the desktop are notes only.
"""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess
import sys
import time

ROOT = pathlib.Path("/mnt/data2/Deletable Test")
LANE = ROOT / "speed4-core/release5"
PINNED = {ROOT / "speed4-core/longconc/run_conc.py": "ddc998bc5c467881",
          ROOT / "speed4-orch/ds_ablation_v5.py": "1a9b2edbee9beba2",
          ROOT / "speed4-core/dsattn/dsattn_live.py": "2910888353f800b6",
          ROOT / "speed4-core/soak/run_soak_core13.py": "082e637452c71138",
          ROOT / "speed4-q4long/gate160/run_gate.py": "d36a664a8a6c6c2b"}
sys.path[:0] = [str(LANE), str(ROOT / "speed4-core/longconc"), str(ROOT / "speed4-core/dsattn"),
                str(ROOT / "speed4-core/soak")]
import rel5  # noqa: E402
import rel5_curve  # noqa: E402
import rel5_guard  # noqa: E402
import run_conc  # noqa: E402  (imports run_gate and the harness ds_ablation_v5, lane b's copy when lane_b.py runs it)
import dsattn_live as lv  # noqa: E402
import run_soak_core13 as soak  # noqa: E402

SOURCE = "rel5"
AFTER_WAIT_S = 3 * 3600
GATE_COUNTS = (1, 2, 4, 8, 12, 16, 24)  # the fixed rule (owner 12-23, PLAN.md 3a): no release verdict without all seven
FULL_COUNTS = (1, 4, 8, 12, 16, 24)  # all 36 cases (coordinator 12-23 2:4x PM ET; 12 and 24 owner 12-23)
SHARES = {2: (2, 3, 5), 3: (3, 4, 5)}  # 15 cases each; 3 takes ds4a's gate share (core14b), so ds4a is its reference
EIGHT_SHARE = (8, -8, -16)  # three disjoint shares (the other two unused): 8 chats run one, 12 of the 36
SPEED_CONTEXT, SPEED_ROUNDS = 4000, 3
FIRST_TOKEN_CONTEXTS = (28000, 55000)
GIB = 1 << 30
HOST_FLOOR = 60 * GIB  # coordinator 12-23: room for a second engram copy plus 60 GiB before a part boots
ROOM_WAIT_S = 15 * 60
sys.path.insert(0, "/mnt/data2/Deletable Test/speed4-orch")
import host_room  # noqa: E402
ENGRAM_TABLE = pathlib.Path("/mnt/data1/banz-packs/deepseek_v4_1_flash_1214_engram/engram_host_table.bin")
PACKING_MARK = "fastpack.py"  # the weight packing job; the speed part does not run beside it
SAID: list[str] = []  # every harness line of this session (arm_code)
CURVE_CLIENT = LANE / "rel5_curve.py"  # the chat curve, chat 25 in line, overflow to host memory
CURVE_TIMEOUT_S = {"curve": 1800, "queue": 900, "spill": 3600}
EARLY_DIR = LANE / "early_fill"  # its conc_run.py starts rel5_conc (--early-fillers)


def case_plan(cases: list, counts: list, control: bool = False, eight_share: bool = False) -> dict:
    """Case ids a count: every case at 1, 4, 8, 12, 16 and 24 chats, conc_plan's shares at 2 and 3; any other count refused.
    The control arm runs only the first case at 1 chat (the text reference after a fresh boot). eight_share: 8 chats
    take one third of the cases, every kind and length (ds5b's gate, 12 at 8 chats, coordinator 12-23)."""
    plan = {}
    for n in counts:
        if n not in FULL_COUNTS and n not in SHARES:
            raise run_conc.gate.GateError(f"{n} chats is not in the release gate (1, 2, 3, 4, 8, 12, 16, 24)")
        if n in SHARES or (n == 8 and eight_share):
            share = SHARES.get(n, EIGHT_SHARE)
            plan[n] = [c.case_id for c in run_conc.conc_plan.split_groups(cases, share).groups[n]]
        else:
            plan[n] = [cases[0].case_id] if control and n == 1 else None
    return plan


def arm_source(model: str, arm: str) -> tuple[pathlib.Path, str]:
    """The staged folder an arm reads and its form there: staged:<other> is the other release's folder as released."""
    if arm.startswith("staged:"):
        return LANE / "staged" / arm.removeprefix("staged:"), "release"
    return LANE / "staged" / model, arm


def check_pins() -> None:
    for path, want in PINNED.items():
        got = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
        if got != want:
            raise run_conc.gate.GateError(f"{path} changed ({got}, pinned {want}): read it before running")


def staged_arm(model: str, arm: str) -> dict:
    """The arm: every live setting, then (release) the staged rc.env and the folder's server flags, or (without:<part>)
    the same rc.env with that part's block deleted, or (staged:<other>) another staged release as it is; control is
    live alone."""
    live = lv.live_env(lv.live_spec(run_conc.harness))
    if arm == "control":
        return {"env": lv.full_env(live, {}), "args": {}}
    staged, arm = arm_source(model, arm)
    subprocess.run(["sha256sum", "--quiet", "-c", "SHA256SUMS"], cwd=staged, check=True, stdin=subprocess.DEVNULL)
    text = (staged / "rc.env").read_text(encoding="utf-8")
    if arm.startswith("without:"):
        text = rel5.drop_part(text, arm.removeprefix("without:"))
    elif arm != "release":
        raise ValueError(f"--arm is release, control or without:<part>, not {arm}")
    args_file = staged / "ARGS.json"
    args = json.loads(args_file.read_text(encoding="utf-8")) if args_file.is_file() else {}
    return {"env": lv.full_env(live, rel5.read_env(text)), "args": args}


def record_span(work: pathlib.Path, tag: str, name: str, call, settle_s: float = 0.0) -> None:
    """Runs one speed case and records its stretch of the arm's runner log (bytes before and after; the wrapper tees
    the runner's stderr into it live) in <tag>_spans.json, so a latched warning is tied to its own case."""
    log, spans_file = work / f"runner_{tag}.log", work / f"{tag}_spans.json"
    start = log.stat().st_size if log.is_file() else 0
    call()
    time.sleep(settle_s)  # the last lines of the case through tee
    spans = json.loads(spans_file.read_text(encoding="utf-8")) if spans_file.is_file() else {}
    spans[name] = [start, log.stat().st_size if log.is_file() else 0]
    spans_file.write_text(json.dumps(spans, indent=1), encoding="utf-8")


def speed_case(work: pathlib.Path, tag: str, out: pathlib.Path, context: int, mode: str = "curve") -> dict:
    """One rel5_curve run (curve, queue or spill) against the arm, its stretch of the runner log recorded."""
    url = f"http://127.0.0.1:{run_conc.harness.ARM_PORT}"
    record_span(work, tag, out.name, lambda: subprocess.run(
        [sys.executable, "-I", str(CURVE_CLIENT), mode, url, str(out), str(context), "400"], check=True,
        timeout=CURVE_TIMEOUT_S[mode], stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL), settle_s=1.0)
    return json.loads(out.read_text(encoding="utf-8"))


def speed_bench(work: pathlib.Path, tag: str) -> None:
    """In place of the harness's speed tests: the chat curve (1 to 24 chats at 4K) a few rounds, then at each first
    token context, chat 25 in line and the host memory overflow (rel5_prep curve_gate_faults judges them)."""
    docs = []
    for n in range(1, SPEED_ROUNDS + 1):
        docs.append(speed_case(work, tag, work / f"{tag}_{SPEED_CONTEXT}_r{n}.json", SPEED_CONTEXT))
    for chats in (8, 24):
        run_conc.harness.say(f"{tag}: {chats} chats at {SPEED_CONTEXT} tokens {rel5.chat_tps(docs, chats)} tok/s (median of {n})")
    for context in FIRST_TOKEN_CONTEXTS:  # the cold read of a fresh prefix: first token past 16K (fast index search)
        cold = speed_case(work, tag, work / f"{tag}_{context}_first.json", context)["cold"]
        run_conc.harness.say(f"{tag}: first token at {cold['prompt_tokens']} tokens {cold['read_s']} s")
    queue = speed_case(work, tag, work / f"{tag}_queue25.json", SPEED_CONTEXT, "queue")
    run_conc.harness.say(f"{tag}: 25 chats, {queue.get('waited')} waited in line, {queue.get('right')} right")
    spill = speed_case(work, tag, work / f"{tag}_spill.json", rel5_curve.SPILL_CONTEXT, "spill")
    run_conc.harness.say(f"{tag}: host overflow, first chat back right: {spill.get('back', {}).get('right')}")


def arm_code(code: int, said: list[str]) -> int:
    """The session's exit: an "ARM FAILED" line (the arm never served) is a fault even when the harness returned 0."""
    return 3 if code == 0 and any("ARM FAILED" in line for line in said) else code


def room_faults(available: int, table: int, packing: list[str], speed: bool) -> list[str]:
    """Host room for a second engram copy plus HOST_FLOOR; the speed part also wants no packing job on the host."""
    want = table + HOST_FLOOR
    faults = [] if available >= want else [
        f"host MemAvailable {available / GIB:.1f} GiB, want {want / GIB:.1f} (a second engram copy of "
        f"{table / GIB:.1f} plus {HOST_FLOOR / GIB:.0f})"]
    return faults + ([f"a packing job runs: {job}" for job in packing] if speed else [])


def host_state() -> tuple[int, int, list[str]]:
    """MemAvailable, the engram table bytes nobody has pinned yet and the packing jobs of the host now."""
    meminfo = pathlib.Path("/proc/meminfo").read_text(encoding="utf-8")
    available = int(next(line.split()[1] for line in meminfo.splitlines() if line.startswith("MemAvailable:"))) * 1024
    ps = subprocess.run(["ps", "-eo", "pid,args"], capture_output=True, text=True, check=True, stdin=subprocess.DEVNULL)
    packing = [line.strip()[:120] for line in ps.stdout.splitlines() if PACKING_MARK in line]
    return available, host_room.unpinned_now(ENGRAM_TABLE), packing


def wait_for_room(speed: bool) -> None:
    """Up to ROOM_WAIT_S for host room (and, for speed, no packing job); else the part is skipped (GateError)."""
    end = time.monotonic() + ROOM_WAIT_S
    while True:
        faults = room_faults(*host_state(), speed=speed)
        if not faults:
            return
        if time.monotonic() > end:
            raise run_conc.gate.GateError(f"skipped after {ROOM_WAIT_S // 60} min: {'; '.join(faults)}")
        time.sleep(15)


def speed_tag(arm: str) -> str:
    return "speed_" + arm.replace("without:", "no").replace("staged:", "")


def run_speed(work: pathlib.Path, arms: dict, preflight: bool) -> int:
    """One boot a arm, back to back in one session, speed_bench on each (the soak's pattern: the harness boots, benches,
    stops the arm; live comes back once at the end)."""
    work.mkdir(parents=True, exist_ok=True)
    (work / "extra_arms.json").write_text(json.dumps(arms, indent=1), encoding="utf-8")
    if preflight:
        print(f"PREFLIGHT OK: speed arm written ({CURVE_CLIENT.name} present: {CURVE_CLIENT.is_file()}), nothing was started")
        return 0
    run_conc.run_gate.check_start()
    cores = rel5_guard.parse_cores(lv.live_spec(run_conc.harness)["HostConfig"]["CpusetCpus"])
    run_conc.harness.bench = lambda w, tag: guarded(work, cores, tag, speed_bench, w, tag)
    sys.argv = [sys.argv[0], str(work), *arms]
    run_conc.harness.main()
    return 0 if all(list(work.glob(f"{tag}_*_r*.json")) for tag in arms) else 1


def write_source(work: pathlib.Path, arm: dict) -> None:
    """The arm as run_conc's and the soak's source arm: their extra_arms.json is read from run_gate.ORCH."""
    folder = work.parent / f"{work.name}_arm"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "extra_arms.json").write_text(json.dumps({SOURCE: arm}, indent=1), encoding="utf-8")
    run_conc.run_gate.ORCH = folder


def wait_for_eight(model: str, run: str) -> None:
    """Returns once the 8 chat count of `run` passed in full; ends the session (nothing booted) on a fail or no result."""
    work = LANE / "runs" / model / run
    end = time.monotonic() + AFTER_WAIT_S
    while time.monotonic() < end:
        doc = work / "conc_cand_n8.json"
        if doc.is_file():
            faults = rel5.count_faults({8: json.loads(doc.read_text(encoding="utf-8"))}, {8: 36})
            if faults:
                raise run_conc.gate.GateError(f"{run}: {faults[0]}; this count is not run")
            run_conc.harness.say(f"{run}: 8 chats passed 36 of 36, starting")
            return
        if (work / "report.txt").is_file():
            raise run_conc.gate.GateError(f"{run} ended without an 8 chat result; this count is not run")
        time.sleep(30)
    raise run_conc.gate.GateError(f"{run}: no 8 chat result after {AFTER_WAIT_S} s; this count is not run")


def arm_pids() -> set[int]:
    """Host pids of the test container (its own runner and server load the test cores by design) and of this process."""
    return rel5_guard.container_pids(run_conc.harness.ARM_NAME) | {os.getpid()}


def note_guard(work: pathlib.Path, text: str) -> None:
    with (work / "guard.txt").open("a", encoding="utf-8") as out:
        out.write(text + "\n")
    run_conc.harness.say(f"guard {text}")


def guarded(work: pathlib.Path, cores: set, part: str, call, *args, **kwargs):
    """Runs one part of the session between its guard lines (rel5_guard: 20 s before it, the window over its middle)."""
    note_guard(work, rel5_guard.check(f"{part} before", cores, arm_pids()))
    watch = rel5_guard.Watch(cores, arm_pids)
    try:
        return call(*args, **kwargs)
    finally:
        note_guard(work, watch.middle_line(f"{part} middle"))


def install_guard(work: pathlib.Path) -> None:
    """Every count (run_conc.one_run) and the soak load (soak.bench) start behind the core guard of this card set."""
    cores = rel5_guard.parse_cores(lv.live_spec(run_conc.harness)["HostConfig"]["CpusetCpus"])
    one_run, bench = run_conc.one_run, soak.bench
    run_conc.one_run = lambda w, tag, chats, *a, **k: guarded(work, cores, f"{chats} chats", one_run, w, tag, chats,
                                                              *a, **k)
    soak.bench = lambda w, tag: guarded(work, cores, "soak", bench, w, tag)


def install_early_fillers() -> None:
    """Each count runs rel5_conc's client (long fillers, the next case after its filler writes): run_conc.one_run starts
    <HERE>/conc_run.py, so HERE points at early_fill/ for that call only."""
    one_run, here = run_conc.one_run, run_conc.HERE

    def early(*args, **kwargs):
        run_conc.HERE = EARLY_DIR
        try:
            return one_run(*args, **kwargs)
        finally:
            run_conc.HERE = here
    run_conc.one_run = early


def add_guard_to_report(work: pathlib.Path) -> None:
    guard = work / "guard.txt"
    if guard.is_file():
        with (work / "report.txt").open("a", encoding="utf-8") as out:
            out.write("\nCore guard (builds, tests, other workers above 50 percent of a test core in total, 20 s "
                      "before each part and over its middle; kernel threads and desktop are notes):\n")
            out.write(guard.read_text(encoding="utf-8"))


def drive(args: argparse.Namespace) -> int:
    check_pins()
    work = args.work.resolve()
    names = args.arm.split(",")
    if len(names) > 1 and not args.speed:
        raise ValueError("several arms only with --speed")
    arms = {speed_tag(n): staged_arm(args.model, n) for n in names}
    if names != ["control"]:  # the gate part records the staged folder it runs on (publish and go compare it)
        work.mkdir(parents=True, exist_ok=True)
        (work / "staged_digest.txt").write_text(rel5.folder_digest(LANE / "staged" / args.model) + "\n", encoding="utf-8")
    write_source(work, next(iter(arms.values())))
    if args.after and not args.preflight:
        wait_for_eight(args.model, args.after)
    lv.wrap_harness(run_conc.harness)
    keep_said()
    if args.preflight:
        wait_for_room(args.speed)
    if args.early_fillers:
        install_early_fillers()
    install_guard(work)
    flag = ["--preflight"] if args.preflight else []
    if args.speed:
        code = run_speed(work, arms, args.preflight)
    elif args.soak:
        soak.SOURCE = SOURCE
        code = soak.main([str(work), *flag])
    else:
        run_conc.arm_spec = lambda tag, source: (source, {}, ())
        run_conc.case_plan = lambda cases, counts: case_plan(cases, counts, args.arm == "control", args.eight_share)
        code = run_conc.main([str(work), "--source", SOURCE, "--arms", "cand", "--counts", args.counts, *flag])
    add_guard_to_report(work)
    return arm_code(code, SAID)


def keep_said() -> None:
    """Every harness line is kept for arm_code (the harness calls its module's say, so the module attribute counts)."""
    say = run_conc.harness.say

    def said(text) -> None:
        SAID.append(str(text))
        say(text)
    run_conc.harness.say = said


def main(argv: list) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("work", type=pathlib.Path)
    parser.add_argument("--model", required=True, choices=("ds5a", "ds5a16", "ds5b"))
    parser.add_argument("--eight-share", action="store_true", help="8 chats run 12 of the 36 cases (ds5b gate)")
    parser.add_argument("--counts", default="8")
    parser.add_argument("--soak", action="store_true")
    parser.add_argument("--speed", action="store_true", help="rel5_curve: 1 to 24 chats at 4K 3 rounds, 28K, 55K, chat 25, host overflow; one boot")
    parser.add_argument("--arm", default="release", help="release, control (live ds4a) or without:<part>; with --speed a comma list")
    parser.add_argument("--after", help="run name under runs/<model>/ whose 8 chat count must pass first")
    parser.add_argument("--early-fillers", action="store_true",
                        help="counts with rel5_conc's client: the overlap held by design (the 2 chat rerun)")
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args(argv)
    try:
        return drive(args)
    except (run_conc.gate.GateError, OSError, KeyError, ValueError, RuntimeError, subprocess.CalledProcessError) as err:
        print(f"FAIL rel5 gate: {type(err).__name__}: {err}")
        return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
