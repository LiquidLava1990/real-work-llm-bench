#!/usr/bin/env python3
"""The release gate's chat curve (owner rulings 12-23, PLAN.md section 3a): every TP4 EP4 release is judged at 1, 2, 4, 8,
12, 16 and 24 chats for speed, first word and known answers, plus chat 25 waiting in line without a failure and chat
memory overflowing to host memory. Synthetic prompts (speed_client's questions, each with a known answer).

  rel5_curve.py curve <base_url> <out.json> <context> <max_tokens>   cold read, then each count of COUNTS at once
  rel5_curve.py queue <base_url> <out.json> <context> <max_tokens>   PLACES + 1 chats at once: one must wait in line
  rel5_curve.py spill <base_url> <out.json> <context> <max_tokens>   SPILL_CHATS distinct prefixes of <context> tokens
                                                                      one after another (past the core pool), then
                                                                      the first chat again; host_kv_offload of /health
Writes the record and exits 0 when it ran (judged later: curve_faults, queue_faults, spill_faults); 2 on bad use.
Per count: total tok/s, tok/s while every chat writes, the slowest chat, first word of the first, middle and last chat,
known answers right; the 1 chat text is kept for word by word comparison.
"""
from __future__ import annotations

import concurrent.futures
import json
import re
import statistics
import sys
import time
import urllib.request

sys.path.insert(0, "/mnt/data2/Deletable Test/speed4-q4eight")
import speed_client as sc  # noqa: E402  (sets KEEP_TEXT; its questions, timings_client, curve_client, bench_fair)

COUNTS = (1, 2, 4, 8, 12, 16, 24)
PLACES = 24
CORE_POOL_TOKENS = 1_638_400
SPILL_CHATS, SPILL_CONTEXT = 24, 72_000
KV_TOKENS = "262144"
TAIL = 400  # the answer is in the text's end
KNOWN = tuple(re.compile(p, re.S | re.I) for p in (
    r"\b40\s*(?:\\text\{\s*)?min",                     # tank: 840 / (35 - 14)
    r"\(\s*21\s*,\s*3\s*\)",                            # (x - 3)(y - 2) = 18
    r"\b11\s*:\s*45\b",                                 # 35 km head start at 21 km/h after 10:05
    r"\b126\b",                                         # C(9, 4)
    r"x\s*=\s*0\b.*x\s*=\s*2\b|x\s*=\s*2\b.*x\s*=\s*0\b",  # 3^x = 1 or 9
    r"no (?:net )?change|unchanged|\b0\s*(?:%|percent)|same",  # 1.25 * 0.8 = 1
    r"55\D+57\D+59",                                    # 171 / 3 = 57
    r"\b12\b.*\b17\b|\b17\b.*\b12\b"))                  # x + y = 29, x y = 204
stream = sc.tc.stream


def prompt(prefix: str, n: int, k: int) -> str:
    return f"{prefix}\nChat {k + 1} of {n}. {sc.QUESTIONS[k % len(sc.QUESTIONS)]}"


def right(text: str, k: int) -> bool:
    return bool(KNOWN[k % len(KNOWN)].search(text[-TAIL:]))


def run_chats(base: str, model: str, prompts: list[str], max_tokens: int) -> list[dict]:
    t0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(len(prompts)) as pool:
        return list(pool.map(lambda p: stream(base, model, p, max_tokens, t0), prompts))


def summary(chats: list[dict], ks: list[int]) -> dict:
    """One count's numbers; "error" when a chat wrote nothing."""
    out: dict = {"chats": len(chats)}
    if any(not c["event_s"] for c in chats):
        return out | {"error": "a chat wrote nothing"}
    firsts = sorted(c["first_s"] for c in chats)
    per_chat = [c["tokens"] / max(1e-6, c["end_s"] - c["first_s"]) for c in chats]
    tokens = sum(c["tokens"] for c in chats)
    texts = ["".join(c.get("pieces", [])) for c in chats]
    out |= {"tokens": tokens, "total_tps": round(tokens / max(1e-6, max(c["end_s"] for c in chats) - firsts[0]), 1),
            "slowest_chat_tps": round(min(per_chat), 1), "chat_tps_mean": round(statistics.mean(per_chat), 1),
            "first_word_s": {"first": round(firsts[0], 3), "middle": round(firsts[len(firsts) // 2], 3),
                             "last": round(firsts[-1], 3)},
            "right": sum(right(t, k) for t, k in zip(texts, ks)),
            "waited": sum(c["first_s"] > min(o["end_s"] for o in chats if o is not c) for c in chats)
            if len(chats) > 1 else 0}
    out |= sc.cc.window_speed(chats)  # tps / tps_per_chat while every chat writes (None when they never all write)
    out["texts"] = texts  # every chat's text, so a missed answer pattern can be read
    if len(chats) == 1:
        out |= {"text_sha": chats[0]["text_sha"], "text": texts[0]}
    return out


def curve(base: str, model: str, prefix: str, max_tokens: int) -> dict:
    phases = []
    for n in COUNTS:
        phases.append(summary(run_chats(base, model, [prompt(prefix, n, k) for k in range(n)], max_tokens), list(range(n))))
        print(json.dumps({k: v for k, v in phases[-1].items() if k not in ("text", "texts")}), flush=True)
    return {"phases": phases}


def queue(base: str, model: str, prefix: str, max_tokens: int) -> dict:
    n = PLACES + 1
    return summary(run_chats(base, model, [prompt(prefix, n, k) for k in range(n)], max_tokens), list(range(n)))


def health_offload(base: str) -> dict:
    with urllib.request.urlopen(f"{base}/health", timeout=10) as r:
        return json.loads(r.read().decode()).get("host_kv_offload") or {}


def spill(base: str, model: str, chats: int, context: int, max_tokens: int) -> dict:
    """Distinct long prefixes one after another past the core pool, then the first chat again (from host memory)."""
    text = sc.tc.long_prompt(context).rsplit("\n", 1)[0]
    prefixes = [f"Archive {k + 1} of {chats}.\n{text}" for k in range(chats)]
    before = health_offload(base)
    reads = [summary(run_chats(base, model, [prompt(p, chats, k)], max_tokens), [k]) for k, p in enumerate(prefixes)]
    mid = health_offload(base)
    back = summary(run_chats(base, model, [prompt(prefixes[0], chats, 0)], max_tokens), [0])
    return {"prefixes": chats, "context": context, "reads_failed": sum("error" in r for r in reads),
            "offload": {"before": before, "mid": mid, "after": health_offload(base)},
            "back": back | {"right": bool(back.get("right"))}}


def curve_faults(doc: dict) -> list[str]:
    got = {p["chats"]: p for p in doc.get("phases", [])}
    faults = []
    for n in COUNTS:
        p = got.get(n)
        if p is None:
            faults.append(f"{n} chats: not run")
        elif "error" in p:
            faults.append(f"{n} chats: {p['error']}")
        elif p["right"] < n:
            faults.append(f"{n} chats: {p['right']} of {n} known answers right")
    return faults


def queue_faults(doc: dict) -> list[str]:
    n = doc.get("chats", 0)
    if "error" in doc:
        return [f"{n} chats: {doc['error']}"]
    faults = [] if doc.get("waited", 0) >= 1 else [f"{n} chats: no chat waited in line (places not full)"]
    return faults + ([] if doc.get("right") == n else [f"{n} chats: {doc.get('right')} of {n} known answers right"])


def spill_faults(doc: dict) -> list[str]:
    off, faults = doc.get("offload", {}), []
    i0, i1 = off.get("before", {}).get("inserts", 0), off.get("mid", {}).get("inserts", 0)
    h1, h2 = off.get("mid", {}).get("hits", 0), off.get("after", {}).get("hits", 0)
    if doc.get("reads_failed"):
        faults.append(f"{doc['reads_failed']} of {doc.get('prefixes')} long reads failed")
    if i1 <= i0:
        faults.append(f"no chat memory went to host memory (host_kv_offload inserts {i0} to {i1})")
    if h2 <= h1:
        faults.append(f"the first chat's return did not read host memory (hits {h1} to {h2})")
    back = doc.get("back", {})
    if "error" in back or not back.get("right"):
        faults.append("the first chat's return: " + back.get("error", "known answer wrong"))
    return faults


def places_faults(env: dict[str, str]) -> list[str]:
    places = int(env.get("MAX_SEQS", "0") or 0)
    if places < PLACES:
        return [f"PRELIMINARY: {places} chat places, {PLACES} owed (PLAN.md 3a.2)"]
    return [] if env.get("KV_TOKENS") == KV_TOKENS else [f"KV_TOKENS {env.get('KV_TOKENS')}, want {KV_TOKENS}"]


def main(argv: list[str]) -> int:
    if len(argv) != 5 or argv[0] not in ("curve", "queue", "spill"):
        print(__doc__)
        return 2
    mode, base, out, context, max_tokens = argv[0], argv[1].rstrip("/"), argv[2], int(argv[3]), int(argv[4])
    model = sc.bf.get_model(base)
    if mode == "spill":
        doc = spill(base, model, SPILL_CHATS, context, max_tokens)
    else:
        prefix = sc.tc.long_prompt(context).rsplit("\n", 1)[0]
        cold = sc.cold_read(base, model, prefix)
        doc = {"context": context, "max_tokens": max_tokens, "cold": cold,
               **(curve(base, model, prefix, max_tokens) if mode == "curve" else queue(base, model, prefix, max_tokens))}
    with open(out, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
