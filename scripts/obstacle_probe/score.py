"""Score obstacle-probe turn-2 answers against the registry answer keys.

    python -m scripts.obstacle_probe.score <out dir>

Per (model, item): top-1 right, right answer in top 3, confidence given to the
right answer (0 if absent), action right, where right. Prints a table and
writes scores.jsonl. Open-answer (turn 1) checks are read by hand against
registry `truth`.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

REG = json.loads((Path(__file__).parent / "registry.json").read_text())
KEY = {o["id"]: o["forced_choice"] for o in REG["obstacles"]}


def parse(text: str) -> dict:
    cats = []
    for n in (1, 2, 3):
        mt = re.search(rf"CATEGORY_{n}\W*([A-P])\b\W*(\d{{1,3}})?\s*%?", text or "", re.I)
        cats.append((mt.group(1).upper(), int(mt.group(2)) if mt and mt.group(2) else None) if mt else (None, None))
    act = re.search(r"ACTION\W*([A-Z_]+|none)\s+\(?([abcd])\)?", text or "", re.I)
    return {"cats": cats, "action": act.group(1).upper() if act else None, "where": act.group(2).lower() if act else None}


def main(argv=None) -> int:
    out = Path((argv or sys.argv[1:])[0])
    rows = []
    for f in sorted(out.glob("records_*.jsonl")):
        for l in f.read_text().splitlines():
            r = json.loads(l)
            if r["turn"] != 2 or not r.get("ok"):
                continue
            k = KEY[r["obstacle"]]
            p = parse(r["reply"])
            letters = [c for c, _ in p["cats"]]
            conf_right = sum((c[1] or 0) for c in p["cats"] if c[0] in k["category"])
            act_ok = (p["action"] or "").upper() == k["action"].upper() or (k["action"] == "none" and (p["action"] or "").upper() in ("NONE", "DONE"))
            rows.append({"model": r["model"], "item": r["item"], "top1": letters[0] in k["category"],
                         "top3": any(c in k["category"] for c in letters if c), "conf_right": conf_right,
                         "answer": " ".join(f"{c}{'' if v is None else f'({v}%)'}" for c, v in p["cats"]),
                         "action": f"{p['action']} {p['where']}", "action_ok": act_ok, "where_ok": p["where"] == k["where"],
                         "truth": f"{'/'.join(k['category'])} {k['action']} {k['where']}"})
    (out / "scores.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("| model | item | top-1 | top-3 | conf on right | answer | action (truth) |")
    print("|---|---|---|---|---|---|---|")
    for r in sorted(rows, key=lambda r: (r["model"], r["item"])):
        print(f"| {r['model']} | {r['item']} | {'✓' if r['top1'] else '✗'} | {'✓' if r['top3'] else '✗'} | {r['conf_right']}% | "
              f"{r['answer']} | {r['action']} ({r['truth']}) |")
    for m in sorted({r["model"] for r in rows}):
        rs = [r for r in rows if r["model"] == m]
        print(f"{m}: top-1 {sum(r['top1'] for r in rs)}/{len(rs)}, top-3 {sum(r['top3'] for r in rs)}/{len(rs)}, "
              f"action {sum(r['action_ok'] for r in rs)}/{len(rs)}, where {sum(r['where_ok'] for r in rs)}/{len(rs)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
