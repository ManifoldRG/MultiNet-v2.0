"""Run the obstacle-description probe for one model (two turns per item).

    PYTHONPATH=<worktree> python -m scripts.obstacle_probe.run --model opus|astra \
        --stimuli <dir with items.jsonl + PNGs> --out <dir> --cap-usd 2.75 [--dry-run] [--only key,key] [--force]

- Items run in registry priority order (all 2D, then the 3D run_order list).
- A per-model ledger reserves each call's worst case (max_tokens at the output
  price) and stops before the next call could pass --cap-usd. Spend is the
  priced usage of every recorded call, so a rerun continues the same ledger.
- Opus: Message Batches API (half price), in chunks sized to the remaining cap;
  each chunk finishes both turns before the next starts. Astra: Flex, one call
  at a time.
- records.jsonl: one row per (model, item, turn) with prompt digest, reply,
  thinking (Opus), usage, cost. Done rows are skipped; --force reruns --only
  items (both turns).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

REG = json.loads((Path(__file__).parent / "registry.json").read_text())
PRICES = {  # USD per 1M tokens (input, cache read, output) and discount
    "opus": {"model": "claude-opus-5-5", "in": 4.0, "read": 0.20, "out": 20.0, "discount": 0.5},
    "astra": {"model": "gpt-6-astra", "in": 5.0, "read": 0.50, "out": 25.0, "discount": 1.0},
}
MAX_TOKENS = {"opus": 16000, "astra": 8000}
EST_INPUT = 3000  # generous per-call input estimate for the reservation


def usd(model_key: str, usage: dict | None) -> float:
    if not usage:
        return 0.0
    p = PRICES[model_key]
    total = int(usage.get("input_tokens") or 0)
    read = int(usage.get("cache_read_input_tokens") or usage.get("cached_input_tokens") or 0)
    written = int(usage.get("cache_creation_input_tokens") or 0)
    out = int(usage.get("output_tokens") or 0)
    unc = max(0, total - read - written)
    return (unc * p["in"] + read * p["read"] + written * p["in"] * 1.25 + out * p["out"]) / 1e6 * p["discount"]


def reserve(model_key: str, n_calls: int) -> float:
    p = PRICES[model_key]
    return n_calls * (EST_INPUT * p["in"] + MAX_TOKENS[model_key] * p["out"]) / 1e6 * p["discount"]


def ordered(items: list[dict]) -> list[dict]:
    order3d = REG["run_order"]["3d"]
    first = [i for i in items if i["render"] == "2d"]
    second = sorted((i for i in items if i["render"] == "3d" and i["obstacle"] in order3d),
                    key=lambda i: order3d.index(i["obstacle"]))
    return first + second


def img_block(path: Path) -> dict:
    return {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(path.read_bytes()).decode()}}


def turn1_messages(item: dict, stim: Path) -> list[dict]:
    content = [img_block(stim / b["file"]) if b["type"] == "image" else {"type": "text", "text": b["text"]}
               for b in item["prompt"]["turn1"]]
    return [{"role": "system", "content": item["prompt"]["system"]}, {"role": "user", "content": content}]


def turn2_messages(item: dict, stim: Path, reply1: str) -> list[dict]:
    return turn1_messages(item, stim) + [{"role": "assistant", "content": reply1},
                                         {"role": "user", "content": item["prompt"]["turn2"]}]


def digest(msgs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(msgs, sort_keys=True).encode()).hexdigest()[:16]


def build_agent(model_key: str):
    if model_key == "opus":
        from interface.agents.claude import ClaudeAnthropicAgent, ClaudeAnthropicConfig
        return ClaudeAnthropicAgent(config=ClaudeAnthropicConfig(
            model=PRICES["opus"]["model"], max_tokens=MAX_TOKENS["opus"], timeout=1800, enable_thinking=True,
            effort="xhigh", enable_prompt_cache=True, batch_cache_ttl="1h"))
    from interface.agents.openai_agent import OpenAIAgent, OpenAIConfig
    return OpenAIAgent(config=OpenAIConfig(
        model=PRICES["astra"]["model"], max_tokens=MAX_TOKENS["astra"], reasoning_effort="xhigh",
        service_tier="flex", image_detail="high", timeout=1800, enable_prompt_cache=True))


class FakeReply:
    def __init__(self, text):
        self.text, self.usage, self.thinking, self.stop_reason, self.token_truncated = (
            text, {"input_tokens": 0, "output_tokens": 0}, None, "end_turn", False)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["opus", "astra"])
    ap.add_argument("--stimuli", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--cap-usd", required=True, type=float)
    ap.add_argument("--only", default=None)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    m = a.model
    a.out.mkdir(parents=True, exist_ok=True)
    rec_path = a.out / f"records_{m}.jsonl"
    rows = [json.loads(l) for l in rec_path.read_text().splitlines()] if rec_path.exists() else []
    only = set(a.only.split(",")) if a.only else None
    if a.force and only:
        rows = [r for r in rows if r["item"] not in only]
        rec_path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    done = {(r["item"], r["turn"]) for r in rows if r.get("ok")}
    spent = sum(r.get("usd", 0.0) for r in rows)
    items = ordered([json.loads(l) for l in (a.stimuli / "items.jsonl").read_text().splitlines()])
    if only:
        items = [i for i in items if i["key"] in only]
    todo = [i for i in items if (i["key"], 2) not in done]
    agent = None if a.dry_run else build_agent(m)
    reply1 = {r["item"]: r["reply"] for r in rows if r["turn"] == 1 and r.get("ok")}

    def log(item, turn, msgs, rep, sec):
        nonlocal spent
        cost = usd(m, rep.usage)
        spent += cost
        row = {"model": m, "model_id": PRICES[m]["model"], "item": item["key"], "obstacle": item["obstacle"],
               "render": item["render"], "turn": turn, "prompt_digest": digest(msgs), "reply": rep.text,
               "thinking": getattr(rep, "thinking", None), "usage": rep.usage, "usd": round(cost, 6),
               "stop_reason": rep.stop_reason, "token_truncated": bool(getattr(rep, "token_truncated", False)),
               "ok": bool(rep.text) and not getattr(rep, "token_truncated", False), "seconds": round(sec, 1),
               "dry_run": a.dry_run}
        with rec_path.open("a") as fh:
            fh.write(json.dumps(row) + "\n")
        if turn == 1 and row["ok"]:
            reply1[item["key"]] = rep.text
        return row

    def call(batch_msgs):
        t = time.time()
        if a.dry_run:
            return [FakeReply("CATEGORY_1: F 60%\nCATEGORY_2: G 30%\nCATEGORY_3: L 10%\nACTION: TOGGLE a")
                    for _ in batch_msgs], time.time() - t
        if m == "opus":
            return agent.generate_batch(batch_msgs), time.time() - t
        return [agent.generate(batch_msgs[0])], time.time() - t

    i = 0
    while i < len(todo):
        room = a.cap_usd - spent
        per_item = reserve(m, 1)
        n = 1 if m == "astra" else max(1, min(8, int(room // per_item)))
        if room < per_item:
            print(f"STOP at cap: spent ${spent:.2f} of ${a.cap_usd:.2f}; {len(todo) - i} items not run "
                  f"(lowest priority): {[t['key'] for t in todo[i:]]}", flush=True)
            break
        chunk = todo[i:i + n]
        need1 = [it for it in chunk if (it["key"], 1) not in done and it["key"] not in reply1]
        if need1:
            msgs = [turn1_messages(it, a.stimuli) for it in need1]
            reps, sec = call(msgs)
            for it, ms, rp in zip(need1, msgs, reps):
                r = log(it, 1, ms, rp, sec / len(need1))
                print(f"{m} {it['key']} turn1 ${r['usd']:.3f} ok={r['ok']} out={(rp.usage or {}).get('output_tokens')}", flush=True)
        if a.cap_usd - spent < reserve(m, len(chunk)):
            print(f"STOP before turn 2: spent ${spent:.2f}", flush=True)
            break
        need2 = [it for it in chunk if it["key"] in reply1]
        msgs = [turn2_messages(it, a.stimuli, reply1[it["key"]]) for it in need2]
        if msgs:
            reps, sec = call(msgs)
            for it, ms, rp in zip(need2, msgs, reps):
                r = log(it, 2, ms, rp, sec / len(need2))
                print(f"{m} {it['key']} turn2 ${r['usd']:.3f} ok={r['ok']}", flush=True)
        i += n
    print(f"DONE {m}: spent ${spent:.2f} of ${a.cap_usd:.2f}; records {rec_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
