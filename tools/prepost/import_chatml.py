"""Import ChatML-style traces (e.g. B: cleaned datasets) into prepost JSONL.

Conservative: only emits items with verifiable outcomes we can infer cheaply.
- Extracts user prompt and assistant answer from <|im_start|>...<|im_end|> blocks.
- Heuristics: if assistant contains a final JSON object -> json_eq (candidate);
  if user asks for number/answer and a number is extractable from end -> exact_text number;
  code traces are tagged for later manual/test-backed conversion.

Usage:
  python -m tools.prepost.import_chatml --input B:/datasets/data-miner/cleaned/rsi2-chatml.jsonl \
      --out data/prepost/imported_rsi2.jsonl --limit 500
"""
import argparse
import json
import os
import re


def parse_chatml(text):
    # returns list of (role, content)
    parts = []
    for m in re.finditer(r"<\|im_start\|>\s*(\w+)\s*\n(.*?)(?:<\|im_end\|>|$)", text or "", re.S):
        parts.append((m.group(1).strip(), m.group(2).strip()))
    if not parts and text:
        parts.append(("user", text.strip()))
    return parts


def strip_think(t):
    t = t or ""
    m = re.findall(r"</think>(.*)", t, re.S | re.I)
    if m:
        t = m[-1]
    t = re.sub(r"<think>.*?(?:</think>|$)", "", t, flags=re.S | re.I)
    return t.strip()


def infer_outcome(user, assistant, idx):
    u = user or ""
    a = assistant or ""
    a_clean = strip_think(a)
    # JSON-only asks
    if re.search(r"return\s+only\s+valid\s+json", u, re.I) or re.search(r"return\s+json", u, re.I):
        # try to parse last json in answer
        stack = 0; start = None; cands = []
        for i, ch in enumerate(a_clean):
            if ch == '{':
                if stack == 0: start = i
                stack += 1
            elif ch == '}':
                if stack > 0:
                    stack -= 1
                    if stack == 0 and start is not None:
                        cands.append(a_clean[start:i+1]); start = None
        for cand in reversed(cands):
            try:
                obj = json.loads(cand)
                return {"type": "json_eq", "value": obj}
            except Exception:
                pass
    # numeric answer
    if re.search(r"answer with the number only|final number|what is the (?:total|number|result)|how many", u, re.I):
        nums = re.findall(r"-?\d+(?:\.\d+)?", a_clean)
        if nums:
            return {"type": "exact_text", "value": nums[-1], "normalize": "first_token_or_number"}
    # yes/no
    if re.search(r"answer with exactly yes or no|yes or no\??$", u, re.I):
        m = re.search(r"\b(YES|NO)\b", a_clean, re.I)
        if m:
            return {"type": "exact_text", "value": m.group(1).upper(), "normalize": "first_token_or_number"}
    # fallback: contains a short canonical tail if answer is short
    tail = a_clean.strip()
    if tail and len(tail) <= 200 and "\n" not in tail:
        return {"type": "contains", "value": tail[:120], "case_insensitive": True}
    return None


def convert(path, limit=0, source_tag=None):
    items = []
    n = 0
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            if limit and n >= int(limit):
                break
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            text = obj.get("text") or obj.get("content") or ""
            msgs = parse_chatml(text)
            user = "\n".join(c for r, c in msgs if r == "user").strip()
            asst = "\n".join(c for r, c in msgs if r in ("assistant", "model")).strip()
            if not user or not asst:
                continue
            outcome = infer_outcome(user, asst, n)
            if not outcome:
                continue
            items.append({
                "id": "imp-%s-%06d" % (source_tag or "chatml", n),
                "category": "imported_trace",
                "chain": ["trace_reference"],
                "prompt": user,
                "outcome": outcome,
                "meta": {"source": os.path.basename(path), "inferred": True},
            })
            n += 1
    return items


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args(argv)
    items = convert(args.input, limit=args.limit, source_tag=args.tag)
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    print("wrote %d items to %s" % (len(items), args.out))


if __name__ == "__main__":
    main()
