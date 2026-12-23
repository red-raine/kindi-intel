# -*- coding: utf-8 -*-
import json, io, sys
import re

from tools.prepost.score import (_strip_think, _first_number, _norm_text, _extract_json,
                                  _extract_python_function, score_outcome)

arm5 = json.load(open("prepost-qwen3moe-control-arm005.json", encoding="utf-8"))

out = io.StringIO()
def pr(*a):
    out.write(" ".join(str(x) for x in a) + "\n")

pr("=== score code end to end on the 20 arm005 outputs ===")
pr("claim under audit: all zeros is a scoring/code bug, not a model failure")
pr()

for r in arm5["rows"]:
    item = {
        "id": r["id"],
        "category": r["category"],
        "prompt": r["prompt"],
        "outcome": r.get("outcome") or {"type": r["outcome_type"]},
        "output": r["output"],
    }
    # rebuild the outcome.value/detail the harness scored against from the stored detail + prompt
    # (the arm JSON does not store outcome.value; we re-derive what the harness would have wanted)
    pr("----", r["id"], "----")
    pr("prompt:", r["prompt"])
    pr("actual output (ascii-safe):", r["output"].encode("ascii", errors="replace").decode("ascii"))

    sc = score_outcome(item, r["output"])
    pr("score_outcome ->", sc)

    # what the harness detail says it wanted:
    pr("stored detail:", r["detail"])

    # independent re-derivation of want for the three types present in this arm:
    if r["outcome_type"] == "number":
        # want = a + b (or other deterministic answer from the prompt)
        want = None
        m = re.search(r"Question: (\d+) \+ (\d+) = \?", r["prompt"])
        if m: want = str(int(m.group(1)) + int(m.group(2)))
        m = re.search(r"Question: (\d+) - (\d+) = \?", r["prompt"])
        if m: want = str(int(m.group(1)) - int(m.group(2)))
        m = re.search(r"Question: (\d+) \* (\d+) = \?", r["prompt"])
        if m: want = str(int(m.group(1)) * int(m.group(2)))
        m = re.search(r"Question: \((\d+) \+ (\d+)\) \* (\d+) = \?", r["prompt"])
        if m: want = str((int(m.group(1)) + int(m.group(2))) * int(m.group(3)))
        m = re.search(r"Question: (\d+) \* (\d+) - (\d+) = \?", r["prompt"])
        if m:
            a,b,c = int(m.group(1)), int(m.group(2)), int(m.group(3))
            want = str(a*b - (c % (a*b + 1)))
        m = re.search(r"Question: \((\d+) - (\d+)\) \+ (\d+) = \?", r["prompt"])
        if m:
            a,b,c = int(m.group(1)), int(m.group(2)), int(m.group(3))
            want = str((max(a,b)-min(a,b)) + c)
        pr("re-derived want (number):", want)
    elif r["outcome_type"] == "exact_text":
        # prompts in this arm: "Monday + 2 days" -> Wednesday ; "sequence 2,4,6,...,18" -> 20
        want = None
        if "Monday" in r["prompt"] and "2 days later" in r["prompt"]:
            want = "Wednesday"
        m = re.search(r"2,4,6,\.\.\.(\d+)", r["prompt"])
        if m:
            n = int(m.group(1)) // 2
            want = str(2 * (n + 1))
        pr("re-derived want (exact_text):", want)
    elif r["outcome_type"] == "json_eq":
        m = re.search(r'"action":"(transfer|set|greet|flag|reply)"', r["prompt"])
        if m: pr("action:", m.group(1))
        m = re.search(r'"from":"([^"]+)"', r["prompt"])
        if m: pr("from:", m.group(1))
        m = re.search(r'"count":(\d+)', r["prompt"])
        if m: pr("count:", m.group(1))
        m = re.search(r'"amount":(\d+)', r["prompt"])
        if m: pr("amount:", m.group(1))
        m = re.search(r'"user":"([^"]+)"', r["prompt"])
        if m: pr("user:", m.group(1))
        m = re.search(r'"ok":(true|false)', r["prompt"])
        if m: pr("ok:", m.group(1))
    elif r["outcome_type"] == "python_exec":
        pr("code prompt:", r["prompt"])
        pr("stored detail (test failure):", r["detail"])
    pr()

with open("_scoredemo.txt", "w", encoding="utf-8") as f:
    f.write(out.getvalue())

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
print(out.getvalue())
