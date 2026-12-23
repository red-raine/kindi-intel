import sys, json
sys.path.insert(0, ".")

from tools.prepost.score import score_outcome, _extract_python_function

chat_arm_path = "B:/models/scratch/bonsai_chat20_matchraw_nov2026.json"
raw_arm_path  = "B:/models/scratch/bonsai_raw20_matchchat2_nov2026.json"

chat_arm = json.load(open(chat_arm_path, encoding="utf-8"))
raw_arm  = json.load(open(raw_arm_path, encoding="utf-8"))

def item_from_row(r):
    item = {"outcome": {"type": r["outcome_type"]}, "prompt": r["prompt"]}
    if "code" in r and isinstance(r["code"], dict):
        item["outcome"].update(r["code"])
    return item

def score_row(r):
    return score_outcome(item_from_row(r), r["output"])

def fn_from_prompt(prompt):
    if "is_even" in prompt: return "is_even"
    if "sum3" in prompt: return "sum3"
    if "max2" in prompt: return "max2"
    return None

print("=== REAL CHAT ARM python_exec rows (score_outcome) ===")
for r in [x for x in chat_arm["rows"] if x.get("outcome_type") == "python_exec"]:
    fn = fn_from_prompt(r["prompt"])
    src, err = _extract_python_function(r["prompt"], r["output"], fn)
    sc = score_outcome(item_from_row(r), r["output"])
    print(f"idx={r['index']:2d} {r['id']:12s} fn={fn}")
    print(f"    prompt tokens={r.get('prompt_tokens')}")
    print(f"    prompt_preview: {r['prompt'][:120]!r}")
    print(f"    output_preview: {r['output'][:160]!r}")
    print(f"    extracted src: {src!r}")
    print(f"    extract err: {err}")
    print(f"    score: {sc}")
    print()

print("=== REAL RAW ARM python_exec rows (score_outcome) ===")
for r in [x for x in raw_arm["rows"] if x.get("outcome_type") == "python_exec"]:
    fn = fn_from_prompt(r["prompt"])
    src, err = _extract_python_function(r["prompt"], r["output"], fn)
    sc = score_outcome(item_from_row(r), r["output"])
    print(f"idx={r['index']:2d} {r['id']:12s} fn={fn}")
    print(f"    prompt tokens={r.get('prompt_tokens')}")
    print(f"    prompt_preview: {r['prompt'][:120]!r}")
    print(f"    output_preview: {r['output'][:160]!r}")
    print(f"    extracted src: {src!r}")
    print(f"    extract err: {err}")
    print(f"    score: {sc}")
    print()
