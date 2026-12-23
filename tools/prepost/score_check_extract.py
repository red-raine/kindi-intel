import sys, json, re
sys.path.insert(0, ".")

from tools.prepost.score import (
    _extract_python_function,
    _fn_def_in_block,
    _find_fn,
    _code_part,
    SAFE_BUILTINS,
    ast,
)

chat_arm_path = "B:/models/scratch/bonsai_chat20_matchraw_nov2026.json"
raw_arm_path  = "B:/models/scratch/bonsai_raw20_matchchat2_nov2026.json"

chat_arm = json.load(open(chat_arm_path, encoding="utf-8"))
raw_arm  = json.load(open(raw_arm_path, encoding="utf-8"))

def fn_from_prompt(prompt):
    if "is_even" in prompt: return "is_even"
    if "sum3" in prompt: return "sum3"
    if "max2" in prompt: return "max2"
    return None

def debug_one(label, r):
    fn = fn_from_prompt(r["prompt"])
    pcode = _code_part(r["prompt"] or "")
    out = r["output"] or ""
    print(f"=== {label} idx={r['index']} {r['id']} fn={fn} ===")
    print("prompt_tokens:", r.get("prompt_tokens"))
    print("pcode:", repr(pcode))
    print("out:", repr(out[:200]))
    print()
    candidates = [
        ("pcode+out", pcode + out),
        ("pcode.rstrip+newline+out.lstrip", pcode.rstrip() + "\n" + out.lstrip("\n")),
        ("out", out),
        ("prompt", r["prompt"] or ""),
    ]
    for name, text in candidates:
        t = (text or "").strip().lstrip("\n")
        if not t:
            print(f"  candidate {name}: empty -> skip")
            continue
        g = _find_fn(t, fn)
        ok = g is not None
        print(f"  candidate {name}: _find_fn found={ok} -> {g!r}")
    print()
    m = re.search(r"```(?:python)?\s*(.*?)```", out, re.S | re.I)
    if m:
        block = m.group(1).strip()
        print("fence block:", repr(block))
        src_fn = _fn_def_in_block(block, fn)
        print("_fn_def_in_block(block, fn):", repr(src_fn))
        if src_fn:
            try:
                tree = ast.parse(src_fn)
                names = [n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
                print("  parsed funcs in src_fn:", names)
                env = {"__builtins__": SAFE_BUILTINS}
                exec(compile(src_fn, "<t>", "exec"), env, env)
                f = env.get(fn)
                print("  env has fn", fn, ":", f is not None, "callable:", callable(f) if f is not None else "n/a")
                if f and callable(f):
                    # try tests if any
                    tests = r.get("code", {}).get("tests") or []
                    for i, tc in enumerate(tests):
                        args = tc.get("args") or []
                        want = tc.get("expected")
                        gotv = f(*args)
                        print(f"  test{i} fn{args!r}={gotv!r} want={want!r} -> {'PASS' if gotv==want else 'FAIL'}")
            except SyntaxError as e:
                print("  SYNTAX ERROR:", e)
            except Exception as e:
                print("  exec ERROR:", e)
        src_none = _fn_def_in_block(block, None)
        print("_fn_def_in_block(block, None):", repr(src_none))
        if src_none:
            try:
                tree = ast.parse(src_none)
                names = [n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))]
                print("  parsed funcs in src_none:", names)
            except SyntaxError as e:
                print("  SYNTAX ERROR:", e)
    else:
        print("no fence match in output")
    print()

for r in [x for x in chat_arm["rows"] if x.get("outcome_type") == "python_exec"]:
    debug_one("CHAT", r)
for r in [x for x in raw_arm["rows"] if x.get("outcome_type") == "python_exec"]:
    debug_one("RAW", r)
