"""Outcome scoring for pre/post harness."""
import ast
import json
import re



def _strip_think(text):
    t = text or ""
    # prefer content after </think>
    m = re.findall(r"</think>(.*)", t, re.S|re.I)
    if m:
        t = m[-1]
    # remove <think>...</think> blocks
    t = re.sub(r"<think>.*?(?:</think>|$)", "", t, flags=re.S|re.I)
    # remove common chat markers
    for mark in ("<|im_end|>", "<|im_sep|>", "<|eot_id|>", "<|end|>"):
        if mark in t:
            t = t.split(mark)[0]
    return t.strip()


def _first_number(text):
    t = _strip_think(text)
    # prefer explicit answer markers
    for pat in (r"(?:final answer|answer is|answer:)\s*([+-]?\d+(?:\.\d+)?)",
                r"=\s*([+-]?\d+(?:\.\d+)?)\s*$"):
        m = re.search(pat, t, re.I|re.M)
        if m: return m.group(1)
    nums = re.findall(r"-?\d+(?:\.\d+)?", t)
    if not nums:
        nums = re.findall(r"-?\d+(?:\.\d+)?", text or "")
    return nums[-1] if nums else None


def _norm_text(text, mode=None):
    raw = text or ""
    t = _strip_think(raw).strip()
    if mode == "first_token_or_number":
        n = _first_number(raw)
        # if answer is a plain number string in many items, prefer extracted number
        if n is not None:
            # check if text starts with number or contains answer marker -> number
            # but also allow day names etc; choose number when plausible
            # first non-empty line token
            for line in reversed([ln.strip() for ln in t.splitlines() if ln.strip()]):
                nn = re.search(r"-?\d+(?:\.\d+)?", line)
                if nn:
                    # whole line is the number or ends with it
                    if re.fullmatch(r"-?\d+(?:\.\d+)?[.,;:!?\)]*", line):
                        return re.sub(r"[.,;:!?\)]*$", "", line)
            # fallback to last number overall
            return n
        # text answer: take first meaningful token/line
        for line in [ln.strip() for ln in t.splitlines() if ln.strip()]:
            tok = line.split()[0].strip(".,;:!?'\"()[]")
            if tok and not tok.startswith("<"):
                return tok
        head = t.split()
        return head[0].strip(".,;:!?'\"()[]") if head else ""
    if mode == "strip":
        return re.sub(r"\s+", " ", t).strip()
    return t


def _extract_json(text):
    if text is None:
        return None, "empty"
    t = _strip_think(text).strip()
    try:
        return json.loads(t), None
    except Exception:
        pass
    # try all {...} spans, prefer last valid
    candidates = []
    stack = 0; start = None
    for i,ch in enumerate(t):
        if ch == '{':
            if stack == 0: start = i
            stack += 1
        elif ch == '}':
            if stack > 0:
                stack -= 1
                if stack == 0 and start is not None:
                    candidates.append(t[start:i+1])
                    start = None
    for cand in reversed(candidates):
        try:
            return json.loads(cand), None
        except Exception:
            pass
    m = re.search(r"\{.*\}", t, re.S)
    if m:
        try:
            return json.loads(m.group(0)), None
        except Exception as e:
            return None, "json:%s" % e
    return None, "no_json"


SAFE_BUILTINS = {
    "range": range, "len": len, "int": int, "float": float, "str": str,
    "bool": bool, "list": list, "dict": dict, "set": set, "tuple": tuple,
    "enumerate": enumerate, "zip": zip, "min": min, "max": max, "sum": sum,
    "abs": abs, "sorted": sorted, "reversed": reversed, "any": any, "all": all,
    "map": map, "filter": filter, "print": print, "True": True, "False": False, "None": None,
}


def _code_part(prompt):
    if not prompt:
        return ""
    m = re.search(r"^def\s", prompt, re.M)
    if m:
        return prompt[m.start():]
    # fenced
    m = re.search(r"```(?:python)?\s*(.*?)```", prompt, re.S | re.I)
    if m:
        return m.group(1)
    return prompt


def _find_fn(text, fn_name):
    try:
        tree = ast.parse(text)
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if fn_name is None or node.name == fn_name:
                    seg = ast.get_source_segment(text, node)
                    return seg or text
    except Exception:
        pass
    lines = text.splitlines()
    best = None
    for i in range(1, len(lines) + 1):
        src = "\n".join(lines[:i])
        try:
            tree = ast.parse(src)
        except Exception:
            continue
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if fn_name is None or node.name == fn_name:
                    best = ast.get_source_segment(src, node) or src
    return best


def _extract_python_function(prompt, output, fn_name):
    pcode = _code_part(prompt or "")
    out = output or ""
    # Fenced python block in output (common with template/chat arms): unwrap the matching def.
    # Do this first — the candidates loop can return a truncated prompt-continuation def (e.g.
    # "def f(...):\n    return") before reaching here when pcode.rstrip()+\n+out.lstrip completes
    # into a parseable-but-truncated def, while the fenced block holds the full body.
    m = re.search(r"```(?:python)?\s*(.*?)```", out, re.S | re.I)
    if m:
        block = m.group(1).strip()
        src = _fn_def_in_block(block, fn_name)
        if src:
            return src, None

    # Candidates: try assembled forms that reconstruct prompt+completion.
    candidates = [
        pcode + out,
        out,
        pcode.rstrip() + "\n" + out.lstrip("\n"),
        prompt or "",
    ]
    for text in candidates:
        text = (text or "").strip().lstrip("\n")
        if not text:
            continue
        got = _find_fn(text, fn_name)
        if got:
            return got, None

    # Unfenced def in output (fallback, no pcode concat), then any def in pcode+out.
    if fn_name:
        got = _find_fn(out, fn_name)
        if got:
            return got, None
    got = _find_fn(pcode + out, None)
    if got:
        return got, None
    return None, "no_function"


def _fn_def_in_block(block, fn_name):
    """Return the source of a def in a code block. If fn_name is given, match by name;
    otherwise return the first def in the block. The returned source ends with a newline
    so exec(compile(...)) receives a complete statement."""
    if not block:
        return None
    try:
        tree = ast.parse(block)
    except SyntaxError:
        return None
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if fn_name is None or node.name == fn_name:
                seg = ast.get_source_segment(block, node)
                if seg is None:
                    return block if block.strip() else None
                return seg if seg.endswith("\n") else seg + "\n"
    return None


def score_outcome(item, output):
    out = item.get("outcome") or {}
    t = out.get("type")
    if t == "number":
        got = _first_number(output)
        want = str(out.get("value"))
        passed = (got == want)
        return {"passed": bool(passed), "detail": "got=%r want=%r" % (got, want), "type": t}
    if t == "exact_text":
        mode = out.get("normalize")
        got = _norm_text(output, mode)
        want = str(out.get("value"))
        passed = (got.strip().lower() == want.strip().lower())
        return {"passed": bool(passed), "detail": "got=%r want=%r" % (got, want), "type": t}
    if t == "json_eq":
        got, err = _extract_json(output)
        want = out.get("value")
        if err:
            return {"passed": False, "detail": err, "type": t}
        return {"passed": bool(got == want), "detail": "got=%r" % (got,), "type": t}
    if t == "python_exec":
        fn = out.get("function")
        src, err = _extract_python_function(item.get("prompt", ""), output or "", fn)
        if err:
            return {"passed": False, "detail": err, "type": t}
        env = {"__builtins__": SAFE_BUILTINS}
        try:
            exec(compile(src, "<prepost>", "exec"), env, env)
            f = env.get(fn)
            if not callable(f):
                return {"passed": False, "detail": "not_callable", "type": t}
            tests = out.get("tests") or []
            for idx, tc in enumerate(tests):
                args = tc.get("args") or []
                want = tc.get("expected")
                gotv = f(*args)
                if gotv != want:
                    return {"passed": False, "detail": "test%d got=%r want=%r" % (idx, gotv, want), "type": t}
            return {"passed": True, "detail": "ok(%d)" % len(tests), "type": t}
        except Exception as e:
            return {"passed": False, "detail": "exec:%s" % e, "type": t}
    if t == "contains":
        want = str(out.get("value", ""))
        hay = _strip_think(output or "")
        ci = bool(out.get("case_insensitive", True))
        if ci:
            passed = want.lower() in hay.lower()
        else:
            passed = want in hay
        return {"passed": bool(passed), "detail": "contains=%r" % want, "type": t}
    if t == "regex":
        pat = out.get("pattern") or out.get("value") or ""
        hay = _strip_think(output or "")
        flags = re.I | re.S if out.get("case_insensitive", True) else re.S
        try:
            ok = re.search(pat, hay, flags) is not None
            return {"passed": bool(ok), "detail": "regex=%r" % pat, "type": t}
        except Exception as e:
            return {"passed": False, "detail": "regex_err:%s" % e, "type": t}
    return {"passed": False, "detail": "unknown_type:%s" % t, "type": t}
