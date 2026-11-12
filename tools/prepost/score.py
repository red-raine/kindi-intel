"""Outcome scoring for pre/post harness."""
import ast
import json
import re


def _first_number(text):
    m = re.search(r"-?\d+(?:\.\d+)?", text or "")
    return m.group(0) if m else None


def _norm_text(text, mode=None):
    t = (text or "").strip()
    if mode == "first_token_or_number":
        n = _first_number(t)
        if n is not None:
            head = t.split()
            if head and re.fullmatch(r"-?\d+(?:\.\d+)?[.,;:!?\)]*", head[0]):
                return re.sub(r"[.,;:!?\)]*$", "", head[0])
            for line in reversed(t.splitlines()):
                nn = _first_number(line)
                if nn:
                    return nn
            return n
        head = t.split()
        return head[0].strip(".,;:!?\"'()[]") if head else ""
    if mode == "strip":
        return re.sub(r"\s+", " ", t).strip()
    return t


def _extract_json(text):
    if text is None:
        return None, "empty"
    t = text.strip()
    try:
        return json.loads(t), None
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
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn_name:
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
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == fn_name:
                best = ast.get_source_segment(src, node) or src
    return best


def _extract_python_function(prompt, output, fn_name):
    pcode = _code_part(prompt or "")
    out = output or ""
    candidates = [
        pcode + out,
        pcode.rstrip() + "\n" + out.lstrip("\n"),
        out,
        prompt or "",
    ]
    for text in candidates:
        text = (text or "").strip()
        if not text:
            continue
        got = _find_fn(text, fn_name)
        if got:
            return got, None
    return None, "no_function"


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
    return {"passed": False, "detail": "unknown_type:%s" % t, "type": t}
