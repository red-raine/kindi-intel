import sys, json
sys.path.insert(0, ".")

from tools.prepost.score import (
    _extract_python_function,
    _fn_def_in_block,
    _find_fn,
    score_outcome,
    ast,
)

# Fenced-block output from the chat arm
prompt = "Write a function to sum three numbers."
output = "```python\ndef sum3(a,b,c):\n    return a+b+c\n```"
fn_name = "sum3"

src, err = _extract_python_function(prompt, output, fn_name)
print("=== _extract_python_function on fenced-block output ===")
print("src:", repr(src))
print("err:", err)
if src:
    print("endswith newline:", src.endswith("\n"))
    try:
        tree = ast.parse(src)
        names = [n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        print("parsed funcs in src:", names)
        env = {"__builtins__": {}}
        exec(compile(src, "<t>", "exec"), env, env)
        f = env.get(fn_name)
        print("env has fn", fn_name, ":", f is not None, "callable:", callable(f) if f is not None else "n/a")
        if f and callable(f):
            print("fn(1,2,3):", f(1,2,3))
    except SyntaxError as e:
        print("SYNTAX ERROR:", e)
    except Exception as e:
        print("exec ERROR:", e)
else:
    print("NO SRC extracted")

print()
print("=== _fn_def_in_block on the fenced block in isolation ===")
block = output.split("```python")[1].split("```")[0]
print("block:", repr(block))
src2 = _fn_def_in_block(block, fn_name)
print("src2:", repr(src2))
if src2:
    print("endswith newline:", src2.endswith("\n"))
    try:
        tree2 = ast.parse(src2)
        names2 = [n.name for n in tree2.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        print("parsed funcs in src2:", names2)
        env2 = {"__builtins__": {}}
        exec(compile(src2, "<t>", "exec"), env2, env2)
        f2 = env2.get(fn_name)
        print("env2 has fn", fn_name, ":", f2 is not None, "callable:", callable(f2) if f2 is not None else "n/a")
        if f2 and callable(f2):
            print("fn2(1,2,3):", f2(1,2,3))
    except SyntaxError as e:
        print("SYNTAX ERROR:", e)
    except Exception as e:
        print("exec ERROR:", e)

print()
print("=== score_outcome on the same fenced-block output ===")
item = {
    "outcome": {"type": "python_exec", "function": fn_name, "tests": [{"args": [1,2,3], "expected": 6}]},
    "prompt": prompt,
}
out = score_outcome(item, output)
print("score:", out)

print()
print("=== _find_fn on pcode.rstrip() + newline + out.lstrip in isolation ===")
pcode = ""
out = output
got = _find_fn(pcode.rstrip() + "\n" + out.lstrip("\n"), fn_name)
print("pcode.rstrip() + newline + out.lstrip found:", repr(got))

print()
print("=== _extract_python_function on fenced-block output with fn_name=None ===")
src3, err3 = _extract_python_function(prompt, output, None)
print("src3:", repr(src3))
print("err3:", err3)
if src3:
    print("endswith newline:", src3.endswith("\n"))
