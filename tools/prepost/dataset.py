"""Deterministic pre/post outcome dataset.

Items are JSONL records with verifiable outcomes. "Multi-chain" is represented
as prompts that require intermediate steps with a verifiable final
outcome/action (and optional intermediate assertions where cheap). This is the
repo's 1,000-item starter harness; it can be extended/imported from B: traces.
"""
import json
import os
import random
import string

DEFAULT_ITEMS = 1000
SHA_SEED = "prepost-outcome-v1"


def _arith_item(i, rng):
    a = rng.randint(2, 999)
    b = rng.randint(2, 999)
    c = rng.randint(1, 99)
    op = i % 6
    if op == 0:
        prompt = "Compute step by step and give only the final number.\nQuestion: %d + %d = ?" % (a, b)
        ans = str(a + b)
        chain = ["add"]
    elif op == 1:
        prompt = "Compute step by step and give only the final number.\nQuestion: %d - %d = ?" % (a, b)
        ans = str(a - b)
        chain = ["subtract"]
    elif op == 2:
        prompt = "Compute step by step and give only the final number.\nQuestion: %d * %d = ?" % (a, c)
        ans = str(a * c)
        chain = ["multiply"]
    elif op == 3:
        prompt = "Compute step by step and give only the final number.\nQuestion: (%d + %d) * %d = ?" % (a, b, c)
        ans = str((a + b) * c)
        chain = ["add", "multiply"]
    elif op == 4:
        prompt = "Compute step by step and give only the final number.\nQuestion: %d * %d - %d = ?" % (a, c, b % (a * c + 1))
        sub = b % (a * c + 1)
        ans = str(a * c - sub)
        chain = ["multiply", "subtract"]
    else:
        prompt = "Compute step by step and give only the final number.\nQuestion: (%d - %d) + %d = ?" % (max(a, b), min(a, b), c)
        ans = str((max(a, b) - min(a, b)) + c)
        chain = ["subtract", "add"]
    return {
        "id": "arith-%04d" % i,
        "category": "arithmetic",
        "chain": chain,
        "prompt": prompt,
        "outcome": {"type": "number", "value": ans},
    }


def _code_item(i, rng):
    templates = [
        ("def add(a, b):\n    return", "add", [[1, 2, 3], [0, 0, 0], [-1, 5, 4]]),
        ("def double(n):\n    return", "double", [[2, 4], [0, 0], [-3, -6]]),
        ("def is_even(n):\n    return", "is_even", [[2, True], [3, False], [0, True]]),
        ("def clamp(x, lo, hi):\n    if x < lo:\n        return lo\n    if x > hi:\n        return hi\n    return", "clamp", [[5, 0, 10, 5], [-1, 0, 10, 0], [11, 0, 10, 10]]),
        ("def square(n):\n    return", "square", [[3, 9], [0, 0], [-2, 4]]),
        ("def abs_val(n):\n    if n < 0:\n        return -n\n    return", "abs_val", [[-3, 3], [5, 5], [0, 0]]),
        ("def max2(a, b):\n    if a >= b:\n        return a\n    return", "max2", [[1, 2, 2], [5, 3, 5], [-1, -1, -1]]),
        ("def min2(a, b):\n    if a <= b:\n        return a\n    return", "min2", [[1, 2, 1], [5, 3, 3], [-1, -1, -1]]),
        ("def sum3(a, b, c):\n    return", "sum3", [[1, 2, 3, 6], [0, 0, 0, 0], [-1, 1, 1, 1]]),
        ("def negate(n):\n    return", "negate", [[5, -5], [0, 0], [-3, 3]]),
    ]
    t = templates[i % len(templates)]
    prompt, fn, cases = t
    # vary numeric literals in some prompts to create distinct items
    j = i // len(templates)
    if fn == "double" and j % 3 == 1:
        prompt = "def triple(n):\n    return"
        fn = "triple"
        cases = [[2, 6], [0, 0], [-1, -3]]
    elif fn == "square" and j % 3 == 1:
        prompt = "def inc(n):\n    return"
        fn = "inc"
        cases = [[1, 2], [0, 1], [-5, -4]]
    tests = []
    for c in cases:
        args = c[:-1]
        expected = c[-1]
        tests.append({"args": args, "expected": expected})
    return {
        "id": "code-%04d" % i,
        "category": "code",
        "chain": ["complete_function", "satisfy_examples"],
        "prompt": "Complete the Python function. Return only code.\n\n" + prompt,
        "outcome": {"type": "python_exec", "function": fn, "tests": tests},
    }


def _json_action_item(i, rng):
    name = rng.choice(["alice", "bob", "carol", "dave", "erin"])
    count = rng.randint(1, 20)
    flag = rng.choice([True, False])
    variant = i % 5
    if variant == 0:
        prompt = ('Return ONLY valid JSON: {"action":"greet","user":"%s"}' % name)
        outcome = {"type": "json_eq", "value": {"action": "greet", "user": name}}
        chain = ["extract_intent", "emit_json"]
    elif variant == 1:
        prompt = ('Return ONLY valid JSON: {"action":"set","count":%d}' % count)
        outcome = {"type": "json_eq", "value": {"action": "set", "count": count}}
        chain = ["extract_value", "emit_json"]
    elif variant == 2:
        prompt = ('Return ONLY valid JSON: {"action":"flag","enabled":%s}' % ("true" if flag else "false"))
        outcome = {"type": "json_eq", "value": {"action": "flag", "enabled": flag}}
        chain = ["parse_boolean", "emit_json"]
    elif variant == 3:
        prompt = ('Return ONLY valid JSON: {"action":"transfer","from":"%s","amount":%d}' % (name, count))
        outcome = {"type": "json_eq", "value": {"action": "transfer", "from": name, "amount": count}}
        chain = ["identify_actor", "identify_amount", "emit_json"]
    else:
        prompt = ('Return ONLY valid JSON: {"action":"reply","user":"%s","ok":%s}' % (name, "true" if flag else "false"))
        outcome = {"type": "json_eq", "value": {"action": "reply", "user": name, "ok": flag}}
        chain = ["compose_fields", "emit_json"]
    return {
        "id": "action-%04d" % i,
        "category": "action_json",
        "chain": chain,
        "prompt": prompt,
        "outcome": outcome,
    }


def _reasoning_item(i, rng):
    # Multi-step verbal/logic prompts with verifiable final outcome token/choice.
    variant = i % 8
    if variant == 0:
        items = rng.randint(3, 15)
        per = rng.randint(2, 9)
        extra = rng.randint(1, 9)
        total = items * per + extra
        prompt = ("A box has %d bags with %d apples each, plus %d loose apples. "
                  "Think step by step. What is the total number of apples? Answer with the number only.") % (items, per, extra)
        ans = str(total)
        chain = ["multiply", "add", "state_total"]
    elif variant == 1:
        x = rng.randint(10, 50)
        y = rng.randint(1, 9)
        prompt = ("Start at %d, subtract %d three times. What number do you get? Answer with the number only.") % (x, y)
        ans = str(x - 3 * y)
        chain = ["subtract", "subtract", "subtract"]
    elif variant == 2:
        a = rng.randint(5, 30)
        b = rng.randint(5, 30)
        prompt = ("If all bloops are razzies and all razzies are lazzies, are all bloops lazzies? "
                  "Answer with exactly YES or NO.")
        ans = "YES"
        chain = ["apply_transitivity", "conclude"]
    elif variant == 3:
        prompt = ("A train leaves at 3 PM and arrives 2 hours later. What hour (number only, 24h not required) does it arrive? "
                  "Answer with the number only.")
        ans = "5"
        chain = ["add_time", "state_hour"]
    elif variant == 4:
        n = rng.randint(4, 12)
        prompt = ("List reasoning briefly: what is the next number in the sequence 2,4,6,...,%d? "
                  "Answer with the number only.") % (2 * n)
        ans = str(2 * (n + 1))
        chain = ["identify_pattern", "extend"]
    elif variant == 5:
        a = rng.randint(2, 12)
        b = rng.randint(2, 12)
        prompt = ("I have %d red marbles and %d blue marbles. I give away 1 red marble. "
                  "How many marbles do I have left in total? Answer with the number only.") % (a, b)
        ans = str(a + b - 1)
        chain = ["total", "subtract", "state_total"]
    elif variant == 6:
        prompt = ("If today is Monday, what day is it 2 days later? Answer with the day name only.")
        ans = "Wednesday"
        chain = ["advance_days", "name_day"]
    else:
        a = rng.randint(10, 40)
        b = rng.randint(1, 9)
        prompt = ("A number is %d. Add %d, then double the result. What do you get? Answer with the number only.") % (a, b)
        ans = str((a + b) * 2)
        chain = ["add", "double", "state_result"]
    return {
        "id": "reason-%04d" % i,
        "category": "reasoning_outcome",
        "chain": chain,
        "prompt": prompt,
        "outcome": {"type": "exact_text", "value": ans, "normalize": "first_token_or_number"},
    }


def generate(n=DEFAULT_ITEMS, seed=1337):
    rng = random.Random(seed)
    items = []
    # balanced categories
    per = n // 4
    counts = [per, per, per, n - 3 * per]
    builders = [_arith_item, _code_item, _json_action_item, _reasoning_item]
    for b, c in zip(builders, counts):
        for j in range(c):
            items.append(b(j, rng))
    # deterministic but interleaved
    rng.shuffle(items)
    # stable ids by position for reproducibility? keep original ids; add index
    for idx, it in enumerate(items):
        it["index"] = idx
    return items


def write_jsonl(path, items):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")


def load_jsonl(path):
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def ensure_dataset(path, n=DEFAULT_ITEMS, seed=1337):
    if os.path.isfile(path):
        return load_jsonl(path)
    items = generate(n=n, seed=seed)
    write_jsonl(path, items)
    return items
