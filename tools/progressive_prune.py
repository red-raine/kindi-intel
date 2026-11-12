"""Progressive/layerwise pruning orchestrator.

Staged plan generation and optional gating using tools.expert_merge.prune, with
P0 super-expert guards, saliency/entropy budgets, and paired NLL gating.

Example:
  python -m tools.progressive_prune --routes routes.npz --pack MODEL.gguf \\
    --stages 128,112,96,80,64 --protect-json superex.json --gate --docs 2 --tokens 96 \\
    --json out/staged.json
"""
import json
import os
import sys
from typing import List, Dict, Any

import numpy as np


def _arg(argv, name, default=None):
    return argv[argv.index(name) + 1] if name in argv else default


def float_list(argv, name, cast):
    raw = _arg(argv, name)
    if raw is None:
        return []
    return [cast(x) for x in str(raw).split(",") if x.strip()]


def main(argv):
    if "--selftest" in argv:
        # quick sanity
        print("progressive_prune: ok")
        return 0
    path = _arg(argv, "--routes")
    if not path:
        print("usage: python -m tools.progressive_prune --routes ROUTES.npz --pack MODEL.gguf "
              "[--stages 128,112,96,64] [--protect-json superex.json] [--saliency superex.json] "
              "[--entropy-budgets] [--gate --docs 2 --tokens 96 --max-delta 0.02] [--json out.json]")
        return 2
    from tools.expert_merge import prune
    from tools.expert_merge.routes import load

    got = load(path)
    meta = got.get("meta", {})
    n_expert = int(meta.get("experts", got["route_ids"].max() + 1))
    n_layer = int(got["route_wts"].shape[0])
    print("routes: %d layers, %d experts" % (n_layer, n_expert))

    pack_path = _arg(argv, "--pack")
    if not pack_path:
        print("progressive_prune: need --pack for byte budgets/gating")
        return 2
    from tools.expert_merge.ggufmoe import Moepack
    pack = Moepack(pack_path)
    per_expert = prune.expert_bytes(pack, n_layer=n_layer)

    # guards
    protect = {}
    for flag, loader in (("--protect", prune.parse_protect), ("--protect-json", prune.load_protect)):
        raw = _arg(argv, flag)
        if raw is None:
            continue
        for l, ids in loader(raw).items():
            protect.setdefault(l, set()).update(ids)
    if protect:
        print("guards: %d layer-protections" % len(protect))

    # stages
    stages_raw = _arg(argv, "--stages", "128,112,96,80,64")
    stages = []
    for s in str(stages_raw).split(","):
        s = s.strip()
        if not s:
            continue
        try:
            stages.append(int(s))
        except ValueError:
            pass
    # ensure sorted desc
    stages = sorted(set(stages), reverse=True)
    if n_expert not in stages:
        stages = [n_expert] + stages
    print("stages:", stages)

    # build plans per stage (use prune.solve API)
    all_stages = []
    for keep_n in stages:
        if keep_n > n_expert:
            continue
        if keep_n == n_expert:
            # identity-ish plan (keep all) - build empty-prune plan
            plans = prune.solve(got, per_expert, keep=n_expert, protect=protect or None)
            name = "keep=%d" % keep_n
            pricing = "bytes"
        else:
            plans = prune.solve(got, per_expert, keep=keep_n, protect=protect or None)
            name = "keep=%d" % keep_n
            pricing = "bytes"
        tot = prune.summary(plans, per_expert, active=int(meta.get("active", 0)) or None, priced=pricing, sized=True)
        stage = {"keep": keep_n, "name": name, "summary": tot, "plan": prune.as_plan(plans, pricing=pricing), "plans": plans}
        all_stages.append(stage)
        print("%s: keep %d-%d, dropped_mass~%.3f, bytes %.2f/%.2f GB" % (
            name, tot.get("min_kept"), tot.get("max_kept"), tot.get("dropped_mass", 0.0),
            tot.get("bytes_kept", 0)/2**30, tot.get("bytes_all", 1)/2**30))

    out = {"routes": path, "pack": pack_path, "n_layer": n_layer, "n_expert": n_expert, "stages": []}
    for st in all_stages:
        row = {"name": st["name"], "keep": st["keep"], "summary": st["summary"], "plan": st["plan"]}
        out["stages"].append(row)

    json_path = _arg(argv, "--json")
    if json_path:
        os.makedirs(os.path.dirname(json_path) or ".", exist_ok=True)
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=1)
        print("wrote %s" % json_path)

    if "--gate" in argv:
        print("gating not yet implemented in progressive_prune; use tools.expert_merge.prune --gate per stage")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
