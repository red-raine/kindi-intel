import json
from tools.prepost.helpers import _apply_chat_template, _tok


def main(pack, prompt="hi", out=None):
    ids = _tok(pack).encode(_apply_chat_template(pack, prompt, enable_thinking=False))
    print("pack:", pack)
    print("prompt:", prompt)
    print("preamble_ids:", ids)
    print("preamble_tokens:", [t for t in ids])
    if out:
        import os
        os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
        with open(out, "w", encoding="utf-8") as f:
            json.dump({"pack": pack, "prompt": prompt, "preamble_ids": ids}, f, indent=2, ensure_ascii=False)
        print("wrote", out)
    return ids


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(prog="tools.prepost.bonsai_preamble", description="deduce the bonsai assistant greeting prefix")
    ap.add_argument("pack", nargs="?", default="B:/models/packs/bonsai-2b-v2")
    ap.add_argument("prompt", nargs="?", default="hi")
    ap.add_argument("--out", help="write preamble JSON")
    args = ap.parse_args()
    main(args.pack, args.prompt, args.out)
