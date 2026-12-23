#!/usr/bin/env python3
"""Deterministic CPU n-gram specbench harness (paired plain vs speculative).

Runs tokenized windows from a text file (or explicit token windows spec) through
`cpu.Engine.generate` and `cpu.generate_spec` on a Kindi CPU pack. Prefill is
removed per arm via a 1-token run: decode time = t(n)-t(1), decode tok/s over (n-1).

Outputs per-window records and summary with paired bootstrap 95% CIs for:
- decode speed ratio (spec/plain, >1 faster)
- acceptance rate (accepted/drafted)

Token-identity of spec vs plain greedy is required per window; mismatches are recorded.

Example:
  KINDI_DEVICE=cpu python3 tools/specbench_cpu_harness.py \
    --pack B:/models/packs/bonsai-2b-v2 --text README.md \
    --tokens 32 --prompt-len 48 --windows 8 --offset 0 \
    --out B:/models/scratch/specbench-run.json
"""
import argparse, hashlib, json, math, os, random, sys, time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _median(vals):
    v = sorted(vals)
    n = len(v)
    m = n // 2
    return v[m] if n % 2 else (v[m - 1] + v[m]) / 2


def _trimmed_mean(vals, prop=0.1):
    v = sorted(vals)
    n = len(v)
    k = int(math.floor(n * prop))
    if n - 2 * k <= 0:
        return sum(v) / n
    t = v[k:n - k]
    return sum(t) / len(t)


def bootstrap_mean_ci(values, iters=5000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for mean of values (resample units = values)."""
    vals = [float(v) for v in values if v is not None and not (isinstance(v, float) and math.isnan(v))]
    n = len(vals)
    if n == 0:
        return {'n': 0, 'mean': None, 'median': None, 'trimmed_mean_10': None, 'ci_lo': None, 'ci_hi': None}
    if n == 1:
        m = vals[0]
        return {'n': 1, 'mean': m, 'median': m, 'trimmed_mean_10': m, 'ci_lo': m, 'ci_hi': m}
    rng = random.Random(seed)
    means = []
    for _ in range(iters):
        s = [vals[rng.randrange(n)] for _ in range(n)]
        means.append(sum(s) / n)
    means.sort()
    lo_i = max(0, int(math.floor((alpha / 2) * iters)) - 1)
    hi_i = min(iters - 1, int(math.ceil((1 - alpha / 2) * iters)) - 1)
    return {
        'n': n,
        'mean': sum(vals) / n,
        'median': _median(vals),
        'trimmed_mean_10': _trimmed_mean(vals, 0.1),
        'ci_lo': means[lo_i],
        'ci_hi': means[hi_i],
        'iters': iters,
    }


def paired_ratio_bootstrap(numers, denoms, iters=5000, alpha=0.05, seed=0):
    """Bootstrap CI for mean(numer_i / denom_i) over paired valid windows."""
    pairs = []
    for a, b in zip(numers, denoms):
        if a is None or b is None:
            continue
        if b <= 0 or (isinstance(a, float) and math.isnan(a)) or (isinstance(b, float) and math.isnan(b)):
            continue
        pairs.append((float(a), float(b)))
    n = len(pairs)
    if n == 0:
        return {'n': 0, 'mean': None, 'median': None, 'trimmed_mean_10': None, 'ci_lo': None, 'ci_hi': None}
    obs_vals = [x / y for x, y in pairs]
    rng = random.Random(seed)
    ratios = []
    for _ in range(iters):
        s = [pairs[rng.randrange(n)] for _ in range(n)]
        ratios.append(sum(x / y for x, y in s) / n)
    ratios.sort()
    obs = sum(obs_vals) / n
    lo_i = max(0, int(math.floor((alpha / 2) * iters)) - 1)
    hi_i = min(iters - 1, int(math.ceil((1 - alpha / 2) * iters)) - 1)
    return {
        'n': n, 'mean': obs,
        'median': _median(obs_vals),
        'trimmed_mean_10': _trimmed_mean(obs_vals, 0.1),
        'ci_lo': ratios[lo_i], 'ci_hi': ratios[hi_i], 'iters': iters,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pack', required=True)
    ap.add_argument('--text', required=True, help='text file to tokenize for prompt windows')
    ap.add_argument('--tokens', type=int, default=32, help='new tokens per window')
    ap.add_argument('--prompt-len', type=int, default=48)
    ap.add_argument('--windows', type=int, default=8)
    ap.add_argument('--offset', type=int, default=0, help='token offset before first window')
    ap.add_argument('--stride', type=int, default=None, help='token stride between windows (default: prompt-len*6)')
    ap.add_argument('--ctx', type=int, default=4096)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--bootstrap-iters', type=int, default=5000)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    os.environ.setdefault('KINDI_DEVICE', 'cpu')
    if os.environ.get('KINDI_DEVICE') != 'cpu':
        raise SystemExit('set KINDI_DEVICE=cpu')

    from kindi.engine import make_engine
    from kindi.tokenizer import Tok
    from kindi.cpu import generate_spec

    pack = args.pack
    text_path = args.text
    raw = Path(text_path).read_text(encoding='utf-8', errors='replace')
    eng = make_engine(pack, ctx=args.ctx, log=lambda *a: None)
    tok = Tok(eng.vocab, os.path.join(pack, 'merges.txt'))
    ids = tok.encode(raw)
    plen, n = args.prompt_len, args.tokens
    if len(ids) < plen + n + 8:
        raise SystemExit(f'text too short: {len(ids)} tokens for plen={plen} n={n}')
    start = max(0, min(len(ids) - plen - n - 1, int(args.offset)))
    stride = args.stride if args.stride else plen * 6
    windows = [ids[i:i + plen] for i in range(start, len(ids) - plen - n, stride)][:args.windows]
    if len(windows) < args.windows:
        print(f'warning: only {len(windows)} windows available', file=sys.stderr)

    meta = {
        'timestamp': time.time(),
        'pack': pack,
        'text': str(Path(text_path)),
        'text_sha256': sha256_file(text_path) if Path(text_path).is_file() else None,
        'text_tokens': len(ids),
        'tokens': n,
        'prompt_len': plen,
        'offset': start,
        'stride': stride,
        'requested_windows': args.windows,
        'actual_windows': len(windows),
        'ctx': args.ctx,
        'bootstrap_iters': args.bootstrap_iters,
        'seed': args.seed,
        'note': 'cpu.generate_spec uses 1-token draft/2-token verify (k width not applied in current impl)',
    }

    rows = []
    t_run0 = time.time()
    for i, ids_p in enumerate(windows):
        # warm-ish per window: each arm does n and 1
        t0 = time.time(); eng.generate(ids_p, 1); p1 = time.time() - t0
        t0 = time.time(); generate_spec(eng, ids_p, 1, k=1, stats={}); s1 = time.time() - t0
        t0 = time.time(); plain = eng.generate(ids_p, n); pn = time.time() - t0
        st = {}
        t0 = time.time(); spec = generate_spec(eng, ids_p, n, k=1, stats=st); sn = time.time() - t0

        dp = pn - p1
        ds = sn - s1
        identical = list(plain[:n]) == list(spec[:n])
        acc = int(st.get('accepted', 0))
        drf = int(st.get('drafted', 0))
        rej = int(st.get('rejected', 0))
        passes = int(st.get('passes', 0))
        dec_plain_tps = (n - 1) / dp if dp > 0 else None
        dec_spec_tps = (n - 1) / ds if ds > 0 else None
        ratio = (dp / ds) if (dp > 0 and ds > 0) else None
        row = {
            'window': i,
            'prompt_token_offset': start + i * stride,
            'plain_total_s': pn, 'plain_1_s': p1, 'plain_decode_s': dp, 'plain_decode_tok_s': dec_plain_tps,
            'spec_total_s': sn, 'spec_1_s': s1, 'spec_decode_s': ds, 'spec_decode_tok_s': dec_spec_tps,
            'decode_speed_ratio_spec_over_plain': ratio,
            'accepted': acc, 'drafted': drf, 'rejected': rej, 'passes': passes,
            'acceptance_rate': (acc / drf) if drf > 0 else None,
            'identical': identical,
        }
        if not identical:
            # find first divergence
            div = None
            for k in range(min(len(plain), len(spec), n)):
                if plain[k] != spec[k]:
                    div = k; break
            row['first_divergence'] = div
        rows.append(row)
        print(json.dumps({'window': i, 'ratio': ratio, 'acceptance': row['acceptance_rate'], 'identical': identical, 'drafted': drf}), flush=True)
    meta['elapsed_s'] = time.time() - t_run0

    ratios = [r['decode_speed_ratio_spec_over_plain'] for r in rows]
    acc_rates = [r['acceptance_rate'] for r in rows]
    dp_list = [r['plain_decode_s'] for r in rows]
    ds_list = [r['spec_decode_s'] for r in rows]
    total_acc = sum(r['accepted'] for r in rows)
    total_drf = sum(r['drafted'] for r in rows)
    identical_all = all(r['identical'] for r in rows)

    summary = {
        'windows': len(rows),
        'identical_all': identical_all,
        'identical_count': sum(1 for r in rows if r['identical']),
        'total_accepted': total_acc,
        'total_drafted': total_drf,
        'overall_acceptance': (total_acc / total_drf) if total_drf else None,
        'per_window_speed_ratio': bootstrap_mean_ci([x for x in ratios if x is not None], iters=args.bootstrap_iters, seed=args.seed),
        'per_window_acceptance_rate': bootstrap_mean_ci([x for x in acc_rates if x is not None], iters=args.bootstrap_iters, seed=args.seed + 1),
        'paired_decode_time_ratio_dp_over_ds': paired_ratio_bootstrap(dp_list, ds_list, iters=args.bootstrap_iters, seed=args.seed + 2),
        'sum_plain_decode_s': sum(x for x in dp_list if x and x > 0),
        'sum_spec_decode_s': sum(x for x in ds_list if x and x > 0),
    }
    if summary['sum_spec_decode_s'] > 0:
        summary['aggregate_decode_speed_ratio'] = summary['sum_plain_decode_s'] / summary['sum_spec_decode_s']
    else:
        summary['aggregate_decode_speed_ratio'] = None

    out = {'meta': meta, 'summary': summary, 'windows': rows}
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(out, indent=2), encoding='utf-8')
        print(f'wrote {args.out}', flush=True)
    print(json.dumps({'summary': summary}, indent=2), flush=True)


if __name__ == '__main__':
    main()
