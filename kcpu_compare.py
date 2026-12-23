"""
Bottom-line kernel comparison for the "we want it all" task.

Run from the repo root once kcpu_upstream.kc exists:
  git show upstream/main:kindi/kcpu.c > kcpu_upstream.kc
"""
from pathlib import Path
u = Path('kcpu_upstream.kc')
b = Path('kindi/kcpu.c')

# Tiny standalone checker that just reports what each file declares
# and what is missing / added / changed. No build, no lint.
import re, collections, sys

def nonempty(text):
    out = []
    for line in text.splitlines():
        s = line.strip()
        if not s or s.startswith('//'):
            continue
        if s.startswith('*') and s.endswith('*/'):
            continue
        if s.startswith('/*'):
            continue
        if s.endswith('*/'):
            continue
        out.append(s)
    return out

def sig_blocks(lines):
    """Return a list of (kind, text) where kind in {'N','C','O'} for
    non-comment / single-line comment / open comment / close comment.
    """
    out = []
    open_comment_depth = 0
    for s in lines:
        if not s:
            out.append(('N', s)); continue
        if s.startswith('//'):
            out.append(('C', s)); continue
        if s.startswith('/*') and (s.endswith('*/') or s.endswith('*/')) and s.count('/*') >= s.count('*/'):
            out.append(('C', s)); continue
        if s.startswith('/*'):
            out.append(('O', s)); open_comment_depth += 1; continue
        if '*/' in s:
            out.append(('C', s)); open_comment_depth -= 1; continue
        out.append(('N', s))
    return out

def heading_count(sigblocks):
    c = collections.Counter()
    for t, s in sigblocks:
        if t != 'N':
            continue
        m = re.match(r'^(static\s+)?(void|int|float|double|Mat|long long|size_t|uint8_t|uint16_t|int8_t|uint32_t|const)?[ \t]+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(([^)]*)\)', s)
        if not m:
            continue
        c[m.group(3)] += 1
    return c

uu = nonempty(u.read_text(encoding='utf-8'))
bb = nonempty(b.read_text(encoding='utf-8'))
usig = sig_blocks(uu)
bsig = sig_blocks(bb)
upcred = collections.Counter(heading_count(usig))
locred = collections.Counter(heading_count(bsig))

print('UPSTREAM non-comment/non-blank lines approx:', len(uu))
print('LOCAL   non-comment/non-blank lines approx:', len(bb))
print()
print('UPSTREAM function-like headings:')
for k,v in sorted(upcred.items()):
    print(f'  {v:>1}  {k}')
print()
print('LOCAL   function-like headings:')
for k,v in sorted(locred.items()):
    print(f'  {v:>1}  {k}')
print()
print('UPSTREAM only:')
for k in sorted(set(upcred) - set(locred)):
    print('  ', k)
print()
print('LOCAL only:')
for k in sorted(set(locred) - set(upcred)):
    print('  ', k)
print()
print('Same name, different count (divergent):')
for k in sorted(set(upcred) & set(locred)):
    if upcred[k] != locred[k]:
        print(f'  name={k} upstream_count={upcred[k]} local_count={locred[k]}')
print()
print('Same name, same count (likely same signature):')
same = [(k, upcred[k]) for k in sorted(set(upcred) & set(locred)) if upcred[k] == locred[k]]
for k,v in same:
    print(f'  {v}  {k}')
