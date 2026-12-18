# Code wikis (graphify)

Generated with graphify's AST pipeline (no LLM), direct UTF-8 output, and readable community names
(the top concepts by degree, e.g. `attn_mid,_gemv,_kc_step.md`, not `Community_43.md`):

```sh
python research/scripts/build_wiki.py --root . --out research/wiki/fork-0.3.0
# 1.1.4: check out the intel-1.1.4 branch in a throwaway worktree, then point --root at it
git worktree add --detach /tmp/kindi-114 intel-1.1.4
python research/scripts/build_wiki.py --root /tmp/kindi-114 --out research/wiki/upstream-1.1.4
git worktree remove --force /tmp/kindi-114
```

`build_wiki.py` patches `Path.write_text` to UTF-8 for the duration of graphify's `to_wiki()` call
(graphify writes with the default Windows code page otherwise) and builds the community labels.

| folder | what | size |
|---|---|---|
| `upstream-1.1.4/` | `ahtx/kindi` 1.1.4 (`intel-1.1.4` branch, commit `c5bc22d`): 225 code files, 6,275 nodes, 14,478 edges, 114 communities | 8.8 MB |
| `fork-0.3.0/` | this branch (0.3.0 base + fork work): 172 code files, 2,660 nodes, 4,885 edges, 101 communities | 3.2 MB |

Each folder has `wiki/index.md` (start here), one article per community (named by its top concepts) and
per god node, `GRAPH_REPORT.md` (audit trail) and `graph.json` (GraphRAG-ready).

Rebuilt 2026-12-18: all files are UTF-8 (em dashes and middle dots intact), no `Community N` files
remain, and every link in `index.md` resolves to an article.

Query a graph: `graphify query "how does the CPU GEMV work" --graph research/wiki/upstream-1.1.4/graph.json`
