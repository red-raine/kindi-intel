# Code wikis (graphify)

Generated with graphify's AST pipeline (no LLM), so they can be rebuilt by anyone:

```sh
# 1.1.4 (new upstream release), from the intel-1.1.4 worktree
python -c "from graphify.watch import _rebuild_code; _rebuild_code(__import__('pathlib').Path('.'))"
# then graphify.wiki.to_wiki(...) for the articles (graphify-out/wiki/)
```

| folder | what | size |
|---|---|---|
| `upstream-1.1.4/` | `ahtx/kindi` 1.1.4 (`intel-1.1.4` branch, commit `c5bc22d`): 225 code files, 6,275 nodes, 14,478 edges, 114 communities | 8.8 MB |
| `fork-0.3.0/` | this branch (0.3.0 base + fork work): 172 code files, 2,647 nodes, 4,863 edges, 101 communities | 3.2 MB |

Each folder has `wiki/index.md` (start here), one article per community and per god node,
`GRAPH_REPORT.md` (audit trail) and `graph.json` (GraphRAG-ready).

Note: the article text on Windows has a UTF-8/cp1252 dash glitch (`—` shows as a replacement
character) because graphify's `to_wiki` writes with the default text encoding. Re-run on Linux
or patch `to_wiki` to pass `encoding="utf-8"` to get clean dashes.

Query a graph: `graphify query "how does the CPU GEMV work" --graph research/wiki/upstream-1.1.4/graph.json`
