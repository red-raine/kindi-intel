"""Build a graphify AST-only knowledge wiki with UTF-8 articles and readable community names.

    python research/scripts/build_wiki.py --root . --out research/wiki/fork-0.3.0
    python research/scripts/build_wiki.py --root <1.1.4 checkout> --out research/wiki/upstream-1.1.4

Uses graphify's own detect/extract/build/cluster/analyze/report/to_json/to_wiki, but:
  * writes every markdown file with encoding="utf-8" (graphify.wiki.to_wiki calls Path.write_text
    without an encoding, which falls back to cp1252 on Windows and corrupts em dashes);
  * names each community after its highest-degree meaningful concepts (e.g. "GGUF, Writer, quant")
    instead of "Community 0", so filenames and [[wiki links]] are readable.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

from graphify.analyze import _is_file_node, god_nodes, surprising_connections, suggest_questions
from graphify.build import build_from_json
from graphify.cluster import cluster, score_all
from graphify.detect import detect
from graphify.export import to_json
from graphify.extract import extract
from graphify.report import generate
from graphify.wiki import _safe_filename, to_wiki

GENERIC = {
    "object", "self", "cls", "str", "int", "float", "bool", "list", "dict", "set", "tuple",
    "None", "Any", "Optional", "Exception", "Callable", "Iterable", "Sequence", "Type",
}


def _label_ok(G, nid: str) -> bool:
    label = str(G.nodes[nid].get("label", nid)).strip()
    if not label or len(label) > 44 or label in GENERIC:
        return False
    if "\n" in label or len(label.split()) > 4:
        return False
    if _is_file_node(G, nid):
        return False
    return any(ch.isalnum() for ch in label)


def readable_labels(G, communities: dict[int, list[str]], gods: list[dict]) -> dict[int, str]:
    """One readable, unique name per community, built from its top concepts by degree."""
    degree = dict(G.degree())
    reserved = {_safe_filename(g["label"]).lower() for g in gods if g.get("label")}
    used: set[str] = set()
    labels: dict[int, str] = {}

    def safe(name: str) -> str:
        return _safe_filename(name).lower()

    def stem_of(nid: str) -> str:
        src = str(G.nodes[nid].get("source_file", ""))
        return Path(src.replace("\\", "/")).stem if src else ""

    for cid, nodes in sorted(communities.items(), key=lambda kv: -len(kv[1])):
        ranked = sorted(nodes, key=lambda n: (-degree.get(n, 0), str(G.nodes[n].get("label", n))))
        picks: list[str] = []
        for nid in ranked:
            if not _label_ok(G, nid):
                continue
            label = str(G.nodes[nid].get("label", nid)).strip()
            if label.endswith("()"):
                label = label[:-2]
            if label and label not in picks:
                picks.append(label)
            if len(picks) == 4:
                break
        # Small communities often need a file name to be distinguishable; the source stem is a
        # better second word than "(2)" when the top concept has the same name as another community.
        if len(picks) < 2:
            for nid in ranked:
                stem = stem_of(nid)
                if stem and stem not in picks:
                    picks.append(stem)
                if len(picks) >= 3:
                    break
        if not picks:
            # Isolate docstring/comment nodes: use file stem plus source line to keep them unique.
            for nid in ranked:
                stem = stem_of(nid)
                loc = str(G.nodes[nid].get("source_location", "")).strip()
                if stem:
                    name = ("%s %s" % (stem, loc)).strip() if loc else stem
                    if name not in picks:
                        picks.append(name)
                if len(picks) >= 3:
                    break
        if not picks:
            picks = ["Component" if cid == 0 else "Part"]

        # Start with the top three concepts; extend or suffix only if the name collides.
        name = ", ".join(picks[:3])
        if safe(name) in used or safe(name) in reserved:
            name = ", ".join(picks[:4]) if len(picks) > 3 else name
        k = 2
        base = name
        while safe(name) in used or safe(name) in reserved:
            name = "%s (%d)" % (base, k)
            k += 1
        used.add(safe(name))
        labels[cid] = name
    return labels


def build(root: Path, out: Path) -> dict:
    root = root.resolve()
    detected = detect(root)
    code_files = [Path(f) for f in detected["files"]["code"]]
    if not code_files:
        raise SystemExit("no code files found under %s" % root)

    result = extract(code_files)
    detection = {
        "files": {"code": [str(f) for f in code_files], "document": [], "paper": [], "image": []},
        "total_files": len(code_files),
        "total_words": detected.get("total_words", 0),
    }

    G = build_from_json(result)
    communities = cluster(G)
    cohesion = score_all(G, communities)
    gods = god_nodes(G)
    surprises = surprising_connections(G, communities)
    labels = readable_labels(G, communities, gods)
    questions = suggest_questions(G, communities, labels)

    out.mkdir(parents=True, exist_ok=True)
    report = generate(G, communities, cohesion, labels, gods, surprises, detection,
                      {"input": 0, "output": 0}, str(root), suggested_questions=questions)
    (out / "GRAPH_REPORT.md").write_text(report, encoding="utf-8", newline="\n")
    to_json(G, communities, str(out / "graph.json"))

    wiki_dir = out / "wiki"
    wiki_dir.mkdir(exist_ok=True)
    for old in wiki_dir.glob("*.md"):
        old.unlink()

    # graphify.wiki.to_wiki writes with Path.write_text(article) - no encoding. Patch it to UTF-8
    # for the duration of the call so em dashes and middle dots survive on Windows.
    original = Path.write_text

    def _utf8_write_text(self, data, encoding=None, errors=None, newline=None):
        return original(self, data, encoding="utf-8", errors=errors, newline=newline)

    Path.write_text = _utf8_write_text
    try:
        count = to_wiki(G, communities, wiki_dir, community_labels=labels,
                        cohesion=cohesion, god_nodes_data=gods)
    finally:
        Path.write_text = original

    return dict(root=str(root), files=len(code_files), nodes=G.number_of_nodes(),
                edges=G.number_of_edges(), communities=len(communities), articles=count)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="source tree to scan")
    ap.add_argument("--out", required=True, help="wiki output folder (graph.json, GRAPH_REPORT.md, wiki/)")
    args = ap.parse_args(argv)
    stats = build(Path(args.root), Path(args.out))
    print("built %(nodes)d nodes, %(edges)d edges, %(communities)d communities, %(articles)d articles "
          "from %(files)d files -> %(root)s" % stats)
    return 0


if __name__ == "__main__":
    sys.exit(main())
