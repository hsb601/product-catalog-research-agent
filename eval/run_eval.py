"""Golden-set evaluation for hybrid catalog search.

Run:  python eval/run_eval.py
Reports hit@1 / hit@5 and lists failures. Expected ids refer to catalog.json.
"""
import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from agent import SearchFilters, search_catalog  # noqa: E402

GOLDEN = [
 # exact / unit-normalisation
 {"q": "Basmati Rice 1kg", "expect": ["P001"], "kind": "exact"},
 {"q": "basmati rice 0.5kg", "expect": ["P002", "P003"], "kind": "unit 0.5kg=500g"},
 {"q": "almond milk 1000ml", "expect": ["P009", "P010"], "kind": "unit ml=L"},
 {"q": "usb-c cable 100cm", "expect": ["P028", "P029"], "kind": "unit cm=m"},
 {"q": "electric kettle 1700ml", "expect": ["P039", "P040"], "kind": "unit"},
 # fuzzy / semantic
 {"q": "oatmeal for breakfast porridge", "expect": ["P006", "P007", "P008"], "kind": "semantic"},
 {"q": "noise cancelling headphones", "expect": ["P021", "P022"], "kind": "semantic"},
 {"q": "dairy free milk for coffee", "expect": ["P009", "P010", "P011"], "kind": "semantic"},
 {"q": "something to carry water on a hike", "expect": ["P077", "P078"], "kind": "semantic-hard"},
 {"q": "whey protein chocolate", "expect": ["P054", "P055"], "kind": "fuzzy"},
 # ambiguous (either near-duplicate acceptable at search level; agent clarifies on add)
 {"q": "greek yogurt", "expect": ["P012", "P013"], "kind": "ambiguous"},
 {"q": "olive oil", "expect": ["P016", "P017"], "kind": "ambiguous"},
 # filters
 {"q": "rice", "filters": {"max_price": 16}, "expect": ["P002", "P003", "P004", "P005"], "kind": "filter-price"},
 {"q": "headphones", "filters": {"category": "Electronics", "in_stock_only": True},
  "expect": ["P021", "P022"], "kind": "filter-category"},
 {"q": "coffee beans", "filters": {"in_stock_only": True}, "expect": ["P086"], "kind": "filter-stock"},
 # no match
 {"q": "industrial forklift diesel", "expect": [], "kind": "no-match"},
 {"q": "quantum flux capacitor", "expect": [], "kind": "no-match"},
]

def main(k=5):
    hits1 = hitsk = scored = 0
    failures = []
    for case in GOLDEN:
        f = SearchFilters(**case.get("filters", {}))
        got = [r["id"] for r in search_catalog(case["q"], f, limit=k)]
        if not case["expect"]:  # no-match: pass if top score is weak/absent
            ok = not got
            print(f"[{'PASS' if ok else 'FAIL'}] {case['kind']:16} {case['q']!r} -> {got}")
            if not ok: failures.append((case, got))
            continue
        scored += 1
        h1, hk = got[:1] and got[0] in case["expect"], bool(set(got) & set(case["expect"]))
        hits1 += bool(h1); hitsk += hk
        print(f"[{'PASS' if hk else 'FAIL'}] {case['kind']:16} {case['q']!r} "
              f"expect {case['expect']} got {got}")
        if not hk: failures.append((case, got))
    print(f"\nhit@1 = {hits1}/{scored} = {hits1/scored:.2f}")
    print(f"hit@{k} = {hitsk}/{scored} = {hitsk/scored:.2f}")
    if failures:
        print("\nFailures:")
        for case, got in failures:
            print(f"  {case['q']!r} ({case['kind']}) expected {case['expect']}, got {got}")

if __name__ == "__main__":
    main()
