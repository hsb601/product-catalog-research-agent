"""Product Catalog Research Agent.

A small LangGraph agent that answers product-catalog questions and maintains a
shortlist/cart across turns. Runs fully offline with a deterministic router;
an LLM is optional (see llm.py) and never required.
"""
from __future__ import annotations

import json, math, os, re, sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Annotated, Any, Optional, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent.parent
CATALOG_PATH = Path(os.environ.get("CATALOG_PATH", ROOT / "catalog.json"))

# ---------------------------------------------------------------- catalog ---
def load_catalog(path: Path = CATALOG_PATH) -> list[dict]:
    with open(path) as f:
        return json.load(f)

CATALOG = load_catalog()
BY_ID = {p["id"]: p for p in CATALOG}

# ------------------------------------------------------- text normalisation -
SYNONYMS = {
    "oatmeal": "oats", "porridge": "oats", "headphones": "headphone",
    "earbuds": "earbud", "sanitising": "sanitizer", "organiser": "organizer",
    "moisturiser": "moisturizer", "litres": "l", "litre": "l",
    "centimetres": "cm", "metre": "m", "kilograms": "kg", "kilo": "kg",
    "half": "0.5", "quarter": "0.25",
}
UNIT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(kg|g|ml|l|cm|m)\b")

def _unit_tokens(text: str) -> list[str]:
    """Normalise quantities so 500g == 0.5kg and 1000ml == 1L match."""
    out = []
    for num, unit in UNIT_RE.findall(text.lower()):
        v = float(num)
        if unit == "g":
            out += [f"{v/1000:g}kg", f"{v:g}g"]
        elif unit == "kg":
            out += [f"{v:g}kg", f"{v*1000:g}g"]
        elif unit == "ml":
            out += [f"{v/1000:g}l", f"{v:g}ml"]
        elif unit == "l":
            out += [f"{v:g}l", f"{v*1000:g}ml"]
        elif unit == "cm":
            out += [f"{v:g}cm", f"{v/100:g}m"]
        elif unit == "m":
            out += [f"{v:g}m", f"{v*100:g}cm"]
    return out

def tokenize(text: str) -> list[str]:
    text = text.lower()
    toks = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text)
    toks = [SYNONYMS.get(t, t) for t in toks]
    toks = [t[:-1] if len(t) > 3 and t.endswith("s") else t for t in toks]
    return toks + _unit_tokens(text)

def doc_text(p: dict) -> str:
    specs = " ".join(f"{k} {v}" for k, v in (p.get("specs") or {}).items())
    return f"{p['name']} {p['name']} {p['category']} {p['description']} {specs}"

DOC_TOKENS = {p["id"]: tokenize(doc_text(p)) for p in CATALOG}
DF = Counter(t for toks in DOC_TOKENS.values() for t in set(toks))
AVG_LEN = sum(len(t) for t in DOC_TOKENS.values()) / max(len(DOC_TOKENS), 1)

def _idf(t: str) -> float:
    return math.log(1 + (len(CATALOG) - DF.get(t, 0) + 0.5) / (DF.get(t, 0) + 0.5))

# ------------------------------------------------------------- hybrid search -
class SearchFilters(BaseModel):
    """Optional hard filters applied in code after ranking."""
    max_price: Optional[float] = Field(None, description="Maximum price (RM)")
    min_price: Optional[float] = Field(None, description="Minimum price (RM)")
    category: Optional[str] = Field(None, description="Exact category, case-insensitive")
    in_stock_only: bool = Field(False, description="Exclude stock == 0")

def _bm25(query_tokens: list[str]) -> dict[str, float]:
    scores: dict[str, float] = defaultdict(float)
    k1, b = 1.5, 0.75
    for pid, toks in DOC_TOKENS.items():
        tf = Counter(toks)
        for t in set(query_tokens):
            if t in tf:
                denom = tf[t] + k1 * (1 - b + b * len(toks) / AVG_LEN)
                scores[pid] += _idf(t) * tf[t] * (k1 + 1) / denom
    return scores

def _tfidf_cosine(query_tokens: list[str]) -> dict[str, float]:
    """Local TF-IDF 'embedding' vectors — offline stand-in for dense vectors.

    Same interface a hosted embedding model would fill (text -> vector ->
    cosine), so swapping in real embeddings touches only this function.
    """
    q = Counter(query_tokens)
    qv = {t: c * _idf(t) for t, c in q.items()}
    qn = math.sqrt(sum(v * v for v in qv.values())) or 1.0
    scores = {}
    for pid, toks in DOC_TOKENS.items():
        tf = Counter(toks)
        dot = sum(qv[t] * tf.get(t, 0) * _idf(t) for t in qv)
        dn = math.sqrt(sum((c * _idf(t)) ** 2 for t, c in tf.items())) or 1.0
        if dot:
            scores[pid] = dot / (qn * dn)
    return scores

def _rrf(rankings: list[dict[str, float]], k: int = 60) -> dict[str, float]:
    fused: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, pid in enumerate(sorted(ranking, key=ranking.get, reverse=True), 1):
            fused[pid] += 1.0 / (k + rank)
    return fused

def search_catalog(query: str, filters: Optional[SearchFilters] = None,
                   limit: int = 5) -> list[dict]:
    """Search the catalog with hybrid BM25 + TF-IDF-vector retrieval (RRF merge).

    Args:
        query: Free-text product query, e.g. "basmati rice 0.5kg".
        filters: Optional price/category/in-stock hard filters.
        limit: Maximum results to return.
    Returns:
        Ranked list of {id, name, category, price, stock, score}.
    """
    filters = filters or SearchFilters()
    qt = tokenize(query)
    fused = _rrf([_bm25(qt), _tfidf_cosine(qt)])
    results = []
    for pid, score in sorted(fused.items(), key=lambda kv: kv[1], reverse=True):
        p = BY_ID[pid]
        if filters.max_price is not None and p["price"] > filters.max_price: continue
        if filters.min_price is not None and p["price"] < filters.min_price: continue
        if filters.category and p["category"].lower() != filters.category.lower(): continue
        if filters.in_stock_only and p["stock"] <= 0: continue
        results.append({"id": p["id"], "name": p["name"], "category": p["category"],
                        "price": p["price"], "stock": p["stock"],
                        "score": round(score, 5)})
        if len(results) >= limit: break
    return results

def get_product(product_id: str) -> Optional[dict]:
    """Return full details for one product id, or None if it does not exist."""
    return BY_ID.get(product_id.upper())

def add_to_shortlist(shortlist: dict, product_id: str, quantity: int = 1) -> dict:
    """Validate and add a product to the shortlist, merging quantities.

    Raises ValueError if the product does not exist, quantity < 1, or the
    requested total exceeds available stock.
    """
    p = get_product(product_id)
    if p is None:
        raise ValueError(f"Product {product_id} does not exist.")
    if quantity < 1:
        raise ValueError("Quantity must be at least 1.")
    new_total = shortlist.get(p["id"], 0) + quantity
    if new_total > p["stock"]:
        raise ValueError(
            f"Only {p['stock']} x {p['name']} in stock; "
            f"shortlist would hold {new_total}.")
    return {p["id"]: new_total}

def view_shortlist(shortlist: dict) -> dict:
    """Return shortlist items with quantities, line totals and grand total."""
    items, total = [], 0.0
    for pid, qty in sorted(shortlist.items()):
        p = BY_ID[pid]
        line = round(p["price"] * qty, 2)
        total += line
        items.append({"id": pid, "name": p["name"], "quantity": qty,
                      "unit_price": p["price"], "line_total": line})
    return {"items": items, "total": round(total, 2)}

# ------------------------------------------------------------------- state --
def merge_shortlist(old: dict, new: dict) -> dict:
    """Custom reducer: quantities for the same product merge (sum), never replace."""
    merged = dict(old or {})
    for pid, qty in (new or {}).items():
        merged[pid] = merged.get(pid, 0) + qty
    return merged

class AgentState(TypedDict, total=False):
    messages: Annotated[list[dict], lambda a, b: (a or []) + (b or [])]
    shortlist: Annotated[dict, merge_shortlist]
    retrieval_results: list[dict]
    intent: str
    plan: list[dict]          # tool calls decided by the router
    decisions: list[str]      # visible decision log for this turn
    pending_clarification: Optional[dict]
    response: str

# ------------------------------------------------------------------ router --
ADD_RE = re.compile(r"\badd\b(.+)", re.I)
QTY_RE = re.compile(r"(\d+)\s*(?:x\s*)?(.+?)(?=\s+and\s+\d|\s*$)", re.I)
PRICE_RE = re.compile(r"(?:under|below|max|less than)\s*(?:rm\s*)?(\d+(?:\.\d+)?)", re.I)
CATEGORIES = sorted({p["category"] for p in CATALOG})

def _parse_filters(text: str) -> SearchFilters:
    f = SearchFilters()
    m = PRICE_RE.search(text)
    if m: f.max_price = float(m.group(1))
    for c in CATEGORIES:
        if c.lower() in text.lower(): f.category = c
    if re.search(r"in stock|available", text, re.I): f.in_stock_only = True
    return f

def _resolve(query: str) -> tuple[Optional[dict], list[dict]]:
    """Resolve a name/id to one product; return (product, candidates).

    Ambiguous when the top two in-stock matches score within 8% of each other
    and neither is an exact name/id match — caller must clarify, not guess.
    """
    q = query.strip(" .")
    exact = get_product(q) or next(
        (p for p in CATALOG if p["name"].lower() == q.lower()), None)
    if exact:
        return exact, []
    hits = search_catalog(q, SearchFilters(in_stock_only=True), limit=5)
    if not hits:
        return None, []
    if len(hits) > 1 and hits[1]["score"] >= 0.92 * hits[0]["score"]:
        return None, hits
    return BY_ID[hits[0]["id"]], hits

def router_node(state: AgentState) -> dict:
    """Planner: classify intent deterministically and plan tool calls."""
    text = state["messages"][-1]["content"].strip()
    low = text.lower()
    decisions, plan, intent = [], [], "search"
    if re.search(r"\b(shortlist|cart|basket|total)\b", low) and "add" not in low:
        intent, plan = "view_shortlist", [{"tool": "view_shortlist", "args": {}}]
    elif ADD_RE.search(low):
        intent = "add"
        rest = ADD_RE.search(text).group(1).strip()
        parts = QTY_RE.findall(rest) if re.search(r"\d", rest) else []
        # Batch form: "add 5 Basmati Rice 1kg and 3 Rolled Oats 500g"
        if len(parts) >= 2 or (parts and parts[0][1].strip()):
            for qty, name in parts:
                plan.append({"tool": "add_to_shortlist",
                             "args": {"query": name.strip(" ,"), "quantity": int(qty)}})
        else:
            plan.append({"tool": "add_to_shortlist",
                         "args": {"query": rest, "quantity": 1}})
    elif re.search(r"\b(details?|specs?|about)\b", low) and re.search(r"\bP\d{3}\b", text, re.I):
        intent = "get_product"
        plan = [{"tool": "get_product",
                 "args": {"product_id": re.search(r"\bP\d{3}\b", text, re.I).group(0)}}]
    else:
        query = re.sub(r"^(find|search|show|looking for|do you have|i need|i want)\s+",
                       "", low).strip(" ?")
        plan = [{"tool": "search_catalog",
                 "args": {"query": query, "filters": _parse_filters(text).model_dump()}}]
    decisions.append(f"router: intent={intent} plan={[p['tool'] for p in plan]}")
    return {"intent": intent, "plan": plan, "decisions": decisions,
            "pending_clarification": None, "retrieval_results": []}

# ------------------------------------------------------------------- tools --
def tools_node(state: AgentState) -> dict:
    """Execute planned tool calls; pause with interrupt() when ambiguous."""
    shortlist_delta: dict = {}
    results, decisions, notes = [], list(state.get("decisions", [])), []
    current = dict(state.get("shortlist", {}))
    for call in state["plan"]:
        tool, args = call["tool"], call["args"]
        if tool == "search_catalog":
            results = search_catalog(args["query"],
                                     SearchFilters(**args["filters"]), limit=5)
            decisions.append(f"tool search_catalog({args['query']!r}) -> "
                             f"{[r['id'] for r in results]}")
        elif tool == "get_product":
            p = get_product(args["product_id"])
            results = [p] if p else []
            decisions.append(f"tool get_product({args['product_id']}) -> "
                             f"{'found' if p else 'not found'}")
            if not p: notes.append(f"No product with id {args['product_id']}.")
        elif tool == "view_shortlist":
            decisions.append("tool view_shortlist()")
        elif tool == "add_to_shortlist":
            product, candidates = _resolve(args["query"])
            if product is None and candidates:
                decisions.append(f"ambiguous add {args['query']!r}: "
                                 f"{[c['id'] for c in candidates]} -> clarifying")
                choice = interrupt({
                    "question": f"Which one did you mean by '{args['query']}'?",
                    "options": candidates})
                product = _pick(choice, candidates)
                if product is None:
                    notes.append("Could not match that choice; nothing added.")
                    continue
                decisions.append(f"clarification resolved -> {product['id']}")
            if product is None:
                notes.append(f"No in-stock match for '{args['query']}'. Nothing added.")
                decisions.append(f"add {args['query']!r}: no match")
                continue
            try:
                delta = add_to_shortlist({**current, **shortlist_delta},
                                         product["id"], args["quantity"])
                # reducer sums, so pass only the increment
                shortlist_delta[product["id"]] = \
                    shortlist_delta.get(product["id"], 0) + args["quantity"]
                notes.append(f"Added {args['quantity']} x {product['name']} "
                             f"({product['id']}) @ RM{product['price']:.2f}.")
                decisions.append(f"tool add_to_shortlist({product['id']}, "
                                 f"{args['quantity']}) -> ok")
            except ValueError as e:
                notes.append(str(e))
                decisions.append(f"tool add_to_shortlist({product['id']}) -> error: {e}")
    return {"shortlist": shortlist_delta, "retrieval_results": results,
            "decisions": decisions, "response": "\n".join(notes)}

def _pick(choice: Any, candidates: list[dict]) -> Optional[dict]:
    """Map a clarification reply (number, id, or name) to a candidate."""
    s = str(choice).strip().lower()
    if s.isdigit() and 1 <= int(s) <= len(candidates):
        return BY_ID[candidates[int(s) - 1]["id"]]
    for c in candidates:
        if s in (c["id"].lower(), c["name"].lower()) or s in c["name"].lower():
            return BY_ID[c["id"]]
    return None

# ----------------------------------------------------------------- respond --
def respond_node(state: AgentState) -> dict:
    """Compose the final answer from tool results and shortlist state."""
    intent, notes = state["intent"], state.get("response", "")
    lines = [notes] if notes else []
    if intent == "search":
        hits = state.get("retrieval_results", [])
        if not hits:
            lines.append("No matching products found. Try a broader term, "
                         "or remove price/category filters.")
        else:
            lines.append("Top matches:")
            for r in hits:
                stock = f"{r['stock']} in stock" if r["stock"] else "OUT OF STOCK"
                lines.append(f"  {r['id']}  {r['name']} — RM{r['price']:.2f} ({stock})")
    elif intent == "get_product" and state.get("retrieval_results"):
        p = state["retrieval_results"][0]
        specs = ", ".join(f"{k}: {v}" for k, v in (p["specs"] or {}).items()) or "not listed"
        lines.append(f"{p['id']} {p['name']} ({p['category']}) — RM{p['price']:.2f}, "
                     f"stock {p['stock']}\n  {p['description']}\n  Specs: {specs}")
    if intent in ("add", "view_shortlist"):
        view = view_shortlist(state.get("shortlist", {}))
        if view["items"]:
            lines.append("Shortlist:")
            for i in view["items"]:
                lines.append(f"  {i['id']}  {i['name']} x{i['quantity']} "
                             f"= RM{i['line_total']:.2f}")
            lines.append(f"  Total: RM{view['total']:.2f}")
        else:
            lines.append("Your shortlist is empty.")
    text = "\n".join(lines)
    return {"response": text,
            "messages": [{"role": "assistant", "content": text}]}

def build_graph():
    g = StateGraph(AgentState)
    g.add_node("router", router_node)
    g.add_node("tools", tools_node)
    g.add_node("respond", respond_node)
    g.add_edge(START, "router")
    g.add_edge("router", "tools")
    g.add_edge("tools", "respond")
    g.add_edge("respond", END)
    # MemorySaver checkpointer: shortlist + history persist across turns
    # within a session (thread_id). Swap for SqliteSaver for durability.
    return g.compile(checkpointer=MemorySaver())

# --------------------------------------------------------------------- CLI --
def run_turn(graph, text: str, thread_id: str = "cli", verbose: bool = False,
             input_fn=input) -> str:
    cfg = {"configurable": {"thread_id": thread_id}}
    result = graph.invoke({"messages": [{"role": "user", "content": text}]}, cfg)
    while "__interrupt__" in result:  # human-in-the-loop clarification
        payload = result["__interrupt__"][0].value
        print(payload["question"])
        for i, o in enumerate(payload["options"], 1):
            print(f"  {i}. {o['id']} {o['name']} — RM{o['price']:.2f} "
                  f"({o['stock']} in stock)")
        choice = input_fn("Reply with number, id, or name: ")
        result = graph.invoke(Command(resume=choice), cfg)
    if verbose:
        for d in result.get("decisions", []):
            print(f"  [decision] {d}", file=sys.stderr)
    return result["response"]

def main() -> None:
    verbose = "--verbose" in sys.argv
    graph = build_graph()
    print("Product Catalog Research Agent (type 'quit' to exit)")
    print("Try: 'find basmati rice', 'add 2 Basmati Rice 1kg', 'show shortlist'")
    while True:
        try:
            text = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if text.lower() in ("quit", "exit", ""):
            if text: break
            continue
        print(run_turn(graph, text, verbose=verbose))

if __name__ == "__main__":
    main()
