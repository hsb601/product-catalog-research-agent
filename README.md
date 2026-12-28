# Product Catalog Research Agent

A small LangGraph agent that answers product-catalog questions in a CLI and
maintains a shortlist/cart across conversation turns. It searches a messy
catalog (~100 products: near-duplicates, inconsistent units such as `500g`
vs `0.5kg`, missing spec fields), clarifies instead of guessing when a
request is ambiguous, and validates stock before adding anything.

No API key is required: routing, retrieval, and all money/stock logic are
deterministic code. An LLM is optional and can only rephrase the final
answer (see *Deterministic vs LLM* below).

## Demo video

▶ **[Watch the 70-second demo](https://htmlpreview.github.io/?https://github.com/hsb601/product-catalog-research-agent/blob/main/demo.html)**
— ambiguous search → clarification, shortlist quantities merging across
turns, out-of-stock error handling, and the golden-set evaluation
(hit@5 = 1.00), recorded from the actual CLI output. The player is a
self-contained [`demo.html`](demo.html) in this repo (video embedded, no
external assets); transcripts of the same scenarios are under *Demo*
below.

## Quick start

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python src/agent.py            # interactive CLI
python src/agent.py --verbose  # also prints the decision log per turn
python eval/run_eval.py        # golden-set retrieval evaluation
python -m unittest discover -s tests
```

Example commands:

```text
find basmati rice
find rice under 16
add greek yogurt
add 2 Basmati Rice 1kg
add 5 Basmati Rice 1kg and 3 Rolled Oats 500g
details P021
show shortlist
```

Optional LLM rephrasing (never required):

```bash
export OPENAI_API_KEY=...        # optional
export OPENAI_MODEL=gpt-4o-mini  # optional
```

`catalog.json` is a sample catalog generated to the project schema by
`src/generate_catalog.py` (102 products; fields `id, name, category,
description, price, specs, stock`). Point `CATALOG_PATH` at another file
with the same schema to use a different catalog.

## Architecture

```text
                 ┌────────────┐   plan (tool calls)   ┌────────────┐
 user turn ────► │   router   │ ────────────────────► │   tools    │
                 │  (planner) │                       │  execute   │
                 └────────────┘                       └─────┬──────┘
                                                            │ results
                 ┌────────────┐   response            ┌─────▼──────┐
                 │  respond   │ ◄──────────────────── │  clarify?  │
                 └────────────┘                       │ interrupt()│
                                                      └────────────┘
        State (TypedDict, checkpointer-persisted per thread_id):
          messages · shortlist {product_id: qty} · retrieval_results
          intent · plan · decisions (visible log) · response
```

- **Graph (LangGraph, 3 nodes):** `router → tools → respond`, compiled with
  a `MemorySaver` checkpointer, so state persists across turns in a session.
- **Typed state:** `AgentState` (TypedDict). `shortlist` uses a **custom
  reducer** that sums quantities per product, so adding the same product in
  later turns merges instead of replacing.
- **Tools** (typed signatures + docstrings in `src/agent.py`):
  `search_catalog(query, filters)` → id/name/price/stock;
  `get_product(product_id)`; `add_to_shortlist(product_id, quantity)`
  (validates existence and stock, raises on violation);
  `view_shortlist()` → items, quantities, total.
- **Hybrid search:** BM25 (lexical) + TF-IDF cosine vectors (semantic-ish),
  merged with Reciprocal Rank Fusion. Price/category/in-stock filters are
  hard filters applied in code after ranking.
- **Unit normalisation:** quantities are indexed in both forms
  (`500g` ⇄ `0.5kg`, `1000ml` ⇄ `1L`, `100cm` ⇄ `1m`), plus a small synonym
  map (`oatmeal→oats`, `organiser→organizer`, …), so messy catalog entries
  and messy queries meet in the middle.
- **Ambiguity → human-in-the-loop:** when adding, if the top two in-stock
  matches score within 8% and neither is an exact name/id match, the tools
  node calls LangGraph `interrupt()` with the options and resumes with the
  user's pick (`Command(resume=...)`). It never guesses between
  near-duplicates.
- **Batch adds:** `add 5 Basmati Rice 1kg and 3 Rolled Oats 500g` plans two
  tool calls in one turn; quantities merge through the reducer.
- **Decision visibility:** every turn records router intent, planned tools,
  tool results, and clarification events; `--verbose` prints them.

## Deterministic vs LLM — and why

Catalog Q&A with a cart is mostly *state and arithmetic*: which product,
how many, is it in stock, what is the total. Those must be exact and
auditable, so they are code. An LLM router would add latency, cost, a key
requirement, and non-determinism for intent classes that a small grammar
covers well (`add …`, `find …`, `show shortlist`, `details P021`).

Where an LLM genuinely helps is open-ended phrasing. `src/llm.py` therefore
allows optional rephrasing of the final answer only, with ids/prices/totals
pinned, and any failure falls back to the deterministic text. A natural next
step is an LLM *fallback* router for utterances the grammar misses, keeping
tool execution and validation deterministic.

## Evaluation

`eval/run_eval.py` runs a 17-query golden set (exact, unit-normalisation,
fuzzy/semantic, ambiguous, price/category/stock filters, no-match) against
`search_catalog`:

```text
hit@1 = 14/15 = 0.93
hit@5 = 15/15 = 1.00
(no-match queries correctly return no results)
```

### Failure cases found

1. **Vague semantic query ranks a wrong neighbour first.**
   `"something to carry water on a hike"` returns the travel duffel (P075)
   at rank 1; the water bottles (P077/P078) are ranks 2–3. TF-IDF has no
   real notion of "carry water". *Improvement:* swap the TF-IDF vectors for
   dense embeddings (the interface is already text→vector→cosine), and/or
   add a lightweight cross-encoder reranker over the fused top-k.
2. **Lexical overlap pollutes results.**
   `"coffee beans"` also surfaces the drip coffee maker (P043) in the top 3
   because "coffee" matches strongly. *Improvement:* field-weighted scoring
   (name > description), phrase/bigram features, or a category prior when
   the query contains a product-type noun.
3. **Near-duplicate ordering is arbitrary.**
   `"greek yogurt"` ranks the `0.5kg` tub above the `500g` tub purely on
   token statistics. For search that is harmless; for *adding* it would be
   a wrong guess, which is why adds go through clarification instead.
   *Improvement:* canonicalise duplicates at ingestion (same normalised
   name+quantity) and keep one listing with aliases.

## Demo transcripts

Ambiguous request → clarification (no guessing):

```text
you> add greek yogurt
Which one did you mean by 'greek yogurt'?
  1. P013 Greek Yogurt 0.5kg — RM11.50 (18 in stock)
  2. P012 Greek Yogurt 500g — RM11.90 (24 in stock)
Reply with number, id, or name: 1
Added 1 x Greek Yogurt 0.5kg (P013) @ RM11.50.
Shortlist:
  P013  Greek Yogurt 0.5kg x1 = RM11.50
  Total: RM11.50
```

State across turns, quantities merge (+ batch add):

```text
you> add 2 Basmati Rice 1kg
Added 2 x Basmati Rice 1kg (P001) @ RM18.90.
...
you> add 3 Basmati Rice 1kg
Added 3 x Basmati Rice 1kg (P001) @ RM18.90.
Shortlist:
  P001  Basmati Rice 1kg x5 = RM94.50
  ...
you> add 5 Basmati Rice 1kg and 3 Rolled Oats 500g
Added 5 x Basmati Rice 1kg (P001) @ RM18.90.
Added 3 x Rolled Oats 500g (P006) @ RM9.90.
Shortlist:
  P001  Basmati Rice 1kg x10 = RM189.00
  P006  Rolled Oats 500g x3 = RM29.70
  ...
```

Error case handled gracefully (out of stock, shortlist unchanged):

```text
you> add 1 Basmati Rice 0.5kg
Only 0 x Basmati Rice 0.5kg in stock; shortlist would hold 1.
Shortlist: ... (unchanged)
```

## Design decisions & trade-offs

- **TF-IDF vectors instead of hosted embeddings:** zero keys, zero network,
  fully reproducible eval. Weaker semantics (failure case 1); the seam for
  real embeddings is one function.
- **RRF merge instead of score blending:** BM25 and cosine scores are not
  comparable; rank fusion avoids fragile normalisation.
- **Clarify on add, not on search:** search can show near-duplicates side
  by side; adding the wrong one is a state error, so that is where the
  human-in-the-loop interrupt lives.
- **In-memory checkpointer:** simplest correct session persistence;
  `SqliteSaver` is a drop-in for durability across restarts.
- **Grammar router:** predictable and testable; brittle to free-form
  phrasing outside its patterns (see Limitations).

## Limitations & next steps

- Router grammar covers common phrasings only; add an LLM fallback router
  for unmatched utterances, keeping execution deterministic.
- No remove/update-quantity or checkout flow; shortlist is add + view.
- Prices are single-currency (RM) floats; money should be integer cents in
  production.
- Catalog is loaded once at startup; no live inventory updates.
- Dense embeddings + reranker for semantic queries; duplicate
  canonicalisation at ingestion; persistent checkpointer; streaming tokens
  if an LLM response layer is enabled.

## Layout

```text
catalog.json            sample catalog (102 products, intentionally messy)
requirements.txt
src/agent.py            graph, tools, hybrid search, CLI
src/llm.py              optional LLM rephrasing hook
src/generate_catalog.py sample catalog generator
eval/run_eval.py        golden-set evaluation (hit@k)
tests/test_agent.py     unit + graph tests (10 tests)
```
