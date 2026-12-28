import sys, unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from agent import (SearchFilters, add_to_shortlist, build_graph,  # noqa: E402
                   merge_shortlist, run_turn, search_catalog, view_shortlist)

class TestSearch(unittest.TestCase):
    def test_unit_normalisation(self):
        ids = [r["id"] for r in search_catalog("basmati rice 0.5kg", limit=5)]
        self.assertTrue({"P002", "P003"} & set(ids))
    def test_filters(self):
        hits = search_catalog("rice", SearchFilters(max_price=16), limit=10)
        self.assertTrue(all(h["price"] <= 16 for h in hits))
    def test_in_stock_filter(self):
        hits = search_catalog("coffee beans arabica",
                              SearchFilters(in_stock_only=True), limit=5)
        self.assertNotIn("P087", [h["id"] for h in hits])

class TestShortlist(unittest.TestCase):
    def test_reducer_merges(self):
        self.assertEqual(merge_shortlist({"P001": 2}, {"P001": 3}), {"P001": 5})
    def test_stock_validation(self):
        with self.assertRaises(ValueError):
            add_to_shortlist({}, "P003", 1)  # out of stock
        with self.assertRaises(ValueError):
            add_to_shortlist({}, "P999", 1)  # does not exist
    def test_total(self):
        v = view_shortlist({"P001": 2})
        self.assertEqual(v["total"], 37.8)

class TestGraph(unittest.TestCase):
    def test_state_across_turns_merges(self):
        g = build_graph()
        run_turn(g, "add 2 Basmati Rice 1kg", thread_id="t1")
        out = run_turn(g, "add 3 Basmati Rice 1kg", thread_id="t1")
        self.assertIn("x5", out)
    def test_batch_add(self):
        g = build_graph()
        out = run_turn(g, "add 5 Basmati Rice 1kg and 3 Rolled Oats 500g",
                       thread_id="t2")
        self.assertIn("x5", out); self.assertIn("x3", out)
    def test_ambiguous_clarifies(self):
        g = build_graph()
        out = run_turn(g, "add greek yogurt", thread_id="t3",
                       input_fn=lambda prompt="": "1")
        self.assertIn("Added 1 x Greek Yogurt", out)
    def test_error_graceful(self):
        g = build_graph()
        out = run_turn(g, "add 1 Basmati Rice 0.5kg", thread_id="t4")
        self.assertIn("stock", out.lower())

if __name__ == "__main__":
    unittest.main()
