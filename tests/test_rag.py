import io
import json
import os
from unittest.mock import Mock, patch
import unittest
from rag import Search, load_chunks, ROOT, evidence_only, citations_valid, evaluate, api_generate

class RagTests(unittest.TestCase):
    def setUp(self):
        self.search = Search(load_chunks(ROOT / "policies"))

    def test_ids_unique(self):
        self.assertEqual(len({c.id for c in self.search.chunks}), 7)

    def test_expected_retrieval(self):
        hits = self.search.retrieve("security incident escalation")
        self.assertEqual(hits[0][0].id, "security:incident-escalation")
        self.assertIn("[security:incident-escalation]", evidence_only(hits))

    def test_abstains(self):
        hits = self.search.retrieve("weather London")
        self.assertFalse(hits)
        self.assertIn("Insufficient evidence", evidence_only(hits))

    def test_citations(self):
        hits = self.search.retrieve("unopened return window")
        self.assertTrue(citations_valid("30 days [returns:return-window]", hits))
        self.assertFalse(citations_valid("30 days [fake:policy]", hits))
        self.assertFalse(citations_valid("30 days", hits))

    def test_generator_with_mock_provider_and_citation_fallback(self):
        hits = self.search.retrieve("unopened item return window")
        opener = Mock()
        opener.open.return_value = io.BytesIO(json.dumps(
            {"choices":[{"message":{"content":"30 days [returns:return-window]"}}]}).encode())
        with patch.dict(os.environ, {"RAG_API_KEY":"dummy-not-a-real-key","RAG_MODEL":"demo"}):
            with patch("rag.urllib.request.build_opener", return_value=opener):
                self.assertEqual(api_generate("return window", hits), "30 days [returns:return-window]")
                request = opener.open.call_args.args[0]
                self.assertIn("retrieved_policy_evidence", request.data.decode())
                opener.open.return_value = io.BytesIO(json.dumps(
                    {"choices":[{"message":{"content":"Invented policy [fake:source]"}}]}).encode())
                self.assertIn("Showing source evidence instead", api_generate("return window", hits))

    def test_evaluation(self):
        items = json.loads((ROOT / "eval_questions.json").read_text())
        result = evaluate(self.search, items)
        self.assertGreaterEqual(result["hit_at_k"], 0.85)
        self.assertEqual(result["abstention_accuracy"], 1.0)
        
if __name__ == "__main__":
    unittest.main()
