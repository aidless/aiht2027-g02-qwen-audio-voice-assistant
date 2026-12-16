"""文字基线测试：打分排序、已知题可答、空检索拒答。跑法同 test_env_probe。"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from text_baseline import CORPUS, QUESTIONS, TfidfIndex, answer_question, evaluate  # noqa: E402


class TestTextBaseline(unittest.TestCase):
    def setUp(self):
        self.index = TfidfIndex(CORPUS)

    def test_ranking_puts_expected_passage_first(self):
        for q in QUESTIONS:
            ranked = self.index.scores(q["question"])
            self.assertEqual(ranked[0][0], q["expected_passage"], f"{q['id']} top1={ranked[0]}")
            scores = [s for _, s in ranked]
            self.assertEqual(scores, sorted(scores, reverse=True))

    def test_known_question_answerable(self):
        r = answer_question("如何用 append 向 Python 列表添加一个元素？", self.index)
        self.assertFalse(r["refused"])
        self.assertEqual(r["passage_id"], "p_list")
        self.assertIn("append", (r["answer"] or "").lower())

    def test_unrelated_question_refused(self):
        r = answer_question("今天天气怎么样适合出门散步吗？", self.index)
        self.assertTrue(r["refused"])
        self.assertIsNone(r["answer"])

    def test_evaluate_counts(self):
        res = evaluate()
        self.assertEqual(res["n_questions"], 10)
        self.assertEqual(res["n_correct"], sum(1 for x in res["results"] if x["correct"]))
        self.assertGreaterEqual(res["accuracy"], 0.9)


if __name__ == "__main__":
    unittest.main()
