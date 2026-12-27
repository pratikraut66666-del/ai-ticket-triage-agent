import unittest
from triage import NaiveBayes, TRAINING, triage

class TriageTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = NaiveBayes().fit(TRAINING)

    def test_routes(self):
        for text, expected in [
            ("Please refund my payment", "billing"),
            ("I forgot my password", "access"),
            ("The API crashes on startup", "technical"),
        ]:
            with self.subTest(text=text):
                self.assertEqual(triage(text, self.model)["route"], expected)

    def test_unknown_and_empty(self):
        for text in ["", "xyzzy qqq"]:
            self.assertEqual(triage(text, self.model)["route"], "review")

    def test_strict_threshold(self):
        self.assertEqual(triage("refund payment", self.model, 1.01)["route"], "review")

if __name__ == "__main__":
    unittest.main()
