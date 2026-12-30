import unittest
from src.rag.validation import validate_answer


class ValidationTests(unittest.TestCase):
    def test_groups_and_multiple_citations(self):
        result = validate_answer("A [1, 2,5]. B [3][4].", 5)
        self.assertEqual(result["citations"], [1, 2, 5, 3, 4])
        self.assertEqual(result["flags"], [])

    def test_invalid_citations(self):
        for text in ("A [1, 6]", "A [0]", "A [1, -2]", "A [1-3]", "A"):
            with self.subTest(text=text):
                self.assertTrue(validate_answer(text, 5)["flags"])

    def test_refusal_format(self):
        self.assertEqual(validate_answer("Insufficient evidence.", 0)["flags"], [])
        refusal = validate_answer("Insufficient evidence.\nExplanation: No steps.", 5)
        self.assertTrue(refusal["abstained"])
        self.assertEqual(refusal["flags"], ["abstention_format"])
        self.assertFalse(validate_answer("There is insufficient evidence [1].", 1)["abstained"])
        self.assertIn("empty_context_answer", validate_answer("I know", 0)["flags"])
        self.assertIn("possible_truncation", validate_answer("A [1]", 1, True)["flags"])
