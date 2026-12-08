import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ai_tutor import TutorResponseError, create_tutor_response


class AITutorTests(unittest.TestCase):
    def test_sends_recent_history_and_curated_context(self):
        response = SimpleNamespace(
            choices=[
                SimpleNamespace(
                    message=SimpleNamespace(content="A clear explanation.")
                )
            ]
        )
        history = [
            {"role": "user", "content": "old question"},
            *[
                {"role": "assistant", "content": f"reply {index}"}
                for index in range(8)
            ],
        ]

        with patch("ai_tutor.OpenAI") as openai:
            openai.return_value.chat.completions.create.return_value = response
            answer = create_tutor_response(
                "Why does sodium react with chlorine?",
                history,
                "2Na + Cl2 → 2NaCl; OpenStax reference",
                "test-api-key",
            )

        self.assertEqual(answer, "A clear explanation.")
        request = openai.return_value.chat.completions.create.call_args.kwargs
        self.assertEqual(request["model"], "gpt-4o-mini")
        self.assertNotIn("old question", str(request["messages"]))
        self.assertIn("2Na + Cl2 → 2NaCl", request["messages"][0]["content"])
        self.assertEqual(
            request["messages"][-1]["content"],
            "Why does sodium react with chlorine?",
        )

    def test_rejects_empty_question_or_missing_key(self):
        for question, api_key in (("", "test-key"), ("question", "")):
            with self.subTest(question=question, api_key=api_key):
                with self.assertRaises(ValueError):
                    create_tutor_response(question, [], "", api_key)

    def test_rejects_empty_model_response(self):
        response = SimpleNamespace(choices=[])
        with patch("ai_tutor.OpenAI") as openai:
            openai.return_value.chat.completions.create.return_value = response
            with self.assertRaises(TutorResponseError):
                create_tutor_response("question", [], "", "test-api-key")


if __name__ == "__main__":
    unittest.main()
