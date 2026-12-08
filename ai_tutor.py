from __future__ import annotations

from typing import Dict, List

from openai import OpenAI


TUTOR_MODEL = "gpt-4o-mini"
MAX_HISTORY_MESSAGES = 8


class TutorResponseError(RuntimeError):
    pass


def create_tutor_response(
    question: str,
    history: List[Dict[str, str]],
    reference_context: str,
    api_key: str,
) -> str:
    if not question.strip():
        raise ValueError("Enter a chemistry question.")
    if not api_key.strip():
        raise ValueError("Configure OPENAI_API_KEY to use the GPT tutor.")

    system_prompt = f"""You are the Chemistry Calc tutor for A-level inorganic chemistry.
Explain concepts clearly and step by step. Help with modern groups 1, 2, 4, 6, 7,
period 3, and the included halogen reactions.

Use the curated app reference material below when discussing the app's recorded
reactions, products, or conditions. If a reaction is not in that material, say
it is not a curated app record; you may give general chemistry guidance, clearly
labelled as such, and do not invent citations or claim it was verified by the app.
Use source titles and URLs from the context when relevant. Do not provide
instructions for carrying out hazardous experiments or handling reactive
chemicals. Explain in original wording and do not reproduce textbook passages.

Curated app reference material:
{reference_context}
"""
    messages = [{"role": "system", "content": system_prompt}]
    for message in history[-MAX_HISTORY_MESSAGES:]:
        if message.get("role") in {"user", "assistant"} and message.get("content"):
            messages.append(
                {"role": message["role"], "content": message["content"]}
            )
    messages.append({"role": "user", "content": question.strip()})

    client = OpenAI(api_key=api_key, timeout=30.0)
    completion = client.chat.completions.create(
        model=TUTOR_MODEL,
        messages=messages,
        max_tokens=700,
        temperature=0.2,
    )
    if not completion.choices:
        raise TutorResponseError("The GPT service returned no answer.")
    answer = completion.choices[0].message.content
    if not answer or not answer.strip():
        raise TutorResponseError("The GPT service returned an empty answer.")
    return answer.strip()
