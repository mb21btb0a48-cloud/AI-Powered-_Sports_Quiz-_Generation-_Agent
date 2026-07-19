"""Quiz generation logic that combines historical facts, live news, and an LLM."""

from __future__ import annotations

import json
import random
from datetime import datetime
from typing import Any, Callable

from openai import OpenAI

from src.config import MissingAPIKeyError, get_api_keys, get_selected_provider
from src.database import SportsDatabase
from src.search import get_live_news_context


class QuizGenerationError(RuntimeError):
    """Raised when quiz generation cannot be completed safely."""


def _build_context(sport: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """Gather historical and live context for the requested sport."""
    database = SportsDatabase()
    database.seed_facts()

    historical_facts = database.query_by_sport(sport, limit=5)
    live_news = get_live_news_context(sport)

    context_parts: list[str] = []

    if historical_facts:
        context_parts.append("Historical facts:\n")
        for item in historical_facts:
            context_parts.append(f"- {item.get('fact', '')}")

    if live_news:
        context_parts.append("\nRecent news context:\n")
        for item in live_news:
            title = item.get("title", "")
            snippet = item.get("snippet", "")
            context_parts.append(f"- {title}: {snippet}")

    if not context_parts:
        raise QuizGenerationError(
            f"No supporting context could be retrieved for sport: {sport}"
        )

    return "\n".join(context_parts), historical_facts, live_news


def _difficulty_instruction(difficulty: str) -> str:
    """Convert the selected difficulty into a prompt instruction."""
    if difficulty.lower() == "easy":
        return "Write simple, direct questions that test clear facts and use easy wording."
    if difficulty.lower() == "hard":
        return "Write nuanced questions that require connecting specific details and understanding subtle context."
    return "Write moderately challenging questions that test understanding rather than pure recall."


def _call_llm(prompt: str) -> str:
    """Call the configured LLM provider to generate quiz questions."""
    keys = get_api_keys()
    provider = get_selected_provider()

    if provider == "openai":
        api_key = keys.get("OPENAI_API_KEY")
        if not api_key:
            raise QuizGenerationError("OpenAI API key is not configured")

        client = OpenAI(api_key=api_key)
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system",
                    "content": (
                        "You are a careful sports quiz generator. Use only the provided context. "
                        "Do not invent facts. If the context is insufficient, say so clearly."
                    ),
                },
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
            max_tokens=1600,
        )
        return response.choices[0].message.content or ""

    if provider == "gemini":
        try:
            import google.generativeai as genai
        except ImportError as exc:
            raise QuizGenerationError(
                "Gemini support requires the google-generativeai package"
            ) from exc

        api_key = keys.get("GEMINI_API_KEY")
        if not api_key:
            raise QuizGenerationError("Gemini API key is not configured")

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel("gemini-1.5-flash")
        response = model.generate_content(prompt)
        return getattr(response, "text", "") or ""

    raise QuizGenerationError(f"Unsupported provider: {provider}")


def _normalize_question(
    raw_question: dict[str, Any],
    sport: str,
    difficulty: str,
    context_lines: list[str],
) -> dict[str, Any]:
    """Convert a model output into the expected question schema."""
    question_text = str(raw_question.get("question", "")).strip()
    if not question_text:
        question_text = f"What is a key fact about {sport}?"

    options_raw = raw_question.get("options", {})
    options: dict[str, str] = {}
    if isinstance(options_raw, dict):
        for key in ["A", "B", "C", "D"]:
            value = str(options_raw.get(key, "") or "").strip()
            if value:
                options[key] = value
    elif isinstance(options_raw, list):
        values = [str(value).strip() for value in options_raw][:4]
        letters = ["A", "B", "C", "D"]
        options = {letters[index]: values[index] for index in range(min(4, len(values))) if values[index]}

    if len(options) < 4:
        fallback_options = [
            option for option in context_lines if option and option not in options.values()
        ]
        for key in ["A", "B", "C", "D"]:
            if key not in options:
                if fallback_options:
                    options[key] = fallback_options.pop(0)
                else:
                    options[key] = f"Context clue for {sport}"

    correct_answer = str(raw_question.get("correct_answer", "") or "").strip().upper()
    if correct_answer not in options:
        if correct_answer in ["A", "B", "C", "D"]:
            correct_answer = correct_answer
        else:
            correct_answer = next(iter(options.keys()), "A")

    explanation = str(raw_question.get("explanation", "") or "").strip()
    if not explanation:
        explanation = (
            f"This question is grounded in the retrieved context for {sport}. "
            f"Difficulty: {difficulty}."
        )

    return {
        "question": question_text,
        "options": {
            "A": options.get("A", ""),
            "B": options.get("B", ""),
            "C": options.get("C", ""),
            "D": options.get("D", ""),
        },
        "correct_answer": correct_answer,
        "explanation": explanation,
    }


def _build_sport_points(sport: str, context_lines: list[str], max_points: int = 4) -> list[str]:
    """Create a short set of sport-specific bullet points from retrieved context."""
    if not context_lines:
        return [f"No additional context available for {sport}."]

    sport_points: list[str] = []
    seen: set[str] = set()
    for line in context_lines:
        cleaned = line.strip()
        if not cleaned:
            continue
        normalized = cleaned.lower()
        if normalized in seen:
            continue
        seen.add(normalized)
        sport_points.append(cleaned)
        if len(sport_points) >= max_points:
            break

    if not sport_points:
        sport_points = [f"{sport} is an important sport with a rich history and global popularity."]

    return sport_points


def _build_fallback_payload(
    sport: str,
    difficulty: str,
    question_count: int,
    context_lines: list[str],
) -> dict[str, Any]:
    """Build a simple quiz from the retrieved context when the LLM is unavailable."""
    if not context_lines:
        context_lines = [f"No detailed facts were retrieved for {sport}."]

    sport_points = _build_sport_points(sport, context_lines)

    questions: list[dict[str, Any]] = []
    for index in range(question_count):
        correct_text = context_lines[index % len(context_lines)]
        distractors = [item for item in context_lines if item != correct_text][:3]
        if len(distractors) < 3:
            distractors += [f"Additional context for {sport}"] * (3 - len(distractors))
        options = [correct_text] + distractors[:3]
        random.shuffle(options)
        if correct_text not in options:
            options[0] = correct_text

        options_map = {"A": options[0], "B": options[1], "C": options[2], "D": options[3]}
        correct_key = next(key for key, value in options_map.items() if value == correct_text)
        questions.append(
            {
                "question": f"Which statement best matches the retrieved context for {sport}?",
                "options": options_map,
                "correct_answer": correct_key,
                "explanation": (
                    f"This fallback question is based on the retrieved context for {sport}. "
                    f"Difficulty: {difficulty}."
                ),
            }
        )

    return {
        "sport": sport,
        "difficulty": difficulty,
        "questions": questions,
        "sport_points": sport_points,
        "metadata": {
            "rag_status": "Partial",
            "historical_facts": 0,
            "live_news": 0,
            "ai_model": "Offline fallback",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    }


def generate_quiz(
    sport: str,
    question_count: int = 5,
    difficulty: str = "Medium",
    progress_callback: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Generate 4 to 5 multiple-choice quiz questions from retrieved context."""
    if not sport or not sport.strip():
        raise ValueError("Sport name cannot be empty")

    if not 4 <= question_count <= 5:
        raise ValueError("question_count must be between 4 and 5")

    if progress_callback:
        progress_callback("Initializing AI...")

    context, historical_facts, live_news = _build_context(sport)

    if progress_callback:
        progress_callback("Searching ChromaDB...")

    # The history facts are already collected; we keep them for metadata and context reuse.
    if progress_callback:
        progress_callback("Searching Live Web...")

    context_lines = [
        line.strip()[2:].strip()
        for line in context.splitlines()
        if line.strip().startswith("- ")
    ]

    sport_points = _build_sport_points(sport, context_lines)

    difficulty_instruction = _difficulty_instruction(difficulty)
    prompt = f"""
You are generating a sports quiz for the sport: {sport}.
Difficulty level: {difficulty}.

Use only the information in the context below.
Do not hallucinate or add facts that are not present.
If the context is weak, keep the questions conservative and note that in the explanation.
{difficulty_instruction}

Context:
{context}

Return a JSON object with exactly this schema:
{{
  "sport": "{sport}",
  "difficulty": "{difficulty}",
  "sport_points": ["..."],
  "questions": [
    {{
      "question": "...",
      "options": {{"A": "...", "B": "...", "C": "...", "D": "..."}},
      "correct_answer": "C",
      "explanation": "..."
    }}
  ]
}}

Rules:
- Return exactly {question_count} questions.
- Provide a short list of 3-4 bullet points in sport_points describing why this sport is important or noteworthy.
- Questions must be unique and grounded in the provided context.
- Each correct_answer must be one of A, B, C, or D.
- Do not include any extra text outside the JSON object.
"""

    if progress_callback:
        progress_callback("Generating Quiz...")

    try:
        raw_output = _call_llm(prompt)
        parsed = json.loads(raw_output)
    except (json.JSONDecodeError, QuizGenerationError, MissingAPIKeyError, Exception):
        return _build_fallback_payload(sport, difficulty, question_count, context_lines)

    if progress_callback:
        progress_callback("Formatting Questions...")

    if not isinstance(parsed, dict):
        return _build_fallback_payload(sport, difficulty, question_count, context_lines)

    questions_payload = parsed.get("questions", [])
    if not isinstance(questions_payload, list):
        return _build_fallback_payload(sport, difficulty, question_count, context_lines)

    sport_points_payload = parsed.get("sport_points")
    sport_points = (
        [str(item).strip() for item in sport_points_payload if isinstance(item, str) and item.strip()]
        if isinstance(sport_points_payload, list)
        else sport_points
    )

    normalized_questions: list[dict[str, Any]] = []
    seen_questions: set[str] = set()
    for raw_question in questions_payload[:question_count]:
        normalized = _normalize_question(raw_question, sport, difficulty, context_lines)
        question_key = normalized["question"].strip().lower()
        if question_key in seen_questions:
            continue
        seen_questions.add(question_key)
        normalized_questions.append(normalized)

    if len(normalized_questions) < question_count:
        for index in range(question_count - len(normalized_questions)):
            fallback_question = {
                "question": f"What is one key fact about {sport}?",
                "options": {
                    "A": context_lines[0] if context_lines else f"Fact about {sport}",
                    "B": context_lines[1] if len(context_lines) > 1 else f"More context about {sport}",
                    "C": context_lines[2] if len(context_lines) > 2 else f"Additional context about {sport}",
                    "D": context_lines[3] if len(context_lines) > 3 else f"Another detail about {sport}",
                },
                "correct_answer": "A",
                "explanation": f"This question uses the retrieved context for {sport}.",
            }
            if fallback_question["question"].strip().lower() not in seen_questions:
                normalized_questions.append(fallback_question)
                seen_questions.add(fallback_question["question"].strip().lower())

    return {
        "sport": sport,
        "difficulty": difficulty,
        "questions": normalized_questions[:question_count],
        "sport_points": sport_points,
        "metadata": {
            "rag_status": "Active" if historical_facts and live_news else "Partial",
            "historical_facts": len(historical_facts),
            "live_news": len(live_news),
            "ai_model": "OpenAI GPT-4o-mini" if get_selected_provider() == "openai" else "Gemini 1.5 Flash",
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        },
    }
