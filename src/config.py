"""Application configuration and environment variable handling."""

from pathlib import Path
import os

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent.parent
load_dotenv(BASE_DIR / ".env")


class MissingAPIKeyError(RuntimeError):
    """Raised when no supported API key is configured."""


def get_api_keys() -> dict[str, str | None]:
    """Load supported API keys from the environment or .env file."""
    openai_api_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    gemini_api_key = (
        os.getenv("GEMINI_API_KEY")
        or os.getenv("GOOGLE_API_KEY")
        or ""
    ).strip()

    return {
        "OPENAI_API_KEY": openai_api_key or None,
        "GEMINI_API_KEY": gemini_api_key or None,
    }


def get_selected_provider() -> str:
    """Return the preferred provider based on available API keys."""
    keys = get_api_keys()

    if keys["OPENAI_API_KEY"]:
        return "openai"

    if keys["GEMINI_API_KEY"]:
        return "gemini"

    return "offline"


# Convenience accessors for the rest of the application.
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
