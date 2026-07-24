"""Central configuration for DocuChat.

All settings are read from environment variables (loaded from a .env file
if one exists) so no secrets ever live in the source code.
"""

import os

from dotenv import load_dotenv

# Load variables from a .env file in the project root (if present).
# Existing OS-level environment variables always take precedence.
load_dotenv()


def get_openai_api_key() -> str | None:
    """Return the OpenAI API key from the environment, or None if unset."""
    key = os.getenv("OPENAI_API_KEY", "").strip()
    return key or None


# --- Model settings (overridable via environment variables) ---
CHAT_MODEL = os.getenv("DOCUCHAT_CHAT_MODEL", "gpt-4o-mini")
EMBEDDING_MODEL = os.getenv("DOCUCHAT_EMBEDDING_MODEL", "text-embedding-3-small")

# --- Retrieval settings ---
CHUNK_SIZE = int(os.getenv("DOCUCHAT_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("DOCUCHAT_CHUNK_OVERLAP", "150"))
TOP_K = int(os.getenv("DOCUCHAT_TOP_K", "4"))

# --- Generation settings ---
TEMPERATURE = float(os.getenv("DOCUCHAT_TEMPERATURE", "0.0"))
