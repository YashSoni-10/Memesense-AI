"""
Centralized configuration for MemeSense AI.
All settings are loaded from environment variables with sensible defaults.
A .env file in the project root is auto-loaded if present.
"""

import os
from dotenv import load_dotenv

# Load .env file (if it exists) so API keys are available
load_dotenv()


class Config:
    """Application configuration loaded from environment variables."""

    # --- Flask ---
    DEBUG = os.getenv("FLASK_DEBUG", "false").lower() == "true"

    # --- API Keys ---
    GROQ_API_KEY = os.getenv("GROQ_API_KEY", "")
    PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
    GIPHY_API_KEY = os.getenv("GIPHY_API_KEY", "gl7yA3g227qG48943343")

    # --- Pinecone ---
    PINECONE_INDEX_NAME = "memesense-subreddits"
    PINECONE_CLOUD = "aws"
    PINECONE_REGION = "us-east-1"
    PINECONE_METRIC = "cosine"

    # --- Groq ---
    GROQ_MODEL = "llama-3.3-70b-versatile"
    GROQ_TEMPERATURE = 0
    GROQ_MAX_TOKENS = 100

    # --- Meme API ---
    MEME_API_BASE = "https://meme-api.com/gimme"
    MEME_FETCH_COUNT = 50
    MEME_RETURN_COUNT = 6
    MEME_API_TIMEOUT = 5
    MEME_API_RETRIES = 1

    # --- Input Validation ---
    MAX_INPUT_LENGTH = 500

    # --- RAG ---
    RAG_TOP_K = 3
    FALLBACK_SUBREDDIT = "memes"
