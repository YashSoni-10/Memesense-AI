"""
LangChain Pipelines for MemeSense AI.

Contains two main functions:
  - get_meme_recommendations(text) — RAG + Groq for intelligent subreddit routing
  - analyze_sentiment(text) — VADER + Groq for enhanced sentiment analysis

Both gracefully fall back to VADER-only if Groq/Pinecone are unavailable.
"""

import logging
import random

import requests
import nltk

# Ensure VADER lexicon is available
try:
    nltk.data.find("sentiment/vader_lexicon.zip")
except LookupError:
    nltk.download("vader_lexicon", quiet=True)

from nltk.sentiment.vader import SentimentIntensityAnalyzer
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_pinecone import PineconeVectorStore, PineconeEmbeddings

from config import Config

logger = logging.getLogger(__name__)

# --- Singleton Components (initialized once at startup) ---

_analyzer = SentimentIntensityAnalyzer()
_vector_store = None
_llm = None
_initialized = False


def _initialize():
    """Lazy-initialize Pinecone vector store and Groq LLM."""
    global _vector_store, _llm, _initialized

    if _initialized:
        return

    # Initialize Pinecone
    if Config.PINECONE_API_KEY:
        try:
            embeddings = PineconeEmbeddings(
                model="multilingual-e5-large",
                pinecone_api_key=Config.PINECONE_API_KEY,
            )
            _vector_store = PineconeVectorStore(
                index_name=Config.PINECONE_INDEX_NAME,
                embedding=embeddings,
                pinecone_api_key=Config.PINECONE_API_KEY,
            )
            logger.info("Pinecone vector store initialized successfully.")
        except Exception as e:
            logger.error("Failed to initialize Pinecone: %s", e)
            _vector_store = None
    else:
        logger.warning("PINECONE_API_KEY not set. RAG disabled.")

    # Initialize Groq
    if Config.GROQ_API_KEY:
        try:
            _llm = ChatGroq(
                model=Config.GROQ_MODEL,
                api_key=Config.GROQ_API_KEY,
                temperature=Config.GROQ_TEMPERATURE,
                max_tokens=Config.GROQ_MAX_TOKENS,
            )
            logger.info("Groq LLM initialized successfully (model: %s).", Config.GROQ_MODEL)
        except Exception as e:
            logger.error("Failed to initialize Groq: %s", e)
            _llm = None
    else:
        logger.warning("GROQ_API_KEY not set. LLM features disabled.")

    _initialized = True


# --- Prompts ---

SUBREDDIT_SELECTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a subreddit routing assistant. Given a user's text and a list of "
     "candidate subreddit communities, pick the SINGLE most relevant subreddit. "
     "Reply with ONLY the subreddit name (e.g. ProgrammerHumor). No explanation."),
    ("human",
     "User's text: \"{user_text}\"\n\n"
     "Candidate subreddits:\n{candidates}\n\n"
     "Which subreddit is the best match?"),
])

MEME_SEARCH_QUERY_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a meme search assistant. Convert the user's situation into a 2-4 word search phrase "
     "ideal for finding accurate reaction memes and GIFs. Reply with ONLY the search phrase, no quotes."),
    ("human", "User text: \"{user_text}\""),
])

SENTIMENT_ANALYSIS_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are a sentiment analysis assistant. Analyze the sentiment of the "
     "given text. Consider sarcasm, irony, and context. Respond in EXACTLY "
     "this format:\nsentiment: positive/negative/neutral\nconfidence: 0-99"),
    ("human", "Analyze this text: \"{text}\""),
])


# --- Sentiment Fallback Logic ---

# --- Pure Non-Reddit Meme Engine (Imgflip + Giphy) ---

# Iconic meme template catalog mapped to situational vibes
THEMATIC_TEMPLATE_MAP = {
    "tech": [
        "This Is Fine", "Two Buttons", "UNO Draw 25 Cards", "Change My Mind",
        "Panik Kalm Panik", "Epic Handshake", "Trade Offer", "Batman Slapping Robin"
    ],
    "education": [
        "Bernie I Am Once Again Asking For Your Support", "Boardroom Meeting Suggestion",
        "Woman Yelling At A Cat", "Buff Doge vs. Cheems", "Left Exit 12 Off Ramp"
    ],
    "work": [
        "Disappointed Muhammad Sarim Akhtar", "Sad Pablo Escobar", "I Am Once Again Asking",
        "Two Buttons", "Waiting Skeleton", "Anakin Padme Meme"
    ],
    "positive": [
        "Drake Hotline Bling", "Tuxedo Winnie The Pooh", "Success Kid",
        "Megamind peeking", "Flex Tape", "Smiling Jesus"
    ],
    "negative": [
        "Disappointed Muhammad Sarim Akhtar", "Sad Pablo Escobar", "This Is Fine",
        "Hide the Pain Harold", "Wolverine Crush"
    ]
}


def _fetch_giphy_memes(query_text, limit=6):
    """
    Fetches reaction memes/GIFs from Giphy API if GIPHY_API_KEY is configured.
    """
    api_key = Config.GIPHY_API_KEY
    if not api_key or api_key in ("gl7yA3g227qG48943343", "dc6zaTOxFJmzC"):
        return []

    try:
        url = "https://api.giphy.com/v1/gifs/search"
        params = {
            "api_key": api_key,
            "q": query_text,
            "limit": limit,
            "rating": "g",
            "lang": "en"
        }
        response = requests.get(url, params=params, timeout=Config.MEME_API_TIMEOUT)
        if response.ok:
            data = response.json().get("data", [])
            giphy_memes = []
            for item in data:
                img_url = (
                    item.get("images", {}).get("downsized_medium", {}).get("url")
                    or item.get("images", {}).get("original", {}).get("url")
                )
                title = item.get("title", "Reaction Meme")
                if img_url:
                    giphy_memes.append({"url": img_url, "name": title})
            return giphy_memes
    except Exception as e:
        logger.warning("Giphy API fetch error: %s", e)

    return []


def _fetch_imgflip_memes(query_text, category_hint=""):
    """
    Fetches iconic, high-quality meme templates from Imgflip API.
    Matches templates based on query terms and thematic categories.
    """
    try:
        url = "https://api.imgflip.com/get_memes"
        response = requests.get(url, timeout=Config.MEME_API_TIMEOUT)
        if response.ok:
            all_memes = response.json().get("data", {}).get("memes", [])
            
            # 1. Direct Keyword Match
            query_words = set(query_text.lower().split())
            matched = []
            for m in all_memes:
                name_words = set(m.get("name", "").lower().split())
                if query_words & name_words:
                    matched.append({"url": m.get("url"), "name": m.get("name")})

            # 2. Category / Vibe Match
            theme_names = THEMATIC_TEMPLATE_MAP.get(category_hint, [])
            for m in all_memes:
                if any(t.lower() in m.get("name", "").lower() for t in theme_names):
                    item = {"url": m.get("url"), "name": m.get("name")}
                    if item not in matched:
                        matched.append(item)

            # 3. If we have matches, shuffle and return top 6
            if matched:
                random.shuffle(matched)
                return matched[:Config.MEME_RETURN_COUNT]

            # 4. Fallback: random selection from top 100 iconic templates
            random.shuffle(all_memes)
            return [{"url": m.get("url"), "name": m.get("name")} for m in all_memes[:Config.MEME_RETURN_COUNT]]

    except Exception as e:
        logger.warning("Imgflip API fetch error: %s", e)

    return []


def _fetch_memes(user_text, category_hint=""):
    """
    100% Non-Reddit Meme Search Engine.
    Uses Giphy API if configured, otherwise uses Imgflip's 100 iconic meme templates.
    """
    search_query = user_text
    if _llm:
        try:
            chain = MEME_SEARCH_QUERY_PROMPT | _llm
            res = chain.invoke({"user_text": user_text})
            search_query = res.content.strip().replace('"', '')
        except Exception:
            pass

    logger.info("Meme Search Query: '%s' | Category: '%s'", search_query, category_hint)

    # 1. Try Giphy if key exists
    memes = _fetch_giphy_memes(search_query)

    # 2. Imgflip template search (100% reliable, zero key required)
    if not memes:
        memes = _fetch_imgflip_memes(search_query, category_hint)

    return memes[:Config.MEME_RETURN_COUNT]


# --- Main Pipeline: Meme Recommendations ---

def get_meme_recommendations(user_text):
    """
    Full recommendation pipeline (Zero Reddit):
      1. VADER sentiment analysis
      2. Pinecone RAG search for matching categories
      3. Groq LLM generates query & category
      4. Direct Imgflip / Giphy Meme Fetching
    """
    _initialize()

    # Step 1: VADER sentiment
    scores = _analyzer.polarity_scores(user_text)
    compound = scores["compound"]

    category_hint = ""
    try:
        if _vector_store and _llm:
            docs = _vector_store.similarity_search(user_text, k=Config.RAG_TOP_K)
            if docs:
                category_hint = docs[0].metadata.get("category", "general")

    except Exception as e:
        logger.warning("RAG/LLM search error: %s", e)

    if not category_hint:
        if compound >= 0.2:
            category_hint = "positive"
        elif compound <= -0.2:
            category_hint = "negative"
        else:
            category_hint = "general"

    # Fetch memes directly (Zero Reddit)
    memes = _fetch_memes(user_text, category_hint)

    return {
        "success": True,
        "sentiment_score": compound,
        "memes": memes,
    }


# --- Main Pipeline: Sentiment Analysis ---

def analyze_sentiment(text):
    """
    Enhanced sentiment analysis pipeline:
      1. VADER compound score + label
      2. Groq LLM for nuanced analysis (sarcasm, irony detection)
      3. Blended confidence score

    Falls back to VADER-only if Groq is unavailable.
    """
    _initialize()

    # Step 1: VADER baseline
    scores = _analyzer.polarity_scores(text)
    compound = scores["compound"]

    if compound >= 0.05:
        vader_sentiment = "positive"
    elif compound <= -0.05:
        vader_sentiment = "negative"
    else:
        vader_sentiment = "neutral"

    vader_confidence = min(int(abs(compound) * 100), 99)

    # Step 2: Try Groq enhancement
    sentiment = vader_sentiment
    confidence = vader_confidence

    try:
        if _llm:
            chain = SENTIMENT_ANALYSIS_PROMPT | _llm
            response = chain.invoke({"text": text})
            llm_output = response.content.strip().lower()

            # Parse LLM response
            llm_sentiment = None
            llm_confidence = None

            for line in llm_output.split("\n"):
                line = line.strip()
                if line.startswith("sentiment:"):
                    val = line.split(":", 1)[1].strip()
                    if val in ("positive", "negative", "neutral"):
                        llm_sentiment = val
                elif line.startswith("confidence:"):
                    try:
                        val = int(line.split(":", 1)[1].strip())
                        if 0 <= val <= 99:
                            llm_confidence = val
                    except ValueError:
                        pass

            # Blend results: prefer LLM sentiment, average confidence
            if llm_sentiment:
                sentiment = llm_sentiment
            if llm_confidence is not None:
                confidence = (vader_confidence + llm_confidence) // 2

            logger.info(
                "LLM sentiment: %s (conf=%s), VADER: %s (conf=%d). Final: %s (conf=%d)",
                llm_sentiment, llm_confidence, vader_sentiment, vader_confidence,
                sentiment, confidence,
            )

    except Exception as e:
        logger.warning("Groq sentiment analysis failed, using VADER only: %s", e)

    # Ensure minimum confidence for non-neutral results
    if confidence == 0 and sentiment != "neutral":
        confidence = 10

    return {
        "success": True,
        "text": text,
        "sentiment": sentiment,
        "confidence": confidence,
    }
