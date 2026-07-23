"""
MemeSense AI — Flask Backend

A slim routing and security layer that delegates all business logic
to the LangChain pipelines in chains.py.

Routes:
    GET  /              → Main page
    GET  /health        → Backend health check
    GET  /terms         → Terms & Privacy page
    POST /recommend     → Sentiment-aware meme recommendations (RAG + Groq)
    POST /analyze_text  → Enhanced sentiment analysis (VADER + Groq)
"""

import logging

from flask import Flask, render_template, request, jsonify
from flask_cors import CORS

from config import Config
from chains import get_meme_recommendations, analyze_sentiment

# --- Logging Setup ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

# --- App Initialization ---
app = Flask(__name__)
CORS(app)


# --- Security Headers ---
@app.after_request
def add_security_headers(response):
    """Inject security headers on every response."""
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["X-XSS-Protection"] = "1; mode=block"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    return response


# --- Routes ---

@app.route("/")
def home():
    """Serve the main dashboard."""
    return render_template("index.html")


@app.route("/health")
def health():
    """Lightweight health check endpoint."""
    return jsonify({"status": "online"})


@app.route("/terms")
def terms():
    """Serve the Terms & Privacy page."""
    return render_template("terms.html")


@app.route("/recommend", methods=["POST"])
def recommend():
    """
    Analyze text sentiment and fetch relevant memes.

    Expects JSON: {"text": "user's mood/situation"}
    Returns JSON: {"success": true, "sentiment_score": float, "memes": [...]}
    """
    try:
        data = request.json
        if not data:
            return jsonify({"error": "Request body must be JSON."}), 400

        user_text = data.get("text", "").strip()

        # Input validation
        if not user_text:
            return jsonify({"error": "Text cannot be empty."}), 400

        if len(user_text) > Config.MAX_INPUT_LENGTH:
            return jsonify({
                "error": f"Text exceeds maximum length of {Config.MAX_INPUT_LENGTH} characters."
            }), 400

        # Delegate to LangChain pipeline
        result = get_meme_recommendations(user_text)
        return jsonify(result)

    except Exception as e:
        logger.error("Error in /recommend: %s", e, exc_info=True)
        return jsonify({"error": "An internal error occurred."}), 500


@app.route("/analyze_text", methods=["POST"])
def analyze_text():
    """
    Analyze sentiment of text extracted from a meme via client-side OCR.

    Expects JSON: {"text": "extracted text from image"}
    Returns JSON: {"success": true, "text": str, "sentiment": str, "confidence": int}
    """
    try:
        data = request.json
        if not data:
            return jsonify({"error": "Request body must be JSON."}), 400

        text = data.get("text", "").strip()

        if not text:
            return jsonify({"text": "", "sentiment": "neutral", "confidence": 0})

        if len(text) > Config.MAX_INPUT_LENGTH:
            return jsonify({
                "error": f"Text exceeds maximum length of {Config.MAX_INPUT_LENGTH} characters."
            }), 400

        # Delegate to LangChain pipeline
        result = analyze_sentiment(text)
        return jsonify(result)

    except Exception as e:
        logger.error("Error in /analyze_text: %s", e, exc_info=True)
        return jsonify({"error": "An internal error occurred."}), 500


# --- Entry Point ---

if __name__ == "__main__":
    logger.info("Starting MemeSense AI...")

    if not Config.GROQ_API_KEY:
        logger.warning("GROQ_API_KEY not set — LLM features will be disabled.")
    if not Config.PINECONE_API_KEY:
        logger.warning("PINECONE_API_KEY not set — RAG features will be disabled.")

    app.run(debug=Config.DEBUG)