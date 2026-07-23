"""
Pinecone Index Seeder for MemeSense AI.

Run this script ONCE to create the Pinecone serverless index and
populate it with subreddit knowledge documents.

Usage:
    python seed_pinecone.py

Requires:
    - PINECONE_API_KEY environment variable set
"""

import os
import sys
import time
import logging

from dotenv import load_dotenv
load_dotenv()

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)


def main():
    # Validate API key
    api_key = os.getenv("PINECONE_API_KEY", "")
    if not api_key:
        logger.error(
            "PINECONE_API_KEY not set. "
            "Please set it before running:\n"
            "  Windows:  set PINECONE_API_KEY=your-key\n"
            "  Linux:    export PINECONE_API_KEY=your-key"
        )
        sys.exit(1)

    from pinecone import Pinecone, ServerlessSpec
    from langchain_pinecone import PineconeVectorStore, PineconeEmbeddings
    from config import Config
    from knowledge_base import get_subreddit_documents

    # Step 1: Connect to Pinecone
    logger.info("Connecting to Pinecone...")
    pc = Pinecone(api_key=api_key)

    # Step 2: Create index if it doesn't exist
    index_name = Config.PINECONE_INDEX_NAME

    if not pc.has_index(index_name):
        logger.info("Creating serverless index '%s'...", index_name)
        pc.create_index(
            name=index_name,
            dimension=1024,  # multilingual-e5-large dimension
            metric=Config.PINECONE_METRIC,
            spec=ServerlessSpec(
                cloud=Config.PINECONE_CLOUD,
                region=Config.PINECONE_REGION,
            ),
        )
        # Wait for index to be ready
        logger.info("Waiting for index to be ready...")
        while not pc.describe_index(index_name).status.get("ready", False):
            time.sleep(2)
        logger.info("Index '%s' is ready.", index_name)
    else:
        logger.info("Index '%s' already exists.", index_name)

    # Step 3: Initialize embeddings
    logger.info("Initializing Pinecone embeddings (multilingual-e5-large)...")
    embeddings = PineconeEmbeddings(
        model="multilingual-e5-large",
        pinecone_api_key=api_key,
    )

    # Step 4: Check if documents are already populated
    index = pc.Index(index_name)
    stats = index.describe_index_stats()
    total_vectors = stats.get("total_vector_count", 0)

    documents = get_subreddit_documents()

    if total_vectors >= len(documents):
        logger.info(
            "Index already has %d vectors (>= %d documents). Skipping upsert.",
            total_vectors,
            len(documents),
        )
        logger.info("✅ Pinecone is ready! You can run 'python app.py' now.")
        return

    # Step 5: Upsert documents
    logger.info("Upserting %d subreddit documents...", len(documents))
    vector_store = PineconeVectorStore(
        index_name=index_name,
        embedding=embeddings,
        pinecone_api_key=api_key,
    )

    # Add documents with unique IDs based on subreddit name
    ids = [doc.metadata["subreddit"] for doc in documents]
    vector_store.add_documents(documents, ids=ids)

    logger.info("✅ Successfully upserted %d documents to '%s'.", len(documents), index_name)
    logger.info("✅ Pinecone is ready! You can run 'python app.py' now.")


if __name__ == "__main__":
    main()
