import os
from langchain_cloudflare.embeddings import CloudflareWorkersAIEmbeddings
from dotenv import load_dotenv
from pathlib import Path

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")


CLOUD_ID = os.getenv("CLOUDFLARE_ACCOUNT_ID")
CLOUD_API = os.getenv("CLOUDFLARE_API_KEY")
EMBED_MODEL = os.getenv("EMBEDDING_MODEL")


def _get_embeddings() -> CloudflareWorkersAIEmbeddings:
    return CloudflareWorkersAIEmbeddings(
        account_id = CLOUD_ID,
        api_token = CLOUD_API,
        model_name = EMBED_MODEL
    )