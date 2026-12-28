# Index postcards from the local manifest into a database with embeddings for fast retrieval.
#
# Prequisites:
#   uv add --group scripts torch transformers sqlalchemy "psycopg[binary]" pgvector
#   uv add sentencepiece protobuf
#   app directory:
#       __init__.py, db.py 
#       models/__init__.py, postcard.py
#
# Usage - from /backend:
#   uv run --group scripts python -m scripts.02_index_postcards

import json
import logging
import re
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from sqlalchemy import select, text
from sqlalchemy.dialects.postgresql import insert as pg_insert
from transformers import AutoModel, AutoProcessor

from app.db import Base, SessionLocal, engine, init_db
from app.models import Postcard

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("postcard_indexer")

# --- Configuration ---
BACKEND_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = BACKEND_ROOT / "data" / "postcards"
IMAGES_DIR = DATA_DIR / "images"
MANIFEST_PATH = DATA_DIR / "manifest.jsonl"

MODEL_ID = "google/siglip-base-patch16-384"
BATCH_SIZE = 32
IMAGE_WEIGHT = 0.75  # 75% visual signal + 25% title/subject/location text signal

US_STATES = {
    "new york", "pennsylvania", "massachusetts", "new jersey", "maine",
    "virginia", "florida", "louisiana", "georgia", "texas",
    "illinois", "ohio", "michigan", "minnesota", "missouri",
    "wisconsin", "california", "washington", "oregon", "colorado",
    "arizona", "utah", "montana", "new mexico", "hawaii",
    "alabama", "alaska", "arkansas", "connecticut", "delaware",
    "idaho", "indiana", "iowa", "kansas", "kentucky", "maryland",
    "mississippi", "nebraska", "nevada", "new hampshire",
    "north carolina", "north dakota", "oklahoma", "rhode island",
    "south carolina", "south dakota", "tennessee", "vermont",
    "west virginia", "wyoming", "district of columbia",
}


def parse_year_and_decade(date_raw: str | None) -> tuple[int | None, int | None]:
    """Extracts 4-digit year and decade from strings like '1915?' or '[ca. 1922]'."""
    if not date_raw:
        return None, None
    match = re.search(r"\b(18\d{2}|19\d{2}|20\d{2})\b", str(date_raw))
    if not match:
        return None, None
    year = int(match.group(1))
    return year, (year // 10) * 10


def parse_state_and_city(locations: list[str]) -> tuple[str | None, str | None]:
    """Extracts normalized state and city from LOC hierarchical location tags."""
    state: str | None = None
    city: str | None = None
    for loc in locations:
        clean = loc.lower().strip()
        if clean in ("united states", "u.s.", "usa"):
            continue
        if clean in US_STATES and state is None:
            state = clean
        elif city is None:
            city = clean
    return state, city


def build_caption_text(row: dict[str, Any], state: str | None, year: int | None) -> str:
    """Creates a concise text summary for multimodal fusion within SigLIP's 64-token limit."""
    parts = [row.get("title", "").strip()]
    if city_or_state := ", ".join(p for p in [state, str(year) if year else None] if p):
        parts.append(f"({city_or_state})")
    subjects = [s for s in (row.get("subjects") or list()) if s.lower() != "postcards"][:4]
    if subjects:
        parts.append("Subjects: " + ", ".join(subjects))
    return " ".join(p for p in parts if p)


class MultimodalEncoder:
    def __init__(self, model_id: str = MODEL_ID) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Loading {model_id} on {self.device}...")
        self.processor = AutoProcessor.from_pretrained(model_id)
        self.model = AutoModel.from_pretrained(model_id).to(self.device)
        self.model.eval()

    @torch.inference_mode()
    def encode_batch(self, images: list[Image.Image], texts: list[str]) -> list[list[float]]:
        """Generates L2-normalized hybrid image+text embeddings in SigLIP's shared space."""
        inputs = self.processor(
            text=texts,
            images=images,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        outputs = self.model(**inputs)
        img_embeds = F.normalize(outputs.image_embeds, p=2, dim=-1)
        txt_embeds = F.normalize(outputs.text_embeds, p=2, dim=-1)

        # Weighted spherical blend, re-normalized to unit length for cosine similarity (<=>)
        blended = F.normalize(
            (IMAGE_WEIGHT * img_embeds) + ((1.0 - IMAGE_WEIGHT) * txt_embeds),
            p=2,
            dim=-1,
        )
        return blended.cpu().tolist()


def create_hnsw_index() -> None:
    """Builds an HNSW cosine-distance index after bulk loading for fast retrieval."""
    logger.info("Creating HNSW cosine similarity index on postcards.embedding...")
    with engine.begin() as conn:
        conn.execute(
            text(
                """
                CREATE INDEX IF NOT EXISTS ix_postcards_embedding_hnsw
                ON postcards
                USING hnsw (embedding vector_cosine_ops)
                WITH (m = 16, ef_construction = 64)
                """
            )
        )


def run_indexing() -> None:

    if not MANIFEST_PATH.exists():
        raise FileNotFoundError(f"Manifest not found at {MANIFEST_PATH}")

    #Create database if it doesn't exist and initialize tables/extensions.
    init_db()

    # Skip item_ids already indexed so the script is safely resumable
    with SessionLocal() as session:
        existing_ids = set(session.scalars(select(Postcard.item_id)).all())
    logger.info(f"Found {len(existing_ids)} postcards already indexed in PostgreSQL.")

    records_to_index: list[dict[str, Any]] = list()
    
    with MANIFEST_PATH.open("r", encoding="utf-8") as f:
        for line in f:

            if not line.strip():
                continue

            row = json.loads(line)
            
            if row["item_id"] in existing_ids:
                continue
            paths = row.get("local_image_paths") or list()

            if paths and Path(paths[0]).exists():
                records_to_index.append(row)
            else:
                logger.warning(f"Skipping postcard {row['item_id']} due to missing image path.")



    if not records_to_index:
        logger.info("No new postcards to index.")
        create_hnsw_index()
        return

    logger.info(f"Encoding and indexing {len(records_to_index)} new postcards...")

    encoder = MultimodalEncoder()

    total_indexed = 0
    for start in range(0, len(records_to_index), BATCH_SIZE):
        batch = records_to_index[start : start + BATCH_SIZE]
        pil_images: list[Image.Image] = list()
        captions: list[str] = list()
        valid_rows: list[dict[str, Any]] = list()

        for row in batch:
            
            img_path = Path(row.get("local_image_paths")[0])
            
            try:
                with Image.open(img_path) as im:
                    pil_images.append(im.convert("RGB"))
                state, city = parse_state_and_city(row.get("locations") or list())
                year, decade = parse_year_and_decade(row.get("date"))
                captions.append(build_caption_text(row, state, year))
                valid_rows.append(
                    {
                        "item_id": row["item_id"],
                        "title": row.get("title", "Untitled"),
                        "image_path": str(img_path),
                        "source_url": row.get("source_url", ""),
                        "state": state,
                        "city": city,
                        "year": year,
                        "decade": decade,
                        "date_raw": row.get("date"),
                        "subjects": row.get("subjects") or list(),
                        "description": row.get("description") or list(),
                    }
                )
            except Exception as exc:
                logger.warning(f"Skipping unreadable image {img_path}: {exc}")

        if not valid_rows:
            continue

        vectors = encoder.encode_batch(pil_images, captions)
        for row_dict, vec in zip(valid_rows, vectors):
            row_dict["embedding"] = vec

        stmt = pg_insert(Postcard).values(valid_rows)
        stmt = stmt.on_conflict_do_update(
            index_elements=[Postcard.item_id],
            set_={
                "title": stmt.excluded.title,
                "image_path": stmt.excluded.image_path,
                "source_url": stmt.excluded.source_url,
                "state": stmt.excluded.state,
                "city": stmt.excluded.city,
                "year": stmt.excluded.year,
                "decade": stmt.excluded.decade,
                "date_raw": stmt.excluded.date_raw,
                "subjects": stmt.excluded.subjects,
                "description": stmt.excluded.description,
                "embedding": stmt.excluded.embedding,
            },
        )

        with SessionLocal() as session:
            session.execute(stmt)
            session.commit()

        total_indexed += len(valid_rows)
        logger.info(f"Indexed {total_indexed}/{len(records_to_index)} postcards...")

    create_hnsw_index()
    logger.info("Multimodal indexing complete!")

if __name__ == "__main__":
    run_indexing()
