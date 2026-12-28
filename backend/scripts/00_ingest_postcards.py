# Download and ingest postcards from the Library of Congress into local storage and manifest.
#
# Prequisites:
#    backend directory: uv init --package --python 3.14
#    scripts directory: uv add --group scripts httpx pillow pydantic
#
# Usage:
#   uv run 00_ingest_postcards.py

import asyncio
import io
import json
import logging
import random
import re
from pathlib import Path
from typing import Any
from collections import Counter

import httpx
from PIL import Image
from pydantic import BaseModel, Field, field_validator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger("postcard_ingest")

# --- Configuration ---
LOC_SEARCH_URL = "https://www.loc.gov/search/"
BACKEND_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = BACKEND_ROOT / "data" / "postcards"
IMAGES_DIR = OUTPUT_DIR / "images"
MANIFEST_PATH = OUTPUT_DIR / "manifest.jsonl"

TARGET_COUNT = 5000          # Total postcards to collect across all buckets
PER_BUCKET_LIMIT = 200        # Max postcards per state (25 states * 200 = 5,000)
PAGE_SIZE = 50                # Results per search API call
MAX_CONCURRENT_DOWNLOADS = 3  # Polite image concurrency for tile.loc.gov
MAX_RETRIES = 5               # Exponential backoff attempts
MIN_IMAGE_WIDTH = 500         # Reject tiny thumbnails (e.g., 150x97)
MAX_IMAGE_WIDTH = 1024        # Downscale huge scans to keep files ~100-150 KB
WEBP_QUALITY = 82

# Geographically diverse U.S. states (25 states across Northeast, South, Midwest, West)
US_STATES = [
    "new york", "pennsylvania", "massachusetts", "new jersey", "maine",
    "virginia", "florida", "louisiana", "georgia", "texas",
    "illinois", "ohio", "michigan", "minnesota", "missouri",
    "wisconsin", "california", "washington", "oregon", "colorado",
    "arizona", "utah", "montana", "new mexico", "hawaii",
]

# Five 20-year slices covering 1890-1990 (40 postcards per state/era slice)
DATE_RANGES = [
    "1890/1909",  # Pioneer & Golden Age postcards
    "1910/1929",  # Divided Back & White Border era
    "1930/1949",  # Linen & early Photochrom era
    "1950/1969",  # Mid-century Photochrom era
    "1970/1990",  # Late 20th-century Chrome postcards
]


def _url_advertised_width(url: str) -> int | None:
    """Extracts width hint from LOC image URLs (e.g., '#h=97&w=150' or '_150px.jpg')."""
    frag_match = re.search(r"[#&?]w=(\d+)", url)
    if frag_match:
        return int(frag_match.group(1))
    px_match = re.search(r"_(\d+)px\.", url)
    if px_match:
        return int(px_match.group(1))
    return None


# --- Pydantic Models ---
class PostcardRecord(BaseModel):
    item_id: str
    bucket: str = ""
    title: str
    date: str | None = None
    subjects: list[str] = Field(default_factory=list)
    locations: list[str] = Field(default_factory=list)
    description: list[str] = Field(default_factory=list)
    source_url: str
    image_urls: list[str]
    local_image_paths: list[str] = Field(default_factory=list)


    @field_validator("item_id", mode="before")
    @classmethod
    def extract_clean_id(cls, v: Any) -> str:
        return str(v).rstrip("/").split("/")[-1]

    @field_validator("subjects", "locations", "description", mode="before")
    @classmethod
    def ensure_list(cls, v: Any) -> list[str]:
        if v is None:
            return list()
        if isinstance(v, str):
            return [v]
        return [str(item) for item in v if item]

    @field_validator("image_urls", mode="before")
    @classmethod
    def filter_valid_images(cls, v: Any) -> list[str]:
        if not isinstance(v, list):
            return list()
        valid: list[str] = list()
        for url in v:
            if not isinstance(url, str) or not url.startswith("http") or ".gif" in url.lower():
                continue
            advertised_w = _url_advertised_width(url)
            if advertised_w is not None and advertised_w < MIN_IMAGE_WIDTH:
                continue
            valid.append(url)
        return valid


# --- Image Processing ---
def process_and_save_webp(raw_bytes: bytes, dest_path: Path) -> bool:
    """Validates minimum width, resizes large scans, and saves as optimized WebP."""
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            if img.width < MIN_IMAGE_WIDTH:
                logger.debug(
                    f"Skipping {dest_path.name}: width {img.width}px < {MIN_IMAGE_WIDTH}px"
                )
                return False

            if img.mode in ("RGBA", "P"):
                img = img.convert("RGB")

            if img.width > MAX_IMAGE_WIDTH:
                ratio = MAX_IMAGE_WIDTH / float(img.width)
                new_height = int(float(img.height) * ratio)
                img = img.resize((MAX_IMAGE_WIDTH, new_height), Image.Resampling.LANCZOS)

            dest_path.parent.mkdir(parents=True, exist_ok=True)
            img.save(dest_path, format="WEBP", quality=WEBP_QUALITY, method=6)
        return True
    except Exception as exc:
        logger.warning(f"Failed to process image {dest_path.name}: {exc}")
        return False

# --- Resilient HTTP Helper with Exponential Backoff ---
async def get_with_backoff(
    client: httpx.AsyncClient,
    url: str,
    params: dict[str, Any] | None = None,
    label: str = "request",
) -> httpx.Response | None:
    """Performs HTTP GET with exponential backoff + jitter for 429/503 and timeouts."""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            resp = await client.get(url, params=params, timeout=60.0)

            # LOC returns 404 when 'sp' exceeds the total number of pages for a query
            if resp.status_code == 404:
                logger.info(f"HTTP 404 on {label} (end of available pages).")
                return None

            if resp.status_code in (429, 502, 503, 504):
                retry_after = resp.headers.get("Retry-After")
                if retry_after and retry_after.isdigit():
                    wait = float(retry_after) + random.uniform(0.5, 2.0)
                else:
                    wait = (2 ** attempt) * 3 + random.uniform(1.0, 4.0)

                logger.warning(
                    f"HTTP {resp.status_code} on {label} (attempt {attempt}/{MAX_RETRIES}). "
                    f"Backing off for {wait:.1f}s..."
                )
                await asyncio.sleep(wait)
                continue

            resp.raise_for_status()
            return resp

        except httpx.HTTPError as exc:
            if attempt == MAX_RETRIES:
                logger.error(f"{label} failed permanently after {MAX_RETRIES} attempts: {repr(exc)}")
                return None

            wait = (2 ** attempt) * 2 + random.uniform(0.5, 2.5)
            logger.warning(
                f"{label} attempt {attempt}/{MAX_RETRIES} failed ({repr(exc)}). "
                f"Retrying in {wait:.1f}s..."
            )
            await asyncio.sleep(wait)

    return None


async def fetch_search_page(
    client: httpx.AsyncClient,
    page: int,
    date_range: str,
    state: str | None = None,
    sort_by: str = "date",
) -> list[dict[str, Any]]:
    """Fetches a page of U.S. postcards filtered by optional state and date range."""
    facets = f"online-format:image|subject:postcards|location:united states"
    if state:
        facets += f"|location:{state}"

    params = {
        "fo": "json",
        "c": PAGE_SIZE,
        "sp": page,
        "dates": date_range,
        "sb": sort_by,
        "fa": facets,
    }
    scope = state.title() if state else "All US (Fallback)"
    resp = await get_with_backoff(
        client,
        LOC_SEARCH_URL,
        params=params,
        label=f"{scope} [{date_range}] page {page}",
    )
    if resp is None:
        return list()

    return resp.json().get("results") or list()


async def download_and_process_item(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    record: PostcardRecord,
) -> PostcardRecord | None:
    """Downloads the highest-res image for a validated record and resizes locally."""
    if not record.image_urls:
        return None

    best_url = record.image_urls[-1]
    dest_file = IMAGES_DIR / f"{record.item_id}_0.webp"

    if dest_file.exists():
        record.local_image_paths.append(str(dest_file))
        return record

    async with semaphore:
        await asyncio.sleep(random.uniform(0.25, 0.7))
        resp = await get_with_backoff(client, best_url, label=f"image {record.item_id}")
        if resp is None:
            return None

        success = await asyncio.to_thread(process_and_save_webp, resp.content, dest_file)
        if success:
            record.local_image_paths.append(str(dest_file))
            return record

    return None


def _infer_bucket_from_record(row: dict[str, Any]) -> str | None:
    """Matches an existing manifest record (without a 'bucket' field) to a (state, date_range) bucket."""
    locs = {loc.lower().strip() for loc in (row.get("locations") or list())}
    matched_state = next((s for s in US_STATES if s in locs), None)
    if not matched_state:
        return None

    date_str = str(row.get("date") or "")
    year_match = re.search(r"\b(18\d{2}|19\d{2})\b", date_str)
    if not year_match:
        return None

    year = int(year_match.group(1))
    for dr in DATE_RANGES:
        start_y, end_y = map(int, dr.split("/"))
        if start_y <= year <= end_y:
            return f"{matched_state}|{dr}"
    return None


# --- Main Orchestrator ---
async def _process_bucket(
    client: httpx.AsyncClient,
    semaphore: asyncio.Semaphore,
    manifest_file: Any,
    seen_ids: set[str],
    bucket_counts: Counter[str],
    state: str | None,
    date_range: str,
    sort_by: str,
    bucket_limit: int | None,
    total_collected: int,
) -> int:
    """Fetches and saves postcards for a single (state, date_range) or fallback bucket."""
    bucket_key = f"{state or 'fallback'}|{date_range}"
    bucket_collected = bucket_counts[bucket_key]

    if bucket_limit is not None and bucket_collected >= bucket_limit:
        return total_collected

    page = 1
    scope_label = state.title() if state else "Fallback All-US"
    logger.info(
        f"--- Bucket: {scope_label} | {date_range} "
        f"({bucket_collected}/{bucket_limit or 'unbounded'}, sort={sort_by}) "
        f"[Total: {total_collected}/{TARGET_COUNT}] ---"
    )

    while total_collected < TARGET_COUNT:
        if bucket_limit is not None and bucket_collected >= bucket_limit:
            break

        raw_items = await fetch_search_page(
            client,
            page=page,
            date_range=date_range,
            state=state,
            sort_by=sort_by,
        )
        if not raw_items:
            logger.info(f"No more results for {scope_label} [{date_range}].")
            break

        candidates: list[PostcardRecord] = list()
        for raw in raw_items:
            try:
                record = PostcardRecord(
                    item_id=raw.get("id", ""),
                    bucket=bucket_key,
                    title=raw.get("title", "Untitled"),
                    date=raw.get("date"),
                    subjects=raw.get("subject") or list(),
                    locations=raw.get("location") or list(),
                    description=raw.get("description") or list(),
                    source_url=raw.get("url", ""),
                    image_urls=raw.get("image_url") or list(),
                )
                if record.item_id not in seen_ids and record.image_urls:
                    candidates.append(record)
            except Exception as exc:
                logger.debug(f"Skipping malformed record: {exc}")

        tasks = [
            download_and_process_item(client, semaphore, rec)
            for rec in candidates
        ]
        completed = await asyncio.gather(*tasks)

        for item in completed:
            if item and total_collected < TARGET_COUNT:
                if bucket_limit is not None and bucket_collected >= bucket_limit:
                    break
                manifest_file.write(item.model_dump_json() + "\n")
                seen_ids.add(item.item_id)
                bucket_counts[bucket_key] += 1
                bucket_collected += 1
                total_collected += 1

        manifest_file.flush()

        await asyncio.sleep(random.uniform(3.1, 3.8))

        # Stop immediately if LOC returned fewer items than a full page
        if len(raw_items) < PAGE_SIZE:
            logger.info(f"Reached final page for {scope_label} [{date_range}].")
            break

        page += 1
        

    return total_collected


async def run_ingestion() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    IMAGES_DIR.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    bucket_counts: Counter[str] = Counter()

    if MANIFEST_PATH.exists():
        with MANIFEST_PATH.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                seen_ids.add(row["item_id"])
                b_key = row.get("bucket") or _infer_bucket_from_record(row)
                if b_key:
                    bucket_counts[b_key] += 1
        logger.info(
            f"Resuming run: {len(seen_ids)} items already in manifest across "
            f"{len(bucket_counts)} buckets."
        )

    semaphore = asyncio.Semaphore(MAX_CONCURRENT_DOWNLOADS)
    headers = {"User-Agent": "PostcardMultimodalRAG-Portfolio/1.0"}

    buckets: list[tuple[str, str]] = list()
    per_sub_bucket = max(20, PER_BUCKET_LIMIT // len(DATE_RANGES))
    for state in US_STATES:
        for date_range in DATE_RANGES:
            buckets.append((state, date_range))

    rng = random.Random(42)
    rng.shuffle(buckets)

    total_collected = len(seen_ids)

    async with httpx.AsyncClient(headers=headers, follow_redirects=True) as client:
        with MANIFEST_PATH.open("a", encoding="utf-8") as manifest_file:
            # Phase 1: Stratified state + era buckets
            for state, date_range in buckets:
                if total_collected >= TARGET_COUNT:
                    break
                sort_by = rng.choice(["date", "date_desc", "title_s"])
                total_collected = await _process_bucket(
                    client=client,
                    semaphore=semaphore,
                    manifest_file=manifest_file,
                    seen_ids=seen_ids,
                    bucket_counts=bucket_counts,
                    state=state,
                    date_range=date_range,
                    sort_by=sort_by,
                    bucket_limit=per_sub_bucket,
                    total_collected=total_collected,
                )

            # Phase 2: Fallback top-off across all U.S. locations if sparse buckets left a shortfall
            if total_collected < TARGET_COUNT:
                logger.info(
                    f"Starting fallback top-off ({total_collected}/{TARGET_COUNT} collected so far)..."
                )
                for date_range in DATE_RANGES:
                    if total_collected >= TARGET_COUNT:
                        break
                    total_collected = await _process_bucket(
                        client=client,
                        semaphore=semaphore,
                        manifest_file=manifest_file,
                        seen_ids=seen_ids,
                        bucket_counts=bucket_counts,
                        state=None,
                        date_range=date_range,
                        sort_by="title_s",
                        bucket_limit=None,  # Fill as much as needed up to TARGET_COUNT
                        total_collected=total_collected,
                    )

    logger.info(f"Ingestion complete. Total postcards saved: {total_collected}")


if __name__ == "__main__":
    asyncio.run(run_ingestion())
