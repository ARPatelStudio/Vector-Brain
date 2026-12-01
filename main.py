import os

# Set ONNX/HuggingFace low-memory & zero-telemetry defaults BEFORE importing fastembed
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import re
import hmac
import json
import time
import logging
import asyncio
import datetime
import threading
from collections import OrderedDict, defaultdict, deque
from contextlib import asynccontextmanager
from typing import Any, Dict, List, Optional, Tuple

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

try:
    from fastembed import TextEmbedding
except ImportError:
    TextEmbedding = None

try:
    from pinecone import Pinecone, ServerlessSpec
except ImportError:
    Pinecone = None
    ServerlessSpec = None

# ==========================================
# 🪵 LOGS SETUP (Zero-Leak Production Hygiene)
# ==========================================
logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

# Silence verbose outbound HTTP & SDK loggers so Render logs stay clean and secret-free
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)
logging.getLogger("urllib3").setLevel(logging.WARNING)
logging.getLogger("pinecone").setLevel(logging.WARNING)
logging.getLogger("pinecone_plugin_interface").setLevel(logging.WARNING)

load_dotenv()

START_TIME = time.time()


def _redact_secrets(text: str) -> str:
    """Masks accidental API keys, Pinecone keys, or Bearer tokens before writing logs or responses."""
    cleaned = re.sub(r"([?&](?:key|api_key|token)=)[^&\s'\"]+", r"\1***", str(text or ""), flags=re.IGNORECASE)
    cleaned = re.sub(r"(Bearer\s+)[A-Za-z0-9._\-]+", r"\1***", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(pcsk_[A-Za-z0-9_\-]+)\b", "pcsk_***", cleaned)
    return cleaned


# 🚀 Security Key (Accepts SAARTHI_SERVER_KEY, SAARTHI_API_KEY, or ROUTER_API_KEY across all 4 Render nodes)
DEFAULT_FALLBACK_KEY = "AmitPatel_Jarvis_Core_2026"
_ENV_SERVER_KEY = (os.getenv("SAARTHI_SERVER_KEY") or "").strip()
_ENV_API_KEY = (os.getenv("SAARTHI_API_KEY") or "").strip()
_ENV_ROUTER_KEY = (os.getenv("ROUTER_API_KEY") or "").strip()
VALID_AUTH_KEYS: List[str] = [k for k in dict.fromkeys((_ENV_SERVER_KEY, _ENV_API_KEY, _ENV_ROUTER_KEY)) if k]
if not VALID_AUTH_KEYS:
    VALID_AUTH_KEYS = [DEFAULT_FALLBACK_KEY]
    logger.warning("⚠️ Neither SAARTHI_SERVER_KEY nor SAARTHI_API_KEY set — using fallback default key. Set env var in Render!")

# Core Vector Engine Config (100% Backward-Compatible Defaults)
EMBED_MODEL_NAME = (os.getenv("EMBED_MODEL_NAME") or "sentence-transformers/all-MiniLM-L6-v2").strip()
PINECONE_API_KEY = (os.getenv("PINECONE_API_KEY") or "").strip()
PINECONE_INDEX_NAME = (os.getenv("PINECONE_INDEX_NAME") or "saarthi-deep-memory").strip()
PINECONE_CLOUD = (os.getenv("PINECONE_CLOUD") or "aws").strip()
PINECONE_REGION = (os.getenv("PINECONE_REGION") or "us-east-1").strip()
PINECONE_METRIC = (os.getenv("PINECONE_METRIC") or "cosine").strip()
DEFAULT_VECTOR_DIM = int(os.getenv("PINECONE_DIMENSION", "384"))
FASTEMBED_THREADS = max(1, int(os.getenv("FASTEMBED_THREADS", "2")))

MAX_TEXT_CHARS = 8000
MAX_METADATA_TEXT_CHARS = 6000
MAX_METADATA_BYTES = 36_000
EMBED_CACHE_MAX_SIZE = 256
INIT_RETRY_COOLDOWN_SEC = 30
PINECONE_RETRY_ATTEMPTS = 2

RATE_LIMIT_WINDOW = 60
RATE_LIMIT_MAX_REQUESTS = 90
RATE_LIMIT_EXEMPT_PATHS = {"/", "/health"}
_request_log = defaultdict(deque)


# ==============================================================================
# 🛠️ HELPER UTILITIES (Pinecone SDK Dual-Compat + Metadata Sanitizer)
# ==============================================================================
def _get_field(obj: Any, key: str, default: Any = None) -> Any:
    """Safely reads fields from both dict responses and Pinecone SDK v5+/v10+ objects."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    val = getattr(obj, key, None)
    if val is not None:
        return val
    try:
        return obj[key]
    except Exception:
        return default


def _sanitize_metadata(raw_meta: Optional[Dict[str, Any]], text: str) -> Dict[str, Any]:
    """
    Cleans metadata so Pinecone never rejects payloads with HTTP 400:
    - Removes None values (e.g., failed Cloudinary URLs)
    - Flattens unsupported nested dicts/objects into compact strings
    - Enforces Pinecone's metadata size limit safely while preserving `text_content`
    """
    clean: Dict[str, Any] = {}
    source = raw_meta if isinstance(raw_meta, dict) else {}

    for k, v in source.items():
        key_str = str(k).strip()[:120]
        if not key_str or v is None:
            continue
        if isinstance(v, (bool, int, float)):
            clean[key_str] = v
        elif isinstance(v, str):
            clean[key_str] = v[:2000]
        elif isinstance(v, list):
            # Pinecone allows list of strings only
            str_list = [str(item)[:200] for item in v if item is not None][:50]
            if str_list:
                clean[key_str] = str_list
        else:
            try:
                clean[key_str] = json.dumps(v, default=str)[:1000]
            except Exception:
                clean[key_str] = str(v)[:1000]

    clean["text_content"] = (text or "")[:MAX_METADATA_TEXT_CHARS]
    clean.setdefault("updated_at_utc", datetime.datetime.now(datetime.timezone.utc).isoformat())

    # Enforce safe byte budget under Pinecone's 40KB hard metadata cap
    encoded = json.dumps(clean, ensure_ascii=False).encode("utf-8")
    if len(encoded) > MAX_METADATA_BYTES:
        excess = len(encoded) - MAX_METADATA_BYTES + 256
        keep_len = max(256, len(clean["text_content"]) - excess)
        clean["text_content"] = clean["text_content"][:keep_len]

    return clean


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip())[:MAX_TEXT_CHARS]


# ==============================================================================
# 🧠🌲 UNIVERSAL SELF-HEALING VECTOR BRAIN ORCHESTRATOR (Mark 53.2 — 30 Nov 2026)
# Developed By: ARK PATEL STUDIO & AR PATEL STUDIO (Amit Patel — India)
# ==============================================================================
class VectorBrainOrchestrator:
    """Thread-safe, ultra-low-memory FastEmbed (ONNX) + Pinecone Serverless orchestrator."""

    def __init__(self):
        self._init_lock = threading.Lock()
        self._embed_lock = threading.Lock()
        self._cache_lock = threading.Lock()

        self.embed_model: Any = None
        self.embed_dimension: int = DEFAULT_VECTOR_DIM
        self.pc: Any = None
        self.pc_index: Any = None

        self.last_embed_init_attempt: float = 0.0
        self.last_pc_init_attempt: float = 0.0
        self.last_embed_error: Optional[str] = None
        self.last_pc_error: Optional[str] = None

        self._query_cache: "OrderedDict[str, List[float]]" = OrderedDict()
        self._metrics: Dict[str, Any] = {
            "total_upserts": 0,
            "total_searches": 0,
            "total_deletes": 0,
            "embed_cache_hits": 0,
            "embed_cache_misses": 0,
            "last_activity_utc": None,
        }

    # --------------------------------------------------------------------------
    # 🔄 SELF-HEALING INITIALIZATION (Non-Blocking & Retry Safe)
    # --------------------------------------------------------------------------
    def init_embed_model(self, force: bool = False) -> bool:
        if self.embed_model is not None and not force:
            return True
        if TextEmbedding is None:
            self.last_embed_error = "fastembed library not installed"
            return False

        now = time.time()
        with self._init_lock:
            if self.embed_model is not None and not force:
                return True
            if not force and (now - self.last_embed_init_attempt) < INIT_RETRY_COOLDOWN_SEC:
                return False
            self.last_embed_init_attempt = now

            logger.info(f"⏳ Loading FastEmbed Model ({EMBED_MODEL_NAME}, threads={FASTEMBED_THREADS})...")
            try:
                try:
                    model = TextEmbedding(model_name=EMBED_MODEL_NAME, threads=FASTEMBED_THREADS)
                except TypeError:
                    model = TextEmbedding(model_name=EMBED_MODEL_NAME)

                # Warmup & detect exact vector dimension dynamically
                probe_vec = list(model.embed(["saarthi warmup"]))[0]
                self.embed_dimension = len(probe_vec)
                self.embed_model = model
                self.last_embed_error = None
                logger.info(
                    f"🟢 FastEmbed Loaded Successfully in Ultra-Low Memory Mode "
                    f"(model={EMBED_MODEL_NAME}, dim={self.embed_dimension})!"
                )
                return True
            except Exception as err:
                safe_err = _redact_secrets(str(err))
                self.embed_model = None
                self.last_embed_error = safe_err
                logger.error(f"🔴 FastEmbed Load Error: {safe_err}")
                return False

    def init_pinecone(self, force: bool = False) -> bool:
        if self.pc_index is not None and not force:
            return True
        if Pinecone is None or ServerlessSpec is None:
            self.last_pc_error = "pinecone SDK not installed"
            return False

        api_key = (os.getenv("PINECONE_API_KEY") or PINECONE_API_KEY).strip()
        if not api_key:
            self.last_pc_error = "PINECONE_API_KEY missing"
            logger.warning("⚠️ PINECONE_API_KEY is missing from environment variables!")
            return False

        now = time.time()
        with self._init_lock:
            if self.pc_index is not None and not force:
                return True
            if not force and (now - self.last_pc_init_attempt) < INIT_RETRY_COOLDOWN_SEC:
                return False
            self.last_pc_init_attempt = now

            try:
                pc = Pinecone(api_key=api_key)
                raw_indexes = pc.list_indexes()
                index_iterable = _get_field(raw_indexes, "indexes", raw_indexes) or []
                existing_names = [
                    str(_get_field(idx, "name", "")).strip()
                    for idx in index_iterable
                    if _get_field(idx, "name", "")
                ]

                if PINECONE_INDEX_NAME not in existing_names:
                    logger.info(
                        f"⏳ Creating Pinecone Serverless Index '{PINECONE_INDEX_NAME}' "
                        f"(dim={self.embed_dimension}, metric={PINECONE_METRIC}, {PINECONE_CLOUD}/{PINECONE_REGION})..."
                    )
                    pc.create_index(
                        name=PINECONE_INDEX_NAME,
                        dimension=self.embed_dimension,
                        metric=PINECONE_METRIC,
                        spec=ServerlessSpec(cloud=PINECONE_CLOUD, region=PINECONE_REGION),
                    )
                    # Wait cleanly until serverless index reports ready (max 45s)
                    deadline = time.time() + 45.0
                    while time.time() < deadline:
                        try:
                            desc = pc.describe_index(PINECONE_INDEX_NAME)
                            status_obj = _get_field(desc, "status", {})
                            if _get_field(status_obj, "ready", False):
                                break
                        except Exception:
                            pass
                        time.sleep(1.5)
                    logger.info("✅ Pinecone Index Created & Ready!")

                self.pc = pc
                self.pc_index = pc.Index(PINECONE_INDEX_NAME)
                self.last_pc_error = None
                logger.info(f"🟢 Pinecone Index '{PINECONE_INDEX_NAME}' Connected!")
                return True
            except Exception as pc_err:
                safe_err = _redact_secrets(str(pc_err))
                self.pc = None
                self.pc_index = None
                self.last_pc_error = safe_err
                logger.error(f"🔴 Pinecone Init Error: {safe_err}")
                return False

    def initialize_all(self, force: bool = False) -> Dict[str, bool]:
        model_ok = self.init_embed_model(force=force)
        pc_ok = self.init_pinecone(force=force)
        return {"model_loaded": model_ok, "pinecone_connected": pc_ok}

    def ensure_ready(self, require_embed: bool = True, require_pinecone: bool = True):
        if require_embed and self.embed_model is None:
            self.init_embed_model(force=False)
        if require_pinecone and self.pc_index is None:
            self.init_pinecone(force=False)
        if require_embed and self.embed_model is None:
            raise HTTPException(status_code=503, detail=f"Embed model unavailable: {self.last_embed_error or 'initializing'}")
        if require_pinecone and self.pc_index is None:
            raise HTTPException(status_code=503, detail=f"Pinecone unavailable: {self.last_pc_error or 'not configured'}")

    # --------------------------------------------------------------------------
    # 🧬 EMBEDDING ENGINE (LRU Cached + Thread-Safe ONNX Batching)
    # --------------------------------------------------------------------------
    def embed_single(self, text: str, use_cache: bool = True) -> List[float]:
        clean = _normalize_text(text)
        if not clean:
            raise HTTPException(status_code=400, detail="Text cannot be empty")

        if use_cache:
            with self._cache_lock:
                cached = self._query_cache.get(clean)
                if cached is not None:
                    self._query_cache.move_to_end(clean)
                    self._metrics["embed_cache_hits"] += 1
                    return cached
                self._metrics["embed_cache_misses"] += 1

        with self._embed_lock:
            vec_arr = list(self.embed_model.embed([clean]))[0]
        vec_list = vec_arr.tolist() if hasattr(vec_arr, "tolist") else [float(x) for x in vec_arr]

        if use_cache:
            with self._cache_lock:
                self._query_cache[clean] = vec_list
                if len(self._query_cache) > EMBED_CACHE_MAX_SIZE:
                    self._query_cache.popitem(last=False)

        return vec_list

    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        cleaned = [_normalize_text(t) for t in texts]
        with self._embed_lock:
            raw_vecs = list(self.embed_model.embed(cleaned))
        return [v.tolist() if hasattr(v, "tolist") else [float(x) for x in v] for v in raw_vecs]

    # --------------------------------------------------------------------------
    # 🌲 PINECONE OPERATIONS WITH TRANSIENT RETRY
    # --------------------------------------------------------------------------
    def _run_pinecone_with_retry(self, fn):
        last_exc: Optional[Exception] = None
        for attempt in range(1, PINECONE_RETRY_ATTEMPTS + 1):
            try:
                return fn()
            except Exception as exc:
                last_exc = exc
                logger.warning(f"⚠️ Pinecone operation attempt {attempt}/{PINECONE_RETRY_ATTEMPTS} failed: {_redact_secrets(str(exc))}")
                if attempt < PINECONE_RETRY_ATTEMPTS:
                    time.sleep(0.8)
                    self.init_pinecone(force=True)
        raise last_exc if last_exc is not None else RuntimeError("Pinecone operation failed")

    def upsert_one(self, item_id: str, text: str, metadata: Dict[str, Any], namespace: str = "") -> Dict[str, Any]:
        self.ensure_ready(require_embed=True, require_pinecone=True)
        clean_id = (item_id or "").strip()
        clean_text = _normalize_text(text)
        if not clean_id or not clean_text:
            raise HTTPException(status_code=400, detail="Both 'id' and 'text' are required")

        vector = self.embed_single(clean_text, use_cache=False)
        safe_meta = _sanitize_metadata(metadata, clean_text)

        kwargs: Dict[str, Any] = {
            "vectors": [{"id": clean_id, "values": vector, "metadata": safe_meta}]
        }
        if namespace:
            kwargs["namespace"] = namespace

        self._run_pinecone_with_retry(lambda: self.pc_index.upsert(**kwargs))
        self._metrics["total_upserts"] += 1
        self._metrics["last_activity_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        logger.info(f"✅ Upserted memory ID: {clean_id} (ns='{namespace or 'default'}')")
        return {
            "success": True,
            "id": clean_id,
            "namespace": namespace or "default",
            "dimension": len(vector),
            "message": "Memory embedded and locked in Pinecone.",
        }

    def upsert_batch(self, items: List[Dict[str, Any]], namespace: str = "") -> Dict[str, Any]:
        self.ensure_ready(require_embed=True, require_pinecone=True)
        valid_items = [
            {"id": str(it["id"]).strip(), "text": _normalize_text(str(it["text"])), "metadata": it.get("metadata") or {}}
            for it in items
            if str(it.get("id", "")).strip() and str(it.get("text", "")).strip()
        ]
        if not valid_items:
            raise HTTPException(status_code=400, detail="No valid items provided for batch upsert")

        vectors = self.embed_batch([it["text"] for it in valid_items])
        records = [
            {
                "id": it["id"],
                "values": vec,
                "metadata": _sanitize_metadata(it["metadata"], it["text"]),
            }
            for it, vec in zip(valid_items, vectors)
        ]

        # Chunk in groups of 50 to stay well within Pinecone request size caps
        upserted_count = 0
        for start in range(0, len(records), 50):
            chunk = records[start : start + 50]
            kwargs: Dict[str, Any] = {"vectors": chunk}
            if namespace:
                kwargs["namespace"] = namespace
            self._run_pinecone_with_retry(lambda kw=kwargs: self.pc_index.upsert(**kw))
            upserted_count += len(chunk)

        self._metrics["total_upserts"] += upserted_count
        self._metrics["last_activity_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        logger.info(f"✅ Batch upserted {upserted_count} memories (ns='{namespace or 'default'}')")
        return {
            "success": True,
            "upserted_count": upserted_count,
            "namespace": namespace or "default",
        }

    def search(
        self,
        query: str,
        top_k: int = 3,
        namespace: str = "",
        metadata_filter: Optional[Dict[str, Any]] = None,
        min_score: float = 0.0,
    ) -> Dict[str, Any]:
        self.ensure_ready(require_embed=True, require_pinecone=True)
        clean_query = _normalize_text(query)
        if not clean_query:
            return {"matches": []}

        vector = self.embed_single(clean_query, use_cache=True)
        kwargs: Dict[str, Any] = {
            "vector": vector,
            "top_k": min(max(int(top_k or 3), 1), 50),
            "include_metadata": True,
        }
        if namespace:
            kwargs["namespace"] = namespace
        if metadata_filter:
            kwargs["filter"] = metadata_filter

        res = self._run_pinecone_with_retry(lambda: self.pc_index.query(**kwargs))
        raw_matches = _get_field(res, "matches", []) or []

        matches: List[Dict[str, Any]] = []
        for m in raw_matches:
            score_val = float(_get_field(m, "score", 0.0) or 0.0)
            if score_val < min_score:
                continue
            meta_raw = _get_field(m, "metadata", {}) or {}
            matches.append({
                "id": str(_get_field(m, "id", "")),
                "score": round(score_val, 6),
                "metadata": dict(meta_raw) if isinstance(meta_raw, dict) else {},
            })

        self._metrics["total_searches"] += 1
        self._metrics["last_activity_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        return {"matches": matches, "count": len(matches), "namespace": namespace or "default"}

    def delete_ids(self, ids: List[str], namespace: str = "") -> Dict[str, Any]:
        self.ensure_ready(require_embed=False, require_pinecone=True)
        clean_ids = [str(i).strip() for i in ids if str(i).strip()]
        if not clean_ids:
            raise HTTPException(status_code=400, detail="At least one valid ID is required")

        kwargs: Dict[str, Any] = {"ids": clean_ids}
        if namespace:
            kwargs["namespace"] = namespace

        self._run_pinecone_with_retry(lambda: self.pc_index.delete(**kwargs))
        self._metrics["total_deletes"] += len(clean_ids)
        self._metrics["last_activity_utc"] = datetime.datetime.now(datetime.timezone.utc).isoformat()
        logger.info(f"🗑️ Deleted {len(clean_ids)} memory ID(s) (ns='{namespace or 'default'}')")
        return {"success": True, "deleted_count": len(clean_ids), "namespace": namespace or "default"}

    def get_index_stats(self) -> Dict[str, Any]:
        index_stats: Dict[str, Any] = {}
        if self.pc_index is not None:
            try:
                raw = self.pc_index.describe_index_stats()
                ns_raw = _get_field(raw, "namespaces", {}) or {}
                ns_summary = {
                    str(k): int(_get_field(v, "vector_count", 0) or 0)
                    for k, v in (ns_raw.items() if isinstance(ns_raw, dict) else [])
                }
                index_stats = {
                    "dimension": _get_field(raw, "dimension", self.embed_dimension),
                    "total_vector_count": int(_get_field(raw, "total_vector_count", 0) or 0),
                    "index_fullness": _get_field(raw, "index_fullness", 0.0),
                    "namespaces": ns_summary,
                }
            except Exception as exc:
                index_stats = {"error": _redact_secrets(str(exc))}

        with self._cache_lock:
            cache_len = len(self._query_cache)

        return {
            "engine": "Saarthi Vector Brain Mark 53.2 (ONNX FastEmbed + Pinecone Serverless)",
            "uptime_sec": int(time.time() - START_TIME),
            "model_name": EMBED_MODEL_NAME,
            "model_loaded": self.embed_model is not None,
            "dimension": self.embed_dimension,
            "pinecone_index": PINECONE_INDEX_NAME,
            "pinecone_connected": self.pc_index is not None,
            "last_embed_error": self.last_embed_error,
            "last_pc_error": self.last_pc_error,
            "query_cache_size": cache_len,
            "metrics": dict(self._metrics),
            "index_stats": index_stats,
        }


vector_brain = VectorBrainOrchestrator()


# ==========================================
# 🔄 LIFESPAN & BACKGROUND MAINTENANCE
# ==========================================
async def _cleanup_rate_limiter():
    while True:
        await asyncio.sleep(300)
        try:
            now = time.time()
            dead_ips = [ip for ip, dq in list(_request_log.items()) if not dq or now - dq[-1] > RATE_LIMIT_WINDOW * 2]
            for ip in dead_ips:
                _request_log.pop(ip, None)
        except Exception:
            pass


async def _background_boot_vector_brain():
    try:
        await asyncio.to_thread(vector_brain.initialize_all, True)
    except Exception as exc:
        logger.error(f"🔴 Background Vector Brain boot error: {_redact_secrets(str(exc))}")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    logger.info("🚀 Saarthi Vector Brain (Render 2 • Mark 53.2) booting in Non-Blocking Ultra-Low Memory Mode...")
    boot_task = asyncio.create_task(_background_boot_vector_brain())
    rate_task = asyncio.create_task(_cleanup_rate_limiter())
    try:
        yield
    finally:
        boot_task.cancel()
        rate_task.cancel()


app = FastAPI(title="Saarthi Vector Brain (Render 2)", version="53.2.0", lifespan=lifespan)

ALLOWED_ORIGINS_ENV = os.getenv("ALLOWED_ORIGINS", "*")
if ALLOWED_ORIGINS_ENV.strip() == "*":
    origins, allow_creds = ["*"], False
else:
    origins, allow_creds = [o.strip() for o in ALLOWED_ORIGINS_ENV.split(",") if o.strip()], True

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=allow_creds,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.middleware("http")
async def rate_limiter(request: Request, call_next):
    if request.url.path in RATE_LIMIT_EXEMPT_PATHS:
        return await call_next(request)

    forwarded = (request.headers.get("x-forwarded-for") or "").split(",")[0].strip()
    client_ip = forwarded or (request.client.host if request.client else "unknown")
    now = time.time()
    dq = _request_log[client_ip]
    while dq and now - dq[0] > RATE_LIMIT_WINDOW:
        dq.popleft()
    if len(dq) >= RATE_LIMIT_MAX_REQUESTS:
        return JSONResponse(status_code=429, content={"error": "Vector server rate limit exceeded."})
    dq.append(now)
    return await call_next(request)


async def verify_vector_api_key(
    x_api_key: Optional[str] = Header(default=None),
    authorization: Optional[str] = Header(default=None),
):
    candidate = (x_api_key or "").strip()
    if not candidate and authorization and authorization.lower().startswith("bearer "):
        candidate = authorization[7:].strip()

    if not candidate or not any(hmac.compare_digest(candidate, valid) for valid in VALID_AUTH_KEYS):
        raise HTTPException(status_code=401, detail="Unauthorized Access")
    return True


# ==========================================
# 📦 PYDANTIC MODELS (100% Backward-Compatible + Additive Batch/Filter Support)
# ==========================================
class UpsertRequest(BaseModel):
    id: str = Field(..., min_length=1, max_length=256)
    text: str = Field(..., min_length=1)
    metadata: Dict[str, Any] = Field(default_factory=dict)
    namespace: str = Field(default="")


class BatchUpsertRequest(BaseModel):
    items: List[UpsertRequest] = Field(..., min_length=1, max_length=100)
    namespace: str = Field(default="")


class SearchRequest(BaseModel):
    query: str = Field(..., min_length=1)
    top_k: int = Field(default=3, ge=1, le=50)
    namespace: str = Field(default="")
    filter: Optional[Dict[str, Any]] = Field(default=None)
    min_score: float = Field(default=0.0, ge=0.0, le=1.0)


class DeleteRequest(BaseModel):
    id: str = Field(..., min_length=1, max_length=256)
    namespace: str = Field(default="")


class BatchDeleteRequest(BaseModel):
    ids: List[str] = Field(..., min_length=1, max_length=200)
    namespace: str = Field(default="")


class EmbedRequest(BaseModel):
    text: str = Field(..., min_length=1)


# ==========================================
# 🛡️ GLOBAL EXCEPTION HANDLER
# ==========================================
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.error(f"💀 Vector Brain Error: {_redact_secrets(str(exc))}")
    return JSONResponse(status_code=500, content={"error": "Vector server error boss."})


# ==========================================
# 🚀 API ENDPOINTS (100% Compatible with Render 1 + DevOps Monitor)
# ==========================================
@app.api_route("/", methods=["GET", "HEAD"])
async def root():
    return {
        "status": "🟢 Vector Brain Mark 53.2 is Online (Low Memory Engine Active)!",
        "pinecone_connected": vector_brain.pc_index is not None,
        "model_loaded": vector_brain.embed_model is not None,
        "uptime_sec": int(time.time() - START_TIME),
    }


@app.api_route("/health", methods=["GET", "HEAD"])
async def health_check():
    return {
        "status": "ok" if (vector_brain.pc_index is not None and vector_brain.embed_model is not None) else "warming_up",
        "version": "53.2.0",
        "uptime_sec": int(time.time() - START_TIME),
        "pinecone_connected": vector_brain.pc_index is not None,
        "model_loaded": vector_brain.embed_model is not None,
        "model_name": EMBED_MODEL_NAME,
        "dimension": vector_brain.embed_dimension,
    }


@app.post("/upsert", dependencies=[Depends(verify_vector_api_key)])
async def upsert_vector(req: UpsertRequest):
    try:
        return await asyncio.to_thread(vector_brain.upsert_one, req.id, req.text, req.metadata, req.namespace)
    except HTTPException:
        raise
    except Exception as e:
        safe_err = _redact_secrets(str(e))
        logger.error(f"🔴 Upsert error: {safe_err}")
        raise HTTPException(status_code=500, detail=safe_err)


@app.post("/upsert/batch", dependencies=[Depends(verify_vector_api_key)])
async def upsert_vectors_batch(req: BatchUpsertRequest):
    try:
        raw_items = [it.model_dump() for it in req.items]
        return await asyncio.to_thread(vector_brain.upsert_batch, raw_items, req.namespace)
    except HTTPException:
        raise
    except Exception as e:
        safe_err = _redact_secrets(str(e))
        logger.error(f"🔴 Batch upsert error: {safe_err}")
        raise HTTPException(status_code=500, detail=safe_err)


@app.post("/search", dependencies=[Depends(verify_vector_api_key)])
async def search_vector(req: SearchRequest):
    try:
        return await asyncio.to_thread(
            vector_brain.search, req.query, req.top_k, req.namespace, req.filter, req.min_score
        )
    except HTTPException:
        raise
    except Exception as e:
        safe_err = _redact_secrets(str(e))
        logger.error(f"🔴 Search error: {safe_err}")
        raise HTTPException(status_code=500, detail=safe_err)


@app.post("/delete", dependencies=[Depends(verify_vector_api_key)])
async def delete_vector(req: DeleteRequest):
    try:
        return await asyncio.to_thread(vector_brain.delete_ids, [req.id], req.namespace)
    except HTTPException:
        raise
    except Exception as e:
        safe_err = _redact_secrets(str(e))
        logger.error(f"🔴 Delete error: {safe_err}")
        raise HTTPException(status_code=500, detail=safe_err)


@app.post("/delete/batch", dependencies=[Depends(verify_vector_api_key)])
async def delete_vectors_batch(req: BatchDeleteRequest):
    try:
        return await asyncio.to_thread(vector_brain.delete_ids, req.ids, req.namespace)
    except HTTPException:
        raise
    except Exception as e:
        safe_err = _redact_secrets(str(e))
        logger.error(f"🔴 Batch delete error: {safe_err}")
        raise HTTPException(status_code=500, detail=safe_err)


@app.post("/embed", dependencies=[Depends(verify_vector_api_key)])
async def generate_embedding(req: EmbedRequest):
    try:
        await asyncio.to_thread(vector_brain.ensure_ready, True, False)
        vec = await asyncio.to_thread(vector_brain.embed_single, req.text, True)
        return {"dimension": len(vec), "model": EMBED_MODEL_NAME, "embedding": vec}
    except HTTPException:
        raise
    except Exception as e:
        safe_err = _redact_secrets(str(e))
        logger.error(f"🔴 Embed error: {safe_err}")
        raise HTTPException(status_code=500, detail=safe_err)


@app.get("/stats", dependencies=[Depends(verify_vector_api_key)])
async def vector_stats():
    return await asyncio.to_thread(vector_brain.get_index_stats)


@app.post("/reinit", dependencies=[Depends(verify_vector_api_key)])
async def reinitialize_vector_brain():
    status = await asyncio.to_thread(vector_brain.initialize_all, True)
    return {"success": all(status.values()), **status}


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 10000))
    uvicorn.run(app, host="0.0.0.0", port=port)
