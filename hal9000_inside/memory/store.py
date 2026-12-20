"""Conversational memory store integrating SQLite for dialogue history and Qdrant for semantic search.

Schema v2 supports:
- timestamped dialogue in SQLite
- long-term facts, preferences, relationships in embedded Qdrant + SQLite
- schema migrations (v1 -> v2)
- provenance, model_id, confidence, salience, access counts, last_accessed_at, expires_at, episode_id, source_urls
- episodes table for structured session tracking
- turn_telemetry table for latency, routing, errors, token counts, surprise scoring
- multi-factor retrieval: cosine * salience * recency with access_count tracking
"""

import contextlib
import datetime
import json
import logging
import math
import os
import sqlite3
import uuid
from typing import Any, Dict, Generator, List, Optional
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from .embeddings import MultilingualE5Embedder

logger = logging.getLogger(__name__)

DEFAULT_DATA_DIR = os.environ.get("SNAP_USER_COMMON") or os.path.expanduser("~/.local/share/hal9000-inside")
COLLECTION_NAME = "hal9000_memories"
VECTOR_DIM = 384
CURRENT_SCHEMA_VERSION = 2

# Per-intent candidate ceilings for Run E hybrid retrieval
INTENT_RETRIEVAL_CEILINGS: Dict[str, int] = {
    "social": 0,
    "general": 2,
    "personal": 4,
    "diagnosis": 6,
    "decisions": 5,
    "strategy": 8,
    "complex": 10,
}


class MemoryStore:
    """Embedded conversational memory using local SQLite and local Qdrant (Schema v2)."""

    def __init__(
        self,
        data_dir: Optional[str] = None,
        embedder: Optional[MultilingualE5Embedder] = None,
        salience_weight: float = 0.2,
        recency_weight: float = 0.1,
    ):
        self.data_dir = data_dir or DEFAULT_DATA_DIR
        os.makedirs(self.data_dir, exist_ok=True, mode=0o700)

        self.sqlite_path = os.path.join(self.data_dir, "dialogue_history.db")
        self.qdrant_path = os.path.join(self.data_dir, "qdrant_storage")

        self.salience_weight = salience_weight
        self.recency_weight = recency_weight

        self.embedder = embedder or MultilingualE5Embedder()
        self._mutation_callbacks: List[Any] = []
        self._deleted_terms: set = set()
        self._superseded_terms: Dict[str, str] = {}
        self._query_vec_cache: Dict[str, List[float]] = {}
        self._wal_initialized: bool = False
        self._init_sqlite()
        self._init_qdrant()

    def register_mutation_callback(self, callback: Any) -> None:
        """Register a listener invoked as callback(action, mem_id, old_text, new_text)."""
        if callback not in self._mutation_callbacks:
            self._mutation_callbacks.append(callback)

    def _notify_mutation(self, action: str, mem_id: str, old_text: Optional[str], new_text: Optional[str]) -> None:
        for cb in list(self._mutation_callbacks):
            try:
                cb(action, mem_id, old_text, new_text)
            except Exception as exc:
                logger.debug("Memory mutation callback failed: %s", exc)

    @contextlib.contextmanager
    def _connect_sqlite(self) -> Generator[sqlite3.Connection, None, None]:
        """Open a SQLite connection with timeout and guaranteed close to prevent FD leaks."""
        if not self._wal_initialized:
            os.makedirs(self.data_dir, exist_ok=True, mode=0o700)
        conn = sqlite3.connect(self.sqlite_path, timeout=15.0)
        if not self._wal_initialized:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA temp_store=MEMORY;")
            self._wal_initialized = True
        else:
            conn.execute("PRAGMA synchronous=NORMAL;")
        try:
            yield conn
        finally:
            try:
                conn.close()
            except Exception:
                pass

    def encode_query_cached(self, query: str) -> List[float]:
        """Encode a query once and cache the normalized vector for reuse within the turn."""
        key = (query or "").strip()
        cached = self._query_vec_cache.get(key)
        if cached is not None:
            return cached
        vec = self.embedder.encode_query(query)
        if len(self._query_vec_cache) >= 32:
            self._query_vec_cache.clear()
        self._query_vec_cache[key] = vec
        return vec

    def _init_sqlite(self):
        """Initialise SQLite tables and run migrations if needed."""
        with self._connect_sqlite() as conn:
            cursor = conn.cursor()

            # Schema version table
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS schema_version (
                    version INTEGER PRIMARY KEY,
                    migrated_at TEXT NOT NULL
                )
            """)

            # Core tables
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS turns (
                    id TEXT PRIMARY KEY,
                    timestamp TEXT NOT NULL,
                    role TEXT NOT NULL,
                    content TEXT NOT NULL,
                    session_id TEXT NOT NULL
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS episodes (
                    id TEXT PRIMARY KEY,
                    start_time TEXT NOT NULL,
                    end_time TEXT,
                    topic_summary TEXT
                )
            """)

            cursor.execute("""
                CREATE TABLE IF NOT EXISTS turn_telemetry (
                    id TEXT PRIMARY KEY,
                    turn_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    stt_ms REAL DEFAULT 0.0,
                    retrieval_ms REAL DEFAULT 0.0,
                    llm_ms REAL DEFAULT 0.0,
                    tts_first_audio_ms REAL DEFAULT 0.0,
                    tts_total_ms REAL DEFAULT 0.0,
                    model_id TEXT NOT NULL,
                    route TEXT NOT NULL,
                    tokens_in INTEGER DEFAULT 0,
                    tokens_out INTEGER DEFAULT 0,
                    tool_calls INTEGER DEFAULT 0,
                    errors INTEGER DEFAULT 0,
                    retry_count INTEGER DEFAULT 0,
                    interrupted INTEGER DEFAULT 0,
                    surprise_score REAL DEFAULT 0.0
                )
            """)

            # Check existing memories table
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='memories'")
            memories_exists = cursor.fetchone() is not None

            if not memories_exists:
                cursor.execute("""
                    CREATE TABLE memories (
                        id TEXT PRIMARY KEY,
                        created_at TEXT NOT NULL,
                        updated_at TEXT NOT NULL,
                        text TEXT NOT NULL,
                        category TEXT,
                        source_turn_id TEXT,
                        is_active INTEGER DEFAULT 1,
                        provenance TEXT DEFAULT 'user',
                        model_id TEXT,
                        confidence REAL DEFAULT 1.0,
                        salience REAL DEFAULT 0.5,
                        access_count INTEGER DEFAULT 0,
                        last_accessed_at TEXT,
                        expires_at TEXT,
                        episode_id TEXT,
                        source_urls TEXT
                    )
                """)
                cursor.execute("INSERT OR REPLACE INTO schema_version (version, migrated_at) VALUES (?, ?)",
                               (CURRENT_SCHEMA_VERSION, datetime.datetime.now(datetime.timezone.utc).isoformat()))
            else:
                self._migrate_sqlite_v1_to_v2(cursor)

            # Segregated internal thought records (Stage 3: instant_thought & second_thought)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS internal_assessments (
                    id TEXT PRIMARY KEY,
                    turn_id TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    decision TEXT,
                    model_id TEXT,
                    payload_json TEXT NOT NULL
                )
            """)

            # Bounded context summary snapshots (Stage 4: remote_context & local_context <= 64 tokens)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS context_snapshots (
                    kind TEXT PRIMARY KEY,
                    summary_text TEXT NOT NULL,
                    token_count INTEGER NOT NULL,
                    updated_at TEXT NOT NULL,
                    source_turn_id TEXT
                )
            """)

            # Per-segment speech delivery records (Section B: generated, queued, playing, completed, interrupted, discarded)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS speech_segments (
                    id TEXT PRIMARY KEY,
                    turn_id TEXT NOT NULL,
                    segment_index INTEGER NOT NULL,
                    text TEXT NOT NULL,
                    state TEXT NOT NULL,
                    sample_rate INTEGER DEFAULT 22050,
                    total_samples INTEGER DEFAULT 0,
                    played_samples INTEGER DEFAULT 0,
                    delivered_text TEXT DEFAULT '',
                    inexact_alignment INTEGER DEFAULT 0,
                    generated_at_ns INTEGER,
                    queued_at_ns INTEGER,
                    playback_start_ns INTEGER,
                    playback_end_ns INTEGER
                )
            """)

            self._migrate_turns_and_telemetry(cursor)
            self._ensure_extended_memory_schema(cursor)

            conn.commit()

    def _ensure_extended_memory_schema(self, cursor: sqlite3.Cursor) -> None:
        """Idempotently extend memories with structured SPO/validity/supersession columns,
        a durable SQLite->Qdrant index outbox, and bounded SQLite memory relations."""
        cursor.execute("PRAGMA table_info(memories)")
        existing = {row[1] for row in cursor.fetchall()}
        ext_cols = {
            "subject": "TEXT",
            "predicate": "TEXT",
            "object_value": "TEXT",
            "valid_from": "TEXT",
            "valid_until": "TEXT",
            "superseded_by": "TEXT",
            "derivation": "TEXT DEFAULT 'direct'",
            "verification_status": "TEXT DEFAULT 'unverified'",
            "importance": "REAL DEFAULT 0.5",
            "state": "TEXT DEFAULT 'active'",
        }
        for col, col_def in ext_cols.items():
            if col not in existing:
                cursor.execute(f"ALTER TABLE memories ADD COLUMN {col} {col_def}")

        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memory_index_outbox (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                memory_id TEXT NOT NULL,
                operation TEXT NOT NULL,
                created_at TEXT NOT NULL,
                processed_at TEXT
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS memory_relations (
                src_id TEXT NOT NULL,
                rel_type TEXT NOT NULL,
                dst_id TEXT NOT NULL,
                confidence REAL DEFAULT 1.0,
                created_at TEXT NOT NULL,
                PRIMARY KEY (src_id, rel_type, dst_id)
            )
        """)
        cursor.execute("""
            CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(
                mem_id UNINDEXED,
                text,
                category
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS procedures (
                id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                trigger_keywords TEXT NOT NULL,
                steps_json TEXT NOT NULL,
                lang TEXT DEFAULT 'en',
                trusted INTEGER DEFAULT 1,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS experiences (
                id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                utterance TEXT NOT NULL,
                intent TEXT NOT NULL,
                lang TEXT DEFAULT 'en',
                reasoning_labels_json TEXT NOT NULL,
                memory_labels_json TEXT NOT NULL,
                source_memory_ids_json TEXT NOT NULL,
                outcome_score REAL DEFAULT 1.0
            )
        """)

    def _migrate_sqlite_v1_to_v2(self, cursor: sqlite3.Cursor):
        """Migrate memories table from schema v1 to v2 if necessary."""
        cursor.execute("PRAGMA table_info(memories)")
        columns = [row[1] for row in cursor.fetchall()]

        new_columns = {
            "provenance": "TEXT DEFAULT 'user'",
            "model_id": "TEXT",
            "confidence": "REAL DEFAULT 1.0",
            "salience": "REAL DEFAULT 0.5",
            "access_count": "INTEGER DEFAULT 0",
            "last_accessed_at": "TEXT",
            "expires_at": "TEXT",
            "episode_id": "TEXT",
            "source_urls": "TEXT"
        }

        for col_name, col_type in new_columns.items():
            if col_name not in columns:
                cursor.execute(f"ALTER TABLE memories ADD COLUMN {col_name} {col_type}")
                logger.info(f"Migrated SQLite schema: added column {col_name} to memories table.")

        cursor.execute("INSERT OR REPLACE INTO schema_version (version, migrated_at) VALUES (?, ?)",
                       (CURRENT_SCHEMA_VERSION, datetime.datetime.now(datetime.timezone.utc).isoformat()))

    def _migrate_turns_and_telemetry(self, cursor: sqlite3.Cursor) -> None:
        """Add delivery status and stage timing columns to turns and turn_telemetry idempotently."""
        cursor.execute("PRAGMA table_info(turns)")
        turn_cols = {row[1] for row in cursor.fetchall()}
        for col_name, col_type in {
            "proposed_content": "TEXT",
            "delivery_status": "TEXT DEFAULT 'completed'",
            "segments_json": "TEXT",
        }.items():
            if col_name not in turn_cols:
                cursor.execute(f"ALTER TABLE turns ADD COLUMN {col_name} {col_type}")

        cursor.execute("PRAGMA table_info(turn_telemetry)")
        telem_cols = {row[1] for row in cursor.fetchall()}
        for col_name, col_type in {
            "user_speech_end_ns": "INTEGER",
            "first_token_ns": "INTEGER",
            "first_sentence_ns": "INTEGER",
            "first_audio_submitted_ns": "INTEGER",
            "playback_start_ns": "INTEGER",
            "final_audio_submitted_ns": "INTEGER",
            "playback_completion_ns": "INTEGER",
            "stage_timings_json": "TEXT",
        }.items():
            if col_name not in telem_cols:
                cursor.execute(f"ALTER TABLE turn_telemetry ADD COLUMN {col_name} {col_type}")

    def _init_qdrant(self):
        """Initialise embedded Qdrant client with clear error if already locked."""
        try:
            self.qdrant = QdrantClient(path=self.qdrant_path)
        except RuntimeError as e:
            if "already accessed by another instance" in str(e):
                raise RuntimeError(
                    f"Qdrant storage folder at '{self.qdrant_path}' is locked by another running process "
                    "(e.g., another HAL 9000 assistant or MCP server instance). Only one process can access "
                    "embedded Qdrant simultaneously."
                ) from e
            raise
        collections = [c.name for c in self.qdrant.get_collections().collections]
        if COLLECTION_NAME not in collections:
            self.qdrant.create_collection(
                collection_name=COLLECTION_NAME,
                vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
            )
            logger.info(f"Created Qdrant collection {COLLECTION_NAME} (size={VECTOR_DIM}, cosine)")

    def start_episode(self, episode_id: Optional[str] = None, topic_summary: Optional[str] = None) -> str:
        """Start a new episode record."""
        ep_id = episode_id or str(uuid.uuid4())
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect_sqlite() as conn:
            conn.execute(
                "INSERT INTO episodes (id, start_time, topic_summary) VALUES (?, ?, ?)",
                (ep_id, ts, topic_summary),
            )
            conn.commit()
        return ep_id

    def end_episode(self, episode_id: str, topic_summary: Optional[str] = None):
        """Finalize an episode with end time and summary."""
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect_sqlite() as conn:
            if topic_summary:
                conn.execute(
                    "UPDATE episodes SET end_time = ?, topic_summary = ? WHERE id = ?",
                    (ts, topic_summary, episode_id),
                )
            else:
                conn.execute(
                    "UPDATE episodes SET end_time = ? WHERE id = ?",
                    (ts, episode_id),
                )
            conn.commit()

    def record_turn(
        self,
        role: str,
        content: str,
        session_id: str = "default",
        proposed_content: Optional[str] = None,
        delivery_status: str = "completed",
        segments: Optional[List[Dict[str, Any]]] = None,
        turn_id: Optional[str] = None,
        generated_text: Optional[str] = None,
        delivered_text: Optional[str] = None,
        interrupted_at_sample: Optional[int] = None,
        audio_sample_rate: Optional[int] = None,
        **kwargs: Any,
    ) -> str:
        """Record a single conversational turn in SQLite.

        `content` stores the confirmed delivered/heard text for assistant turns, while
        `proposed_content`, `delivery_status`, and `segments_json` preserve full delivery state.
        """
        eff_turn_id = turn_id or str(uuid.uuid4())
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        prop_text = (
            proposed_content
            if proposed_content is not None
            else (generated_text if generated_text is not None else content)
        )
        seg_json = json.dumps(segments, ensure_ascii=False) if segments is not None else None
        with self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO turns (
                    id, timestamp, role, content, session_id,
                    proposed_content, delivery_status, segments_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (eff_turn_id, ts, role, content, session_id, prop_text, delivery_status, seg_json),
            )
            if segments:
                conn.execute("DELETE FROM speech_segments WHERE turn_id = ?", (eff_turn_id,))
                for idx, seg in enumerate(segments):
                    seg_id = f"{eff_turn_id}_seg_{seg.get('segment_index', idx)}"
                    conn.execute(
                        """
                        INSERT OR REPLACE INTO speech_segments (
                            id, turn_id, segment_index, text, state, sample_rate,
                            total_samples, played_samples, delivered_text, inexact_alignment,
                            generated_at_ns, queued_at_ns, playback_start_ns, playback_end_ns
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        (
                            seg_id,
                            eff_turn_id,
                            int(seg.get("segment_index", idx)),
                            str(seg.get("text", "")),
                            str(seg.get("state", "completed")),
                            int(seg.get("sample_rate", audio_sample_rate or 22050)),
                            int(seg.get("total_samples", 0)),
                            int(seg.get("played_samples", 0)),
                            str(seg.get("delivered_text", "")),
                            1 if seg.get("inexact_alignment") else 0,
                            seg.get("generated_at_ns"),
                            seg.get("queued_at_ns"),
                            seg.get("playback_start_ns"),
                            seg.get("playback_end_ns"),
                        ),
                    )
            conn.commit()
        return eff_turn_id

    def get_turn_delivery(self, turn_id: str) -> Optional[Dict[str, Any]]:
        """Retrieve a turn's full delivery record including per-segment state."""
        with self._connect_sqlite() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT id, timestamp, role, content, session_id,
                       proposed_content, delivery_status, segments_json
                FROM turns WHERE id = ?
                """,
                (turn_id,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            segs = []
            if row[7]:
                try:
                    segs = json.loads(row[7])
                except Exception:
                    segs = []
            return {
                "id": row[0],
                "timestamp": row[1],
                "role": row[2],
                "content": row[3],
                "session_id": row[4],
                "proposed_content": row[5] if row[5] is not None else row[3],
                "delivery_status": row[6] or "completed",
                "segments": segs,
            }

    def get_speech_segments(self, turn_id: Optional[str] = None) -> List[Dict[str, Any]]:
        """Return persisted per-segment speech delivery rows."""
        with self._connect_sqlite() as conn:
            cursor = conn.cursor()
            if turn_id:
                cursor.execute(
                    """
                    SELECT turn_id, segment_index, text, state, sample_rate,
                           total_samples, played_samples, delivered_text, inexact_alignment,
                           generated_at_ns, queued_at_ns, playback_start_ns, playback_end_ns
                    FROM speech_segments WHERE turn_id = ? ORDER BY segment_index ASC
                    """,
                    (turn_id,),
                )
            else:
                cursor.execute(
                    """
                    SELECT turn_id, segment_index, text, state, sample_rate,
                           total_samples, played_samples, delivered_text, inexact_alignment,
                           generated_at_ns, queued_at_ns, playback_start_ns, playback_end_ns
                    FROM speech_segments ORDER BY generated_at_ns ASC, segment_index ASC
                    """
                )
            rows = cursor.fetchall()
            return [
                {
                    "turn_id": r[0],
                    "segment_index": r[1],
                    "text": r[2],
                    "state": r[3],
                    "sample_rate": r[4],
                    "total_samples": r[5],
                    "played_samples": r[6],
                    "delivered_text": r[7],
                    "inexact_alignment": bool(r[8]),
                    "generated_at_ns": r[9],
                    "queued_at_ns": r[10],
                    "playback_start_ns": r[11],
                    "playback_end_ns": r[12],
                }
                for r in rows
            ]

    def record_turn_telemetry(
        self,
        turn_id: str,
        model_id: str,
        route: str,
        stt_ms: float = 0.0,
        retrieval_ms: float = 0.0,
        llm_ms: float = 0.0,
        tts_first_audio_ms: float = 0.0,
        tts_total_ms: float = 0.0,
        tokens_in: int = 0,
        tokens_out: int = 0,
        tool_calls: int = 0,
        errors: int = 0,
        retry_count: int = 0,
        interrupted: int = 0,
        surprise_score: float = 0.0,
        stage_timings: Optional[Dict[str, Any]] = None,
    ) -> str:
        """Record detailed telemetry and monotonic stage timestamps for an assistant turn."""
        telemetry_id = str(uuid.uuid4())
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        st = stage_timings or {}
        st_json = json.dumps(st, ensure_ascii=False) if st else None
        with self._connect_sqlite() as conn:
            conn.execute("""
                INSERT INTO turn_telemetry (
                    id, turn_id, timestamp, stt_ms, retrieval_ms, llm_ms,
                    tts_first_audio_ms, tts_total_ms, model_id, route,
                    tokens_in, tokens_out, tool_calls, errors, retry_count,
                    interrupted, surprise_score,
                    user_speech_end_ns, first_token_ns, first_sentence_ns,
                    first_audio_submitted_ns, playback_start_ns,
                    final_audio_submitted_ns, playback_completion_ns, stage_timings_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, (
                telemetry_id, turn_id, ts, stt_ms, retrieval_ms, llm_ms,
                tts_first_audio_ms, tts_total_ms, model_id, route,
                tokens_in, tokens_out, tool_calls, errors, retry_count,
                interrupted, surprise_score,
                st.get("user_speech_end_ns"),
                st.get("first_token_ns"),
                st.get("first_sentence_ns"),
                st.get("first_audio_submitted_ns"),
                st.get("playback_start_ns"),
                st.get("final_audio_submitted_ns"),
                st.get("playback_completion_ns"),
                st_json,
            ))
            conn.commit()
        return telemetry_id

    def get_recent_turns(self, limit: int = 6, session_id: Optional[str] = None) -> List[Dict[str, str]]:
        """Retrieve recent heard dialogue turns for follow-up and pronoun resolution.
        
        Excludes wholly unspoken/discarded assistant proposals so HAL never assumes
        the user heard unspoken content.
        """
        with self._connect_sqlite() as conn:
            cursor = conn.cursor()
            if session_id:
                cursor.execute(
                    """
                    SELECT role, content, delivery_status
                    FROM turns
                    WHERE session_id = ?
                      AND NOT (role = 'assistant' AND (delivery_status IN ('unspoken', 'empty') OR TRIM(content) = ''))
                    ORDER BY timestamp DESC LIMIT ?
                    """,
                    (session_id, limit),
                )
            else:
                cursor.execute(
                    """
                    SELECT role, content, delivery_status
                    FROM turns
                    WHERE NOT (role = 'assistant' AND (delivery_status IN ('unspoken', 'empty') OR TRIM(content) = ''))
                    ORDER BY timestamp DESC LIMIT ?
                    """,
                    (limit,),
                )
            rows = cursor.fetchall()
            return [{"role": r[0], "content": r[1]} for r in reversed(rows)]

    def remember(
        self,
        text: str,
        category: str = "fact",
        source_turn_id: Optional[str] = None,
        provenance: str = "user",
        model_id: Optional[str] = None,
        confidence: float = 1.0,
        salience: float = 0.5,
        expires_at: Optional[str] = None,
        episode_id: Optional[str] = None,
        source_urls: Optional[List[str]] = None,
    ) -> str:
        """Store a long-term fact or preference with passage embedding and v2 metadata."""
        if getattr(self, "_superseded_terms", None):
            import re as _re
            for o_str, n_str in self._superseded_terms.items():
                if o_str and o_str.lower() in text.lower():
                    text = _re.sub(_re.escape(o_str), n_str, text, flags=_re.IGNORECASE)
        if getattr(self, "_deleted_terms", None):
            import re as _re
            for d_term in self._deleted_terms:
                if d_term and d_term.lower() in text.lower():
                    text = _re.sub(_re.escape(d_term), "[deleted]", text, flags=_re.IGNORECASE)

        mem_id = str(uuid.uuid4())
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        urls_json = json.dumps(source_urls) if source_urls else None

        # 1. Compute 384-d normalized vector with 'passage: ' prefix
        vec = self.embedder.encode_passage(text)

        # 2. Store in Qdrant with v2 payload
        payload = {
            "text": text,
            "category": category,
            "created_at": ts,
            "updated_at": ts,
            "is_active": True,
            "provenance": provenance,
            "model_id": model_id,
            "confidence": confidence,
            "salience": salience,
            "access_count": 0,
            "last_accessed_at": None,
            "expires_at": expires_at,
            "episode_id": episode_id,
            "source_urls": source_urls or [],
        }

        self.qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=[PointStruct(id=mem_id, vector=vec, payload=payload)],
        )

        # 3. Store in SQLite
        with self._connect_sqlite() as conn:
            conn.execute("""
                INSERT INTO memories (
                    id, created_at, updated_at, text, category, source_turn_id, is_active,
                    provenance, model_id, confidence, salience, access_count,
                    last_accessed_at, expires_at, episode_id, source_urls
                ) VALUES (?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, 0, NULL, ?, ?, ?)
            """, (
                mem_id, ts, ts, text, category, source_turn_id,
                provenance, model_id, confidence, salience,
                expires_at, episode_id, urls_json
            ))
            conn.execute("DELETE FROM memories_fts WHERE mem_id = ?", (mem_id,))
            conn.execute(
                "INSERT INTO memories_fts (mem_id, text, category) VALUES (?, ?, ?)",
                (mem_id, text, category),
            )
            conn.commit()

        return mem_id

    def search(
        self,
        query: str,
        limit: int = 5,
        score_threshold: float = 0.5,
        filter_category: Optional[str] = None,
        query_vector: Optional[List[float]] = None,
    ) -> List[Dict[str, Any]]:
        """Semantic retrieval using query embedding, weighted by salience and recency.
        
        Ranks by: cosine_similarity * (1.0 + salience_weight * salience + recency_weight * recency_factor).
        Increments access_count and updates last_accessed_at on hits.
        """
        query_vec = query_vector if query_vector is not None else self.encode_query_cached(query)
        results = self.qdrant.query_points(
            collection_name=COLLECTION_NAME,
            query=query_vec,
            limit=limit * 2,  # Fetch slightly larger set for reranking
            score_threshold=score_threshold,
        ).points

        now = datetime.datetime.now(datetime.timezone.utc)
        now_iso = now.isoformat()
        candidates = []
        hit_ids = []

        for p in results:
            if not p.payload or not p.payload.get("is_active", True):
                continue

            # Check expiration
            expires_at = p.payload.get("expires_at")
            if expires_at:
                try:
                    exp_dt = datetime.datetime.fromisoformat(expires_at)
                    if now > exp_dt:
                        continue
                except Exception:
                    pass

            if filter_category and p.payload.get("category") != filter_category:
                continue

            cosine_score = float(p.score)
            salience = float(p.payload.get("salience", 0.5))

            # Recency factor: exponential decay based on days since created_at
            recency_factor = 1.0
            created_at_str = p.payload.get("created_at")
            if created_at_str:
                try:
                    c_dt = datetime.datetime.fromisoformat(created_at_str)
                    age_days = max(0.0, (now - c_dt).total_seconds() / 86400.0)
                    recency_factor = math.exp(-0.05 * age_days)
                except Exception:
                    pass

            cat = (p.payload.get("category") or "").strip().lower()
            prov = (p.payload.get("provenance") or "user").strip().lower()
            # Prioritize personal/relational memories over bulky background web curiosity essays
            category_multiplier = 1.0
            if cat in ("user_profile", "preference", "user_context"):
                category_multiplier = 1.15
            elif cat == "curiosity" and prov == "web":
                category_multiplier = 0.82

            final_score = cosine_score * category_multiplier * (
                1.0 + (self.salience_weight * salience) + (self.recency_weight * recency_factor)
            )

            mem_dict = {
                "id": str(p.id),
                "text": p.payload.get("text", ""),
                "category": p.payload.get("category", ""),
                "score": final_score,
                "cosine": cosine_score,
                "provenance": p.payload.get("provenance", "user"),
                "confidence": p.payload.get("confidence", 1.0),
                "salience": salience,
                "access_count": p.payload.get("access_count", 0),
            }
            candidates.append(mem_dict)
            hit_ids.append(str(p.id))

        # Sort by final weighted score descending
        candidates.sort(key=lambda x: x["score"], reverse=True)
        top_hits = candidates[:limit]

        # Update access stats for returned hits in a single batched statement
        if top_hits:
            hit_ids_to_update = [h["id"] for h in top_hits]
            placeholders = ",".join("?" for _ in hit_ids_to_update)
            with self._connect_sqlite() as conn:
                conn.execute(
                    f"UPDATE memories SET access_count = access_count + 1, last_accessed_at = ? WHERE id IN ({placeholders})",
                    [now_iso, *hit_ids_to_update],
                )
                conn.commit()

        return top_hits

    def correct(self, mem_id: str, new_text: str) -> bool:
        """Update an existing memory while preserving category, provenance, created_at, etc."""
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        vec = self.embedder.encode_passage(new_text)

        # Retrieve existing metadata
        existing_meta = {}
        old_text: Optional[str] = None
        with self._connect_sqlite() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT category, created_at, provenance, model_id, confidence, salience,
                       access_count, episode_id, source_urls, text
                FROM memories WHERE id = ?
            """, (mem_id,))
            row = cursor.fetchone()
            if row:
                old_text = row[9]
                existing_meta = {
                    "category": row[0] or "fact",
                    "created_at": row[1] or ts,
                    "provenance": row[2] or "user",
                    "model_id": row[3],
                    "confidence": row[4] or 1.0,
                    "salience": row[5] or 0.5,
                    "access_count": row[6] or 0,
                    "episode_id": row[7],
                    "source_urls": json.loads(row[8]) if row[8] else [],
                }

            conn.execute(
                "UPDATE memories SET text = ?, updated_at = ? WHERE id = ?",
                (new_text, ts, mem_id),
            )
            conn.commit()

        payload = {
            "text": new_text,
            "category": existing_meta.get("category", "fact"),
            "created_at": existing_meta.get("created_at", ts),
            "updated_at": ts,
            "is_active": True,
            "provenance": existing_meta.get("provenance", "user"),
            "model_id": existing_meta.get("model_id"),
            "confidence": existing_meta.get("confidence", 1.0),
            "salience": existing_meta.get("salience", 0.5),
            "access_count": existing_meta.get("access_count", 0),
            "episode_id": existing_meta.get("episode_id"),
            "source_urls": existing_meta.get("source_urls", []),
        }

        with self._connect_sqlite() as conn:
            conn.execute("DELETE FROM memories_fts WHERE mem_id = ?", (mem_id,))
            conn.execute(
                "INSERT INTO memories_fts (mem_id, text, category) VALUES (?, ?, ?)",
                (mem_id, new_text, existing_meta.get("category", "fact")),
            )
            conn.commit()

        self.qdrant.upsert(
            collection_name=COLLECTION_NAME,
            points=[PointStruct(id=mem_id, vector=vec, payload=payload)],
        )
        self._notify_mutation("correct", mem_id, old_text, new_text)
        return True

    def forget(self, mem_id: str) -> bool:
        """Completely purge a memory from Qdrant and SQLite."""
        old_text: Optional[str] = None
        with self._connect_sqlite() as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT text FROM memories WHERE id = ?", (mem_id,))
            row = cursor.fetchone()
            if row:
                old_text = row[0]
            conn.execute("DELETE FROM memories WHERE id = ?", (mem_id,))
            conn.execute("DELETE FROM memories_fts WHERE mem_id = ?", (mem_id,))
            conn.commit()
        self.qdrant.delete(
            collection_name=COLLECTION_NAME,
            points_selector=[mem_id],
        )
        self._notify_mutation("forget", mem_id, old_text, None)
        return True

    def clear(self):
        """Purge all stored memories, dialogue turns, episodes, and telemetry."""
        self.qdrant.delete_collection(collection_name=COLLECTION_NAME)
        self.qdrant.create_collection(
            collection_name=COLLECTION_NAME,
            vectors_config=VectorParams(size=VECTOR_DIM, distance=Distance.COSINE),
        )
        with self._connect_sqlite() as conn:
            conn.execute("DELETE FROM memories")
            conn.execute("DELETE FROM memories_fts")
            conn.execute("DELETE FROM turns")
            conn.execute("DELETE FROM episodes")
            conn.execute("DELETE FROM turn_telemetry")
            conn.execute("DELETE FROM internal_assessments")
            conn.execute("DELETE FROM context_snapshots")
            conn.execute("DELETE FROM speech_segments")
            conn.commit()
        self._notify_mutation("clear", "*", None, None)

    def record_internal_assessment(
        self,
        turn_id: str,
        kind: str,
        payload: Dict[str, Any],
        session_id: str = "default",
        decision: Optional[str] = None,
        model_id: Optional[str] = None,
    ) -> str:
        """Store a segregated internal assessment ('instant_thought' or 'second_thought').

        Never written into the user-visible 'turns' table or Qdrant semantic memories.
        """
        if kind not in ("instant_thought", "second_thought"):
            raise ValueError(f"Invalid internal assessment kind: {kind}")
        assessment_id = str(uuid.uuid4())
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT INTO internal_assessments (
                    id, turn_id, session_id, timestamp, kind, decision, model_id, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    assessment_id,
                    turn_id,
                    session_id,
                    ts,
                    kind,
                    decision,
                    model_id,
                    json.dumps(payload, ensure_ascii=False),
                ),
            )
            conn.commit()
        return assessment_id

    def get_internal_assessments(
        self,
        kind: Optional[str] = None,
        turn_id: Optional[str] = None,
        session_id: Optional[str] = None,
        limit: int = 20,
    ) -> List[Dict[str, Any]]:
        """Query segregated internal assessments without polluting dialogue history."""
        clauses = []
        params: List[Any] = []
        if kind:
            clauses.append("kind = ?")
            params.append(kind)
        if turn_id:
            clauses.append("turn_id = ?")
            params.append(turn_id)
        if session_id:
            clauses.append("session_id = ?")
            params.append(session_id)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(limit)
        with self._connect_sqlite() as conn:
            cursor = conn.cursor()
            cursor.execute(
                f"""
                SELECT id, turn_id, session_id, timestamp, kind, decision, model_id, payload_json
                FROM internal_assessments
                {where_sql}
                ORDER BY timestamp DESC
                LIMIT ?
                """,
                tuple(params),
            )
            rows = cursor.fetchall()
            out = []
            for r in rows:
                try:
                    parsed = json.loads(r[7])
                except Exception:
                    parsed = {}
                out.append(
                    {
                        "id": r[0],
                        "turn_id": r[1],
                        "session_id": r[2],
                        "timestamp": r[3],
                        "kind": r[4],
                        "decision": r[5],
                        "model_id": r[6],
                        "payload": parsed,
                    }
                )
            return list(reversed(out))

    def save_context_snapshot(
        self,
        kind: str,
        summary_text: str,
        token_count: int,
        source_turn_id: Optional[str] = None,
    ) -> None:
        """Persist a bounded context summary ('remote_context' or 'local_context')."""
        if kind not in ("remote_context", "local_context"):
            raise ValueError(f"Invalid context snapshot kind: {kind}")
        ts = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO context_snapshots (
                    kind, summary_text, token_count, updated_at, source_turn_id
                ) VALUES (?, ?, ?, ?, ?)
                """,
                (kind, summary_text, int(token_count), ts, source_turn_id),
            )
            conn.commit()

    def get_context_snapshot(self, kind: str) -> Optional[Dict[str, Any]]:
        """Retrieve a persisted context summary snapshot."""
        with self._connect_sqlite() as conn:
            cursor = conn.cursor()
            cursor.execute(
                """
                SELECT kind, summary_text, token_count, updated_at, source_turn_id
                FROM context_snapshots WHERE kind = ?
                """,
                (kind,),
            )
            row = cursor.fetchone()
            if not row:
                return None
            return {
                "kind": row[0],
                "summary_text": row[1],
                "token_count": int(row[2]),
                "updated_at": row[3],
                "source_turn_id": row[4],
            }

    def inspect_all(self) -> List[Dict[str, Any]]:
        """List all active memories with v2 fields."""
        with self._connect_sqlite() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT id, text, category, created_at, updated_at, provenance, confidence, salience, access_count
                FROM memories WHERE is_active = 1
            """)
            rows = cursor.fetchall()
            return [
                {
                    "id": r[0],
                    "text": r[1],
                    "category": r[2],
                    "created_at": r[3],
                    "updated_at": r[4],
                    "provenance": r[5],
                    "confidence": r[6],
                    "salience": r[7],
                    "access_count": r[8],
                }
                for r in rows
            ]

    def add_relation(
        self,
        src_id: str,
        rel_type: str,
        dst_id: str,
        confidence: float = 1.0,
    ) -> None:
        """Record a typed directional relation between two memory records in SQLite."""
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO memory_relations (src_id, rel_type, dst_id, confidence, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (src_id, rel_type, dst_id, float(confidence), now_iso),
            )
            conn.commit()

    def get_related_memories(self, memory_id: str, max_hops: int = 2) -> List[Dict[str, Any]]:
        """Traverse bounded 1-hop or 2-hop active relationships in SQLite."""
        hops = max(1, min(2, int(max_hops)))
        visited = {memory_id}
        frontier = {memory_id}
        found_ids: List[str] = []
        with self._connect_sqlite() as conn:
            for _ in range(hops):
                if not frontier:
                    break
                placeholders = ",".join("?" for _ in frontier)
                rows = conn.execute(
                    f"""
                    SELECT src_id, dst_id FROM memory_relations
                    WHERE src_id IN ({placeholders}) OR dst_id IN ({placeholders})
                    """,
                    tuple(frontier) + tuple(frontier),
                ).fetchall()
                next_frontier = set()
                for s_id, d_id in rows:
                    for cand in (s_id, d_id):
                        if cand not in visited:
                            visited.add(cand)
                            next_frontier.add(cand)
                            found_ids.append(cand)
                frontier = next_frontier
            if not found_ids:
                return []
            ph = ",".join("?" for _ in found_ids)
            mem_rows = conn.execute(
                f"SELECT id, text, category, provenance, confidence FROM memories WHERE is_active = 1 AND id IN ({ph})",
                tuple(found_ids),
            ).fetchall()
            return [
                {"id": r[0], "text": r[1], "category": r[2], "provenance": r[3], "confidence": r[4]}
                for r in mem_rows
            ]

    def enqueue_outbox(self, memory_id: str, operation: str) -> None:
        """Record a durable SQLite->Qdrant index outbox item for crash-safe reconciliation."""
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect_sqlite() as conn:
            conn.execute(
                "INSERT INTO memory_index_outbox (memory_id, operation, created_at) VALUES (?, ?, ?)",
                (memory_id, operation, now_iso),
            )
            conn.commit()

    def repair_index_drift(self) -> Dict[str, int]:
        """Reconcile Qdrant against authoritative SQLite memories and replay pending outbox items."""
        reindexed = 0
        removed = 0
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect_sqlite() as conn:
            active_rows = conn.execute(
                "SELECT id, text, category, provenance, confidence, salience, created_at FROM memories WHERE is_active = 1"
            ).fetchall()
            inactive_rows = conn.execute(
                "SELECT id FROM memories WHERE is_active = 0"
            ).fetchall()
            conn.execute(
                "UPDATE memory_index_outbox SET processed_at = ? WHERE processed_at IS NULL",
                (now_iso,),
            )
            conn.commit()

        from qdrant_client.models import PointStruct, PointIdsList
        for r in active_rows:
            mid, txt, cat, prov, conf, sal, created = r
            try:
                vec = self.embedder.encode_passage(txt)
                self.qdrant.upsert(
                    collection_name=COLLECTION_NAME,
                    points=[
                        PointStruct(
                            id=mid,
                            vector=vec,
                            payload={
                                "text": txt,
                                "category": cat or "fact",
                                "provenance": prov or "user",
                                "confidence": float(conf if conf is not None else 1.0),
                                "salience": float(sal if sal is not None else 0.5),
                                "created_at": created,
                                "is_active": True,
                            },
                        )
                    ],
                )
                reindexed += 1
            except Exception:
                pass

        inactive_ids = [r[0] for r in inactive_rows]
        if inactive_ids:
            try:
                self.qdrant.delete(
                    collection_name=COLLECTION_NAME,
                    points_selector=PointIdsList(points=inactive_ids),
                )
                removed = len(inactive_ids)
            except Exception:
                pass
        return {"reindexed": reindexed, "removed": removed}

    def erase_permanently(self, memory_id: str) -> Dict[str, Any]:
        """Permanently erase a memory from SQLite, Qdrant, relations, and notify context/learning hooks."""
        old_text = ""
        with self._connect_sqlite() as conn:
            row = conn.execute("SELECT text FROM memories WHERE id = ?", (memory_id,)).fetchone()
            if row:
                old_text = str(row[0] or "")
            conn.execute("DELETE FROM memories WHERE id = ?", (memory_id,))
            conn.execute("DELETE FROM memories_fts WHERE mem_id = ?", (memory_id,))
            conn.execute("DELETE FROM memory_relations WHERE src_id = ? OR dst_id = ?", (memory_id, memory_id))
            conn.execute("DELETE FROM memory_index_outbox WHERE memory_id = ?", (memory_id,))
            conn.execute("DELETE FROM experiences WHERE source_memory_ids_json LIKE ?", (f"%{memory_id}%",))
            conn.commit()

        from qdrant_client.models import PointIdsList
        try:
            self.qdrant.delete(
                collection_name=COLLECTION_NAME,
                points_selector=PointIdsList(points=[memory_id]),
            )
        except Exception:
            pass

        if old_text:
            self._deleted_terms.add(old_text.strip().lower())
            self._notify_mutation("forget", memory_id, old_text, None)
        return {"erased": True, "memory_id": memory_id, "erased_text_present": bool(old_text)}

    @staticmethod
    def _fts5_safe_query(query: str) -> str:
        import re as _re
        tokens = [t for t in _re.findall(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ_]+", query or "") if len(t) >= 2]
        if not tokens:
            return ""
        # OR-join quoted tokens so FTS5 never throws syntax errors on punctuation
        return " OR ".join(f'"{t}"' for t in tokens[:16])

    def _search_fts5(self, query: str, limit: int = 10) -> List[Dict[str, Any]]:
        """Lexical BM25 search over active memories using SQLite FTS5."""
        fts_q = self._fts5_safe_query(query)
        if not fts_q:
            return []
        try:
            with self._connect_sqlite() as conn:
                rows = conn.execute(
                    """
                    SELECT m.id, m.text, m.category, m.provenance, m.confidence, m.salience, m.access_count,
                           bm25(memories_fts) AS rank_score
                    FROM memories_fts
                    JOIN memories m ON m.id = memories_fts.mem_id
                    WHERE memories_fts MATCH ? AND m.is_active = 1
                    ORDER BY rank_score ASC
                    LIMIT ?
                    """,
                    (fts_q, max(1, int(limit))),
                ).fetchall()
                return [
                    {
                        "id": str(r[0]),
                        "text": str(r[1] or ""),
                        "category": str(r[2] or "fact"),
                        "provenance": str(r[3] or "user"),
                        "confidence": float(r[4] if r[4] is not None else 1.0),
                        "salience": float(r[5] if r[5] is not None else 0.5),
                        "access_count": int(r[6] or 0),
                        "bm25": float(r[7] if r[7] is not None else 0.0),
                    }
                    for r in rows
                ]
        except Exception as exc:
            logger.debug("FTS5 search skipped: %s", exc)
            return []

    @staticmethod
    def _mmr_rerank(candidates: List[Dict[str, Any]], limit: int, mmr_lambda: float = 0.75) -> List[Dict[str, Any]]:
        """Maximal Marginal Relevance (MMR) diversity reranking using lexical Jaccard overlap."""
        if len(candidates) <= 1 or limit <= 0:
            return candidates[:max(0, limit)]

        import re as _re

        def _toks(text: str) -> set:
            return set(_re.findall(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ_]+", (text or "").lower()))

        token_sets = [_toks(c.get("text", "")) for c in candidates]
        selected_idx: List[int] = []
        remaining = list(range(len(candidates)))

        while remaining and len(selected_idx) < limit:
            best_i = remaining[0]
            best_score = -1e9
            for idx in remaining:
                rel = float(candidates[idx].get("rrf_score", candidates[idx].get("score", 0.0)))
                if not selected_idx:
                    div_pen = 0.0
                else:
                    t_i = token_sets[idx]
                    max_sim = 0.0
                    for s_idx in selected_idx:
                        t_s = token_sets[s_idx]
                        union = len(t_i | t_s)
                        sim = (len(t_i & t_s) / union) if union else 0.0
                        if sim > max_sim:
                            max_sim = sim
                    div_pen = max_sim
                mmr_score = mmr_lambda * rel - (1.0 - mmr_lambda) * div_pen
                if mmr_score > best_score:
                    best_score = mmr_score
                    best_i = idx
            selected_idx.append(best_i)
            remaining.remove(best_i)

        return [candidates[i] for i in selected_idx]

    def search_hybrid(
        self,
        query: str,
        intent: str = "general",
        limit: Optional[int] = None,
        score_threshold: float = 0.0,
        filter_category: Optional[str] = None,
        query_vector: Optional[List[float]] = None,
        rrf_k: int = 60,
        mmr_lambda: float = 0.75,
    ) -> List[Dict[str, Any]]:
        """Hybrid SQLite FTS5 + Qdrant E5 retrieval fused with Reciprocal Rank Fusion (RRF),
        MMR diversity reranking, and strict per-intent candidate ceilings."""
        intent_key = (intent or "general").strip().lower()
        ceiling = INTENT_RETRIEVAL_CEILINGS.get(intent_key, 4)
        effective_limit = ceiling if limit is None else min(int(limit), ceiling)
        if effective_limit <= 0:
            return []

        fetch_k = max(effective_limit * 3, 10)
        vec_hits = self.search(
            query,
            limit=fetch_k,
            score_threshold=score_threshold,
            filter_category=filter_category,
            query_vector=query_vector,
        )
        fts_hits = self._search_fts5(query, limit=fetch_k)
        if filter_category:
            fts_hits = [h for h in fts_hits if h.get("category") == filter_category]

        fused: Dict[str, Dict[str, Any]] = {}
        for rank, h in enumerate(vec_hits, start=1):
            mid = h["id"]
            entry = dict(h)
            entry["rrf_score"] = 1.0 / (rrf_k + rank)
            entry["sources"] = ["e5"]
            fused[mid] = entry

        for rank, h in enumerate(fts_hits, start=1):
            mid = h["id"]
            contrib = 1.0 / (rrf_k + rank)
            if mid in fused:
                fused[mid]["rrf_score"] += contrib
                fused[mid]["sources"].append("fts5")
            else:
                entry = dict(h)
                entry["score"] = contrib
                entry["rrf_score"] = contrib
                entry["sources"] = ["fts5"]
                fused[mid] = entry

        ranked = sorted(fused.values(), key=lambda x: x["rrf_score"], reverse=True)
        return self._mmr_rerank(ranked, limit=effective_limit, mmr_lambda=mmr_lambda)

    def save_procedure(
        self,
        name: str,
        trigger_keywords: List[str],
        steps: List[str],
        lang: str = "en",
        trusted: bool = True,
    ) -> str:
        """Store a trusted reusable procedure in SQLite."""
        proc_id = str(uuid.uuid4())
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        kw_str = ", ".join(k.strip().lower() for k in trigger_keywords if k.strip())
        with self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT INTO procedures (id, name, trigger_keywords, steps_json, lang, trusted, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (proc_id, name.strip(), kw_str, json.dumps(steps, ensure_ascii=False), lang, 1 if trusted else 0, now_iso, now_iso),
            )
            conn.commit()
        return proc_id

    def search_procedures(self, query: str, limit: int = 3) -> List[Dict[str, Any]]:
        """Retrieve trusted procedures matching query keywords."""
        import re as _re
        q_tokens = set(_re.findall(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ_]+", (query or "").lower()))
        if not q_tokens:
            return []
        with self._connect_sqlite() as conn:
            rows = conn.execute(
                "SELECT id, name, trigger_keywords, steps_json, lang FROM procedures WHERE trusted = 1"
            ).fetchall()
        scored = []
        for r in rows:
            kw_tokens = set(_re.findall(r"[0-9A-Za-zÀ-ÖØ-öø-ÿ_]+", f"{r[1]} {r[2]}".lower()))
            overlap = len(q_tokens & kw_tokens)
            if overlap > 0:
                scored.append((
                    overlap,
                    {
                        "id": str(r[0]),
                        "name": str(r[1]),
                        "trigger_keywords": str(r[2]),
                        "steps": json.loads(r[3]),
                        "lang": str(r[4] or "en"),
                        "match_score": overlap,
                    },
                ))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [item for _, item in scored[:max(1, int(limit))]]

    def record_experience(
        self,
        utterance: str,
        intent: str,
        reasoning_labels: List[str],
        memory_labels: List[str],
        *,
        lang: str = "en",
        source_memory_ids: Optional[List[str]] = None,
        outcome_score: float = 1.0,
    ) -> str:
        """Record a structured training experience linked to any contributing memory IDs."""
        exp_id = str(uuid.uuid4())
        now_iso = datetime.datetime.now(datetime.timezone.utc).isoformat()
        with self._connect_sqlite() as conn:
            conn.execute(
                """
                INSERT INTO experiences (
                    id, created_at, utterance, intent, lang,
                    reasoning_labels_json, memory_labels_json, source_memory_ids_json, outcome_score
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    exp_id,
                    now_iso,
                    utterance,
                    intent,
                    lang,
                    json.dumps(reasoning_labels),
                    json.dumps(memory_labels),
                    json.dumps(list(source_memory_ids or [])),
                    float(outcome_score),
                ),
            )
            conn.commit()
        return exp_id

    def list_experiences(self, limit: int = 500) -> List[Dict[str, Any]]:
        """List stored structured experiences for bounded sleep training."""
        with self._connect_sqlite() as conn:
            rows = conn.execute(
                """
                SELECT id, created_at, utterance, intent, lang,
                       reasoning_labels_json, memory_labels_json, source_memory_ids_json, outcome_score
                FROM experiences ORDER BY created_at DESC LIMIT ?
                """,
                (max(1, int(limit)),),
            ).fetchall()
        return [
            {
                "id": str(r[0]),
                "created_at": str(r[1]),
                "utterance": str(r[2]),
                "intent": str(r[3]),
                "lang": str(r[4]),
                "reasoning_labels": json.loads(r[5]),
                "memory_labels": json.loads(r[6]),
                "source_memory_ids": json.loads(r[7]),
                "outcome_score": float(r[8]),
            }
            for r in rows
        ]

    def close(self):
        """Release underlying database and index resources."""
        if hasattr(self, "qdrant") and self.qdrant:
            try:
                self.qdrant.close()
            except Exception:
                pass
            self.qdrant = None

