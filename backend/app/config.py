"""Application configuration.

Every setting is environment-driven with a working local default, so the
platform boots with no .env file at all. See .env.example for the full list.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BACKEND_ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = BACKEND_ROOT.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(PROJECT_ROOT / ".env", BACKEND_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---------------------------------------------------------------- app
    app_name: str = "Enterprise AI Document Intelligence"
    environment: Literal["development", "test", "production"] = "development"
    api_prefix: str = "/api/v1"
    cors_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:5173", "http://127.0.0.1:5173"]
    )

    # ----------------------------------------------------------- security
    # Generated per-process if unset. That is fine for local development but
    # invalidates tokens on restart, so production MUST set it explicitly.
    secret_key: str = Field(default="")
    access_token_ttl_minutes: int = 60 * 12
    password_hash_iterations: int = 600_000

    # ----------------------------------------------------------- database
    database_url: str = Field(default="")

    # ------------------------------------------------------------ storage
    storage_dir: Path = PROJECT_ROOT / "data" / "documents"
    max_upload_mb: int = 50
    allowed_extensions: set[str] = Field(
        default_factory=lambda: {".pdf", ".docx", ".txt", ".md", ".csv"}
    )

    # --------------------------------------------------------- processing
    # 256/64 measured against the sample corpus: top-1 retrieval accuracy is
    # flat from 120-320 tokens and degrades at 480, so this sits inside the
    # accurate band while keeping chunks small enough for precise page
    # citations. Caveat: that sweep was 8 questions over a synthetic corpus -
    # re-run it on real documents before treating it as tuned.
    chunk_target_tokens: int = 256
    chunk_overlap_tokens: int = 64
    ocr_enabled: bool = True
    # A PDF page yielding fewer characters than this is treated as scanned
    # and routed to OCR instead of the text layer.
    ocr_char_threshold: int = 80

    # --------------------------------------------------------- embeddings
    embedding_provider: Literal["auto", "sentence-transformers", "hashing"] = "auto"
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    embedding_dim: int = 384

    # ---------------------------------------------------------------- llm
    llm_provider: Literal["auto", "anthropic", "openai", "mock"] = "auto"
    anthropic_api_key: str = ""
    anthropic_model: str = "claude-sonnet-5-5"
    openai_api_key: str = ""
    openai_model: str = "gpt-4o-mini"
    llm_max_tokens: int = 1024
    llm_temperature: float = 0.0

    # ---------------------------------------------------------- retrieval
    # vector  -> dense search only
    # hybrid  -> dense + BM25, fused by rank (the default; see
    #            evaluation/results/ for the measurements behind that choice)
    retrieval_strategy: Literal["vector", "hybrid"] = "hybrid"
    retrieval_top_k: int = 8
    # Over-fetch per signal. The surplus is what fusion and the reranker
    # consume; it is not returned.
    retrieval_candidate_k: int = 40
    # Chunks scoring below this cosine similarity never reach the LLM.
    # Applies to the dense signal only - BM25 scores are unbounded, so a
    # fixed floor would mean something different at every corpus size.
    retrieval_min_score: float = 0.05

    # ------------------------------------------------------------- fusion
    fusion_strategy: Literal["rrf", "weighted"] = "rrf"
    # Only read by reciprocal rank fusion. 60 is the value from the original
    # RRF paper and what most implementations use.
    fusion_rrf_k: int = 60
    fusion_vector_weight: float = 1.0
    fusion_lexical_weight: float = 1.0

    # Minimum evidence strength required before the engine will attempt an
    # answer at all. A vector search always returns its nearest neighbours,
    # however distant, so on a large corpus an off-topic question still gets a
    # full context block to talk about.
    #
    # Default is "weak" - effectively off - and that is a measured decision,
    # not an oversight. On the sample corpus with the offline stack:
    #
    #   gate        Correct   CiteDoc   Refused
    #   none        0.774     1.000     0.200
    #   weak        0.774     1.000     0.200
    #   moderate    0.566     0.660     0.800
    #
    # Gating at "moderate" buys 0.60 of refusal for 0.21 of correctness: it
    # wrongly refuses roughly eleven answerable questions to catch three
    # unanswerable ones. Raise it only on a corpus where a wrong answer costs
    # more than a missing one, and re-measure first.
    #
    # The underlying limitation is the extractive fallback, which scores term
    # overlap and has no notion of whether the retrieved text actually answers
    # the question - so it cannot refuse an unanswerable question that shares
    # vocabulary with the corpus. A hosted LLM following the grounding rules
    # in rag/prompts.py is the real fix; that has NOT been measured here
    # because it needs an API key.
    answer_min_evidence: Literal["none", "weak", "moderate"] = "weak"

    # ---------------------------------------------------------- reranking
    # auto -> the built-in proximity reranker. A latency choice, not a quality
    # one: the cross-encoder measures better (MRR 0.981 vs 0.962) but adds
    # ~2s per query on CPU. See app/reranking/registry.py for the table.
    # cross-encoder -> the better ranker. Worth it on a GPU, or wherever two
    # seconds per question is acceptable.
    rerank_provider: Literal["auto", "cross-encoder", "lexical", "none"] = "auto"
    rerank_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    # Candidates fed to the reranker. Larger means better recall into the
    # precision stage and a linearly larger cross-encoder bill.
    rerank_candidate_k: int = 30

    # --------------------------------------------------------------- jobs
    job_workers: int = 2

    @field_validator("storage_dir", mode="before")
    @classmethod
    def _expand(cls, v: object) -> object:
        if isinstance(v, str):
            return Path(os.path.expandvars(v)).expanduser()
        return v

    @field_validator("cors_origins", mode="before")
    @classmethod
    def _split_origins(cls, v: object) -> object:
        if isinstance(v, str):
            return [part.strip() for part in v.split(",") if part.strip()]
        return v

    @property
    def resolved_database_url(self) -> str:
        if self.database_url:
            return self.database_url
        db_path = (PROJECT_ROOT / "data" / "app.db").as_posix()
        return f"sqlite:///{db_path}"

    @property
    def is_postgres(self) -> bool:
        return self.resolved_database_url.startswith(("postgresql", "postgres"))

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    if not settings.secret_key:
        # Ephemeral key: usable locally, explicitly rejected in production.
        if settings.environment == "production":
            raise RuntimeError(
                "SECRET_KEY must be set when ENVIRONMENT=production. "
                "Generate one with: python -c \"import secrets; print(secrets.token_urlsafe(48))\""
            )
        import secrets

        settings.secret_key = secrets.token_urlsafe(48)
    settings.storage_dir.mkdir(parents=True, exist_ok=True)
    url = settings.resolved_database_url
    if url.startswith("sqlite:///"):
        Path(url[len("sqlite:///") :]).parent.mkdir(parents=True, exist_ok=True)
    return settings
