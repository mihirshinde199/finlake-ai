import json
import math
import os
import re
from collections import Counter
from pathlib import Path

import pymupdf
from dotenv import load_dotenv
from google import genai
from google.genai import types
from pydantic import BaseModel

from finlake.ingestion.models import BronzeDocumentRecord

load_dotenv()

DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_EMBEDDING_DIMS = 768
RRF_K = 60


class DocumentChunk(BaseModel):
    """One searchable piece of text from a specific PDF page, plus its meaning vector."""

    chunk_id: str
    document_id: str
    original_filename: str
    page_number: int
    text: str
    embedding: list[float]


class SearchHit(BaseModel):
    """One search result returned to the user or MCP agent with exact citation info."""

    chunk_id: str
    original_filename: str
    page_number: int
    snippet: str
    rrf_score: float
    keyword_rank: int | None
    semantic_rank: int | None = None


def tokenize(text: str) -> list[str]:
    """Split text into simple lowercase words and numbers for keyword matching."""
    return re.findall(r"[a-z0-9]+", text.lower())


def split_page_into_chunks(
    text: str, chunk_size: int = 1000, overlap: int = 150
) -> list[str]:
    """Break a long page into overlapping pieces so sentences aren't cut in half."""
    cleaned = re.sub(r"\s+", " ", text).strip()
    if len(cleaned) < 40:
        return []

    chunks: list[str] = []
    step = max(chunk_size - overlap, 1)
    for start in range(0, len(cleaned), step):
        piece = cleaned[start : start + chunk_size].strip()
        if len(piece) >= 40:
            chunks.append(piece)
        if start + chunk_size >= len(cleaned):
            break
    return chunks


def cosine_similarity(vec_a: list[float], vec_b: list[float]) -> float:
    """Measure how close two meaning vectors are (1.0 = identical, 0.0 = unrelated)."""
    dot = sum(a * b for a, b in zip(vec_a, vec_b, strict=True))
    norm_a = math.sqrt(sum(a * a for a in vec_a))
    norm_b = math.sqrt(sum(b * b for b in vec_b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def compute_bm25_scores(query: str, documents: list[str]) -> list[float]:
    """Score each document chunk by keyword relevance (BM25)."""
    query_terms = tokenize(query)
    if not query_terms or not documents:
        return [0.0] * len(documents)

    tokenized_docs = [tokenize(doc) for doc in documents]
    doc_count = len(tokenized_docs)
    avg_doc_len = sum(len(d) for d in tokenized_docs) / doc_count or 1.0

    # Count in how many chunks each word appears (rare words get higher weight)
    doc_freq: Counter[str] = Counter()
    for tokens in tokenized_docs:
        for word in set(tokens):
            doc_freq[word] += 1

    k1 = 1.5
    b = 0.75
    scores: list[float] = []

    for tokens in tokenized_docs:
        term_counts = Counter(tokens)
        doc_len = len(tokens)
        score = 0.0

        for term in query_terms:
            freq = term_counts.get(term, 0)
            if freq == 0:
                continue
            df = doc_freq[term]
            idf = math.log(1.0 + (doc_count - df + 0.5) / (df + 0.5))
            numerator = freq * (k1 + 1.0)
            denominator = freq + k1 * (1.0 - b + b * (doc_len / avg_doc_len))
            score += idf * (numerator / denominator)

        scores.append(score)

    return scores


class HybridDocumentIndex:
    """Builds, saves, and searches a keyword + Gemini vector index over Bronze PDFs."""

    def __init__(
        self,
        index_path: Path = Path("data/gold/hybrid_index.json"),
        embedding_model: str | None = None,
        dimensions: int = DEFAULT_EMBEDDING_DIMS,
        client: genai.Client | None = None,
    ) -> None:
        self.index_path = index_path
        self.embedding_model = embedding_model or os.getenv(
            "GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL
        )
        self.dimensions = dimensions
        self.client = client  # Lazy initialization + Dependency Injection
        self.chunks: list[DocumentChunk] = []

    def _get_client(self) -> genai.Client:
        if self.client is None:
            self.client = genai.Client()
        return self.client

    def _embed_texts(self, texts: list[str], task_type: str) -> list[list[float]]:
        """Call Gemini to turn a batch of text chunks into meaning vectors."""
        client = self._get_client()
        vectors: list[list[float]] = []

        # Process 20 chunks at a time to stay well within API request limits
        batch_size = 20
        for i in range(0, len(texts), batch_size):
            batch = texts[i : i + batch_size]
            response = client.models.embed_content(
                model=self.embedding_model,
                contents=batch,
                config=types.EmbedContentConfig(
                    task_type=task_type,
                    output_dimensionality=self.dimensions,
                ),
            )
            vectors.extend(list(emb.values) for emb in response.embeddings)

        return vectors

    def build_from_manifest(
        self, manifest_path: Path = Path("data/bronze/manifest.jsonl")
    ) -> int:
        """Read every Bronze PDF, split into page chunks, embed them, and save to disk."""
        if not manifest_path.exists():
            raise FileNotFoundError(f"Bronze manifest not found: {manifest_path}")

        raw_chunks: list[tuple[str, str, str, int, str]] = []
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = BronzeDocumentRecord.model_validate_json(line)
            pdf_path = Path(record.stored_path)

            with pymupdf.open(pdf_path) as doc:
                for page_idx, page in enumerate(doc, start=1):
                    pieces = split_page_into_chunks(page.get_text("text"))
                    for piece_idx, text in enumerate(pieces, start=1):
                        chunk_id = f"{record.document_id}_p{page_idx}_c{piece_idx}"
                        raw_chunks.append(
                            (
                                chunk_id,
                                record.document_id,
                                record.original_filename,
                                page_idx,
                                text,
                            )
                        )

        if not raw_chunks:
            self.chunks = []
            return 0

        embeddings = self._embed_texts(
            [item[4] for item in raw_chunks],
            task_type="RETRIEVAL_DOCUMENT",
        )

        self.chunks = [
            DocumentChunk(
                chunk_id=chunk_id,
                document_id=doc_id,
                original_filename=filename,
                page_number=page_num,
                text=text,
                embedding=vector,
            )
            for (chunk_id, doc_id, filename, page_num, text), vector in zip(
                raw_chunks, embeddings, strict=True
            )
        ]

        self.save()
        return len(self.chunks)

    def save(self) -> None:
        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        payload = [chunk.model_dump() for chunk in self.chunks]
        self.index_path.write_text(json.dumps(payload), encoding="utf-8")

    def load(self) -> int:
        if not self.index_path.exists():
            raise FileNotFoundError(
                f"Hybrid index not found at {self.index_path}. Build it first."
            )
        raw_items = json.loads(self.index_path.read_text(encoding="utf-8"))
        self.chunks = [DocumentChunk.model_validate(item) for item in raw_items]
        return len(self.chunks)

    def search(self, query: str, top_k: int = 5) -> list[SearchHit]:
        """Run BM25 keyword search + Gemini vector search and blend with RRF."""
        if not self.chunks:
            self.load()

        # Judge 1: Keyword Search (BM25)
        bm25_scores = compute_bm25_scores(query, [c.text for c in self.chunks])
        keyword_order = sorted(
            [i for i, score in enumerate(bm25_scores) if score > 0.0],
            key=lambda i: bm25_scores[i],
            reverse=True,
        )
        keyword_ranks = {idx: rank for rank, idx in enumerate(keyword_order, start=1)}

        # Judge 2: Meaning Search (Gemini Embeddings + Cosine Similarity)
        query_vector = self._embed_texts([query], task_type="RETRIEVAL_QUERY")[0]
        sem_scores = [
            cosine_similarity(query_vector, chunk.embedding) for chunk in self.chunks
        ]
        semantic_order = sorted(
            range(len(self.chunks)), key=lambda i: sem_scores[i], reverse=True
        )
        semantic_ranks = {idx: rank for rank, idx in enumerate(semantic_order, start=1)}

        # Combine both judges with Reciprocal Rank Fusion (RRF)
        combined: list[tuple[int, float]] = []
        for idx in range(len(self.chunks)):
            kw_rank = keyword_ranks.get(idx)
            sem_rank = semantic_ranks[idx]
            rrf = (1.0 / (RRF_K + kw_rank) if kw_rank else 0.0) + (
                1.0 / (RRF_K + sem_rank)
            )
            combined.append((idx, rrf))

        combined.sort(key=lambda item: item[1], reverse=True)

        hits: list[SearchHit] = []
        for idx, score in combined[:top_k]:
            chunk = self.chunks[idx]
            hits.append(
                SearchHit(
                    chunk_id=chunk.chunk_id,
                    original_filename=chunk.original_filename,
                    page_number=chunk.page_number,
                    snippet=chunk.text,
                    rrf_score=round(score, 5),
                    keyword_rank=keyword_ranks.get(idx),
                    semantic_rank=semantic_ranks[idx],
                )
            )
        return hits

    def search_keyword_only(self, query: str, top_k: int = 5) -> list[SearchHit]:
        """Run offline BM25 keyword search (zero API cost, safe for public demos)."""
        if not self.chunks:
            self.load()

        bm25_scores = compute_bm25_scores(query, [c.text for c in self.chunks])
        ranked = sorted(
            [i for i, score in enumerate(bm25_scores) if score > 0.0],
            key=lambda i: bm25_scores[i],
            reverse=True,
        )

        hits: list[SearchHit] = []
        for rank, idx in enumerate(ranked[:top_k], start=1):
            chunk = self.chunks[idx]
            hits.append(
                SearchHit(
                    chunk_id=chunk.chunk_id,
                    original_filename=chunk.original_filename,
                    page_number=chunk.page_number,
                    snippet=chunk.text,
                    rrf_score=round(bm25_scores[idx], 5),
                    keyword_rank=rank,
                    semantic_rank=None,
                )
            )
        return hits