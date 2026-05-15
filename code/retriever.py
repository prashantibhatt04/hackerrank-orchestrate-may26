"""
retriever.py — TF-IDF corpus loader and search engine.

Loads all markdown files from data/hackerrank/, data/claude/, and data/visa/
at startup, splits them into ~300-word chunks, builds a TF-IDF matrix, and
exposes a search() method used by response_agent.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Chunk:
    """One ~300-word piece of a source document."""
    text: str
    company: str        # "HackerRank" | "Claude" | "Visa"
    source: str         # relative path of the originating file


@dataclass
class SearchResult:
    """What search() returns to the caller."""
    chunks: list[str]
    formatted_text: str = ""
    confidence: float = 0.0   # highest cosine-similarity score (0.0 – 1.0)
    low_confidence: bool = True  # True when confidence < threshold


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# Words per chunk (approximate)
CHUNK_SIZE = 300

# Confidence threshold below which we declare low-confidence
LOW_CONFIDENCE_THRESHOLD = 0.05

# Number of top chunks to return
TOP_K = 5

# Map each corpus sub-directory name to its canonical company label
COMPANY_DIR_MAP = {
    "hackerrank": "HackerRank",
    "claude": "Claude",
    "visa": "Visa",
}


# ---------------------------------------------------------------------------
# Chunking helper
# ---------------------------------------------------------------------------

def _split_into_chunks(text: str, chunk_size: int = CHUNK_SIZE) -> list[str]:
    """Split text into roughly chunk_size-word pieces on word boundaries."""
    words = text.split()
    chunks = []
    for i in range(0, len(words), chunk_size):
        chunk = " ".join(words[i : i + chunk_size])
        if chunk.strip():
            chunks.append(chunk)
    return chunks

# ---------------------------------------------------------------------------
# Main retriever class
# ---------------------------------------------------------------------------

class Retriever:
    """
    Loads the entire support corpus once and answers search queries via TF-IDF.

    Usage:
        retriever = Retriever()
        result = retriever.search("how do I reset my password", company="HackerRank")
    """

    def __init__(self, data_root: Optional[Path] = None):
        # Resolve data/ relative to this file so paths stay portable
        if data_root is None:
            data_root = Path(__file__).parent.parent / "data"

        self._chunks: list[Chunk] = []
        self._vectorizer: TfidfVectorizer = TfidfVectorizer(
            stop_words="english",
            max_features=20_000,
            ngram_range=(1, 2),
        )

        # Load and index all documents
        self._load_corpus(data_root)
        self._build_index()

    # ------------------------------------------------------------------
    # Corpus loading
    # ------------------------------------------------------------------

    def _load_corpus(self, data_root: Path) -> None:
        """Walk each company sub-directory and chunk every .md file found."""
        for dir_name, company_label in COMPANY_DIR_MAP.items():
            company_dir = data_root / dir_name
            if not company_dir.exists():
                continue

            # Recurse into all sub-folders
            for md_file in company_dir.rglob("*.md"):
                self._ingest_file(md_file, company_label)

    def _ingest_file(self, path: Path, company: str) -> None:
        """Read one markdown file, strip front-matter, chunk, and store."""
        try:
            raw = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            return

        # Strip YAML front-matter (--- ... ---) so it doesn't pollute search
        cleaned = re.sub(r"^---.*?---\s*", "", raw, flags=re.DOTALL)

        for chunk_text in _split_into_chunks(cleaned):
            self._chunks.append(Chunk(
                text=chunk_text,
                company=company,
                source=str(path),
            ))

    # ------------------------------------------------------------------
    # TF-IDF index
    # ------------------------------------------------------------------

    def _build_index(self) -> None:
        """Fit TfidfVectorizer on all chunks and store the document matrix."""
        texts = [c.text for c in self._chunks]
        # fit_transform returns a sparse matrix (n_chunks × n_features)
        self._tfidf_matrix = self._vectorizer.fit_transform(texts)

    def _clean_query(self, query: str) -> str:
        """Remove common ticket headers that confuse TF-IDF matching."""
        # This strips out labels like 'Subject:', 'Issue:', etc.
        query = re.sub(r'^(Subject|Issue|Company|Ticket):', '', query, flags=re.IGNORECASE)
        return query.strip()
    
    # ------------------------------------------------------------------
    # Public search interface
    # ------------------------------------------------------------------

    def search(self, query: str, company: Optional[str] = None) -> SearchResult:
        """
        Return the top-K most relevant chunks for query.

        Args:
            query:   Free-text question or ticket issue.
            company: Optional filter — "HackerRank", "Claude", or "Visa".
                     Pass None to search across all companies.

        Returns:
            SearchResult with chunks, confidence, and low_confidence flag.
        """

        query = self._clean_query(query)

        if not query or not self._chunks:
            return SearchResult(chunks=[], confidence=0.0, low_confidence=True)

        # Encode the query with the same fitted vectorizer
        query_vec = self._vectorizer.transform([query])

        if company is not None:
            # Filter to only chunks belonging to the requested company
            indices = [
                i for i, c in enumerate(self._chunks)
                if c.company.lower() == company.lower()
            ]
            if not indices:
                # Fall back to full corpus if company filter yields nothing
                indices = list(range(len(self._chunks)))
        else:
            indices = list(range(len(self._chunks)))

        # Slice the matrix to the relevant rows
        sub_matrix = self._tfidf_matrix[indices]

        # Compute cosine similarity between query and every selected chunk
        scores = cosine_similarity(query_vec, sub_matrix).flatten()

        # Pick top-K by score
        top_local = np.argsort(scores)[::-1][:TOP_K]
        top_global = [indices[i] for i in top_local]

        top_chunks = [self._chunks[i].text for i in top_global]
        top_scores = [float(scores[i]) for i in top_local]

        confidence = top_scores[0] if top_scores else 0.0
        low_confidence = confidence < LOW_CONFIDENCE_THRESHOLD

        formatted_parts = []
        for i, chunk in enumerate(top_chunks, 1):
            formatted_parts.append(f"[Excerpt {i}]\n{chunk}")


        return SearchResult(
            chunks=top_chunks,
            formatted_text="\n\n".join(formatted_parts),
            confidence=confidence,
            low_confidence=low_confidence,
        )
