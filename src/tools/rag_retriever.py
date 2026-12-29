"""Curriculum ingestion, chunking and retrieval for the Advisor Agent.

The pipeline follows module 6 and 7 of the Advanced Agentic AI track: load the
markdown curriculum, split it into 500 token chunks with 50 tokens of overlap,
embed each chunk, store it in Chroma with metadata, and retrieve with a latency
budget of 1000 milliseconds.

The embedder is a local hash of word counts. There is no embedding API key in
this environment, so retrieval matches vocabulary rather than meaning. The
README labels that as a stand-in; the chunking, the store, the metadata and the
latency measurement are real.
"""
from __future__ import annotations

import json
import math
import os
import re
import time

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from ..state import (
    CHROMA_DIR,
    CHUNK_OVERLAP_TOKENS,
    CHUNK_TOKENS,
    CURRICULUM_DIR,
    RETRIEVAL_BUDGET_MS,
)

COLLECTION = "sprints_curriculum"
DEFAULT_K = 5
CONFIDENT_DISTANCE = 1.75

STOPWORDS = {
    "the", "a", "an", "and", "or", "of", "to", "in", "on", "for", "is", "are", "was", "were",
    "do", "does", "did", "how", "what", "when", "where", "which", "who", "why", "i", "my",
    "me", "we", "you", "your", "it", "this", "that", "with", "can", "should", "would", "be",
    "have", "has", "if", "at", "by", "from", "as", "about", "there", "their", "them",
}

SYNONYMS = {
    "memory": ["checkpointer", "thread", "conversation", "state"],
    "remember": ["memory", "checkpointer", "thread"],
    "grade": ["score", "rubric", "assessor", "feedback"],
    "grading": ["score", "rubric", "assessor", "feedback"],
    "chunk": ["chunking", "overlap", "token", "split"],
    "chunking": ["chunk", "overlap", "token"],
    "retrieval": ["retrieve", "chroma", "embedding", "vector"],
    "rag": ["retrieval", "chunk", "chroma", "citation"],
    "placement": ["partner", "readiness", "recommendation", "approval"],
    "salary": ["egp", "band", "compensation"],
    "sandbox": ["isolation", "timeout", "execution", "security"],
    "interrupt": ["human", "approval", "pause", "resume"],
    "cap": ["limit", "iterations", "three"],
    "agent": ["orchestrator", "worker", "react", "langgraph"],
    "langgraph": ["state", "graph", "node", "edge", "checkpointer"],
    "chat": ["conversation", "thread", "memory"],
    "conversation": ["thread", "memory", "checkpoint"],
    "session": ["thread", "memory"],
    "sessions": ["thread", "memory"],
    "sign": ["approval", "interrupt", "human"],
    "stop": ["interrupt", "limit", "cap"],
    "forever": ["cap", "limit", "iterations"],
    "pieces": ["chunk", "tokens"],
    "size": ["chunk", "tokens"],
    "person": ["human", "approval"],
    "people": ["human", "approval"],
    "remember": ["memory", "checkpointer", "thread"],
    "forget": ["memory", "checkpointer", "thread"],
}


class TfidfEmbeddings(Embeddings):
    """A local TF-IDF embedder, standing in for a hosted embedding model.

    There is no embedding API key in this environment, so the index uses term
    frequency times inverse document frequency over the curriculum vocabulary.
    It is fitted once during ingestion and saved next to the Chroma collection,
    so a query is embedded in exactly the same space as the chunks. Retrieval
    is real vector search; what it lacks is the semantic generalisation a
    neural embedding model would add.
    """

    def __init__(self, vocabulary: dict[str, int] | None = None, idf: list[float] | None = None) -> None:
        self.vocabulary = vocabulary or {}
        self.idf = idf or []

    @classmethod
    def fit(cls, texts: list[str]) -> "TfidfEmbeddings":
        """Build the vocabulary and the document frequencies from the corpus."""
        document_frequency: dict[str, int] = {}
        for text in texts:
            for token in set(keywords(text)):
                document_frequency[token] = document_frequency.get(token, 0) + 1
        vocabulary = {token: index for index, token in enumerate(sorted(document_frequency))}
        total = max(1, len(texts))
        idf = [math.log((1 + total) / (1 + document_frequency[token])) + 1.0 for token in sorted(document_frequency)]
        return cls(vocabulary, idf)

    def save(self, path: str) -> None:
        """Persist the fitted space next to the index."""
        with open(path, "w", encoding="utf-8") as handle:
            json.dump({"vocabulary": self.vocabulary, "idf": self.idf}, handle)

    @classmethod
    def load(cls, path: str) -> "TfidfEmbeddings":
        """Load a saved space, or fit an empty one if the file is missing."""
        if not os.path.exists(path):
            return cls()
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
        return cls(payload["vocabulary"], payload["idf"])

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * len(self.vocabulary)
        counts: dict[str, int] = {}
        for token in keywords(text):
            counts[token] = counts.get(token, 0) + 1
        for token, count in counts.items():
            index = self.vocabulary.get(token)
            if index is None:
                continue
            vector[index] = (1.0 + math.log(count)) * self.idf[index]
        norm = math.sqrt(sum(value * value for value in vector)) or 1.0
        return [value / norm for value in vector]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._vector(text)


def tokenize(text: str) -> list[str]:
    """Split text the way the chunker counts it: on whitespace."""
    return re.findall(r"\S+", text)


def chunk_text(text: str, size: int = CHUNK_TOKENS, overlap: int = CHUNK_OVERLAP_TOKENS) -> list[str]:
    """Split text into overlapping token windows.

    Args:
        text: the document body.
        size: maximum tokens per chunk, 500 by default.
        overlap: tokens repeated between neighbouring chunks, 50 by default.
    """
    tokens = tokenize(text)
    if not tokens:
        return []
    step = max(1, size - overlap)
    chunks = []
    for start in range(0, len(tokens), step):
        window = tokens[start : start + size]
        if not window:
            break
        chunks.append(" ".join(window))
        if start + size >= len(tokens):
            break
    return chunks


def _title_of(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return "Curriculum document"


def split_sections(text: str) -> list[tuple[str, str]]:
    """Split a markdown document on level two headings.

    Chunking inside a section keeps a chunk about one topic. A 500 token window
    still applies, but it never merges the end of one section with the start of
    an unrelated one.
    """
    lines = text.splitlines()
    title = _title_of(text)
    sections: list[tuple[str, list[str]]] = []
    heading = title
    buffer: list[str] = []
    for line in lines:
        if line.startswith("## "):
            if buffer:
                sections.append((heading, buffer))
            heading = line[3:].strip()
            buffer = []
        elif line.startswith("# "):
            continue
        else:
            buffer.append(line)
    if buffer:
        sections.append((heading, buffer))
    return [(name, "\n".join(body).strip()) for name, body in sections if "\n".join(body).strip()]


def load_documents(directory: str = CURRICULUM_DIR) -> list[Document]:
    """Read every markdown file in the curriculum directory and chunk it."""
    documents: list[Document] = []
    for name in sorted(os.listdir(directory)):
        if not name.endswith(".md"):
            continue
        path = os.path.join(directory, name)
        with open(path, encoding="utf-8") as handle:
            body = handle.read()
        title = _title_of(body)
        position = 0
        for heading, section in split_sections(body):
            for chunk in chunk_text(section):
                documents.append(
                    Document(
                        page_content=chunk,
                        metadata={
                            "source": name,
                            "title": title,
                            "section": heading,
                            "chunk_id": f"{name.replace('.md', '')}#{position:02d}",
                            "chunk_index": position,
                            "tokens": len(tokenize(chunk)),
                        },
                    )
                )
                position += 1
    return documents


def build_index(rebuild: bool = True, persist_dir: str = CHROMA_DIR) -> dict:
    """Load the curriculum into Chroma and return a summary.

    Args:
        rebuild: drop the existing collection first, so a re-run never doubles up.
        persist_dir: directory Chroma writes to.
    """
    documents = load_documents()
    os.makedirs(persist_dir, exist_ok=True)
    embeddings = TfidfEmbeddings.fit([doc.page_content for doc in documents])
    embeddings.save(os.path.join(persist_dir, "embedding_space.json"))
    store = Chroma(collection_name=COLLECTION, embedding_function=embeddings, persist_directory=persist_dir)
    if rebuild:
        try:
            store.delete_collection()
        except Exception:  # nothing to delete on the first build
            pass
        store = Chroma(collection_name=COLLECTION, embedding_function=embeddings, persist_directory=persist_dir)
    store.add_documents(documents, ids=[doc.metadata["chunk_id"] for doc in documents])
    return {
        "chunks": len(documents),
        "documents": len({doc.metadata["source"] for doc in documents}),
        "tokens": sum(doc.metadata["tokens"] for doc in documents),
        "persist_dir": persist_dir,
        "chunk_tokens": CHUNK_TOKENS,
        "overlap_tokens": CHUNK_OVERLAP_TOKENS,
    }


def open_index(persist_dir: str = CHROMA_DIR) -> Chroma:
    """Open the existing Chroma collection with its fitted embedding space."""
    embeddings = TfidfEmbeddings.load(os.path.join(persist_dir, "embedding_space.json"))
    if not embeddings.vocabulary:
        raise RuntimeError("the curriculum index has no embedding space, run build_index() first")
    return Chroma(collection_name=COLLECTION, embedding_function=embeddings, persist_directory=persist_dir)


def retrieve(query: str, k: int = DEFAULT_K, store: Chroma | None = None) -> dict:
    """Retrieve curriculum chunks for a query and time the call.

    Args:
        query: the learner's question, or a reformulated version of it.
        k: how many chunks to return.
        store: an open Chroma collection, built if omitted.
    """
    collection = store or open_index()
    started = time.perf_counter()
    scored = collection.similarity_search_with_score(query, k=k)
    latency_ms = (time.perf_counter() - started) * 1000
    documents = [
        {
            "chunk_id": document.metadata["chunk_id"],
            "source": document.metadata["source"],
            "title": document.metadata["title"],
            "section": document.metadata.get("section", ""),
            "tokens": document.metadata["tokens"],
            "distance": round(float(distance), 4),
            "text": document.page_content,
        }
        for document, distance in scored
    ]
    return {
        "query": query,
        "documents": documents,
        "latency_ms": round(latency_ms, 2),
        "within_budget": latency_ms < RETRIEVAL_BUDGET_MS,
        "best_distance": documents[0]["distance"] if documents else None,
    }


def keywords(text: str) -> set[str]:
    """Content words of a question, lowercased."""
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if word not in STOPWORDS and len(word) > 2}


def corpus_vocabulary() -> set[str]:
    """Every term the index was fitted on."""
    if "_VOCAB" not in globals():
        space = TfidfEmbeddings.load(os.path.join(CHROMA_DIR, "embedding_space.json"))
        globals()["_VOCAB"] = set(space.vocabulary)
    return globals()["_VOCAB"]


def _coverage(query: str, documents: list[dict]) -> tuple[float, str]:
    wanted = keywords(query)
    if not wanted:
        return 0.0, "the question has no content words to match"
    corpus = " ".join(document["text"] for document in documents).lower()
    covered = {word for word in wanted if word in corpus}
    return len(covered) / len(wanted), ", ".join(sorted(wanted - covered))


def assess_sufficiency(
    query: str,
    result: dict,
    threshold: float = CONFIDENT_DISTANCE,
    alternative: str | None = None,
) -> tuple[bool, str]:
    """Decide whether retrieved context can answer the question.

    Three checks, all mechanical: whether the question's content words appear
    in the retrieved text, whether the best distance is inside the range where
    this index is usually right, and, when the learner's own wording is outside
    the curriculum's vocabulary, whether the rewritten query is covered.

    Args:
        query: the learner's original question.
        result: what `retrieve` returned.
        threshold: the distance above which a match is not trusted.
        alternative: the reformulated query, when this is a later reflection round.
    """
    documents = result["documents"]
    if not documents:
        return False, "no chunks retrieved"

    coverage, missing = _coverage(query, documents)
    distance_ok = result["best_distance"] is None or result["best_distance"] <= threshold

    if coverage >= 0.7 and distance_ok:
        return True, f"retrieved text covers {coverage:.0%} of the question at distance {result['best_distance']}"

    if alternative and alternative.strip() and alternative != query:
        vocabulary = corpus_vocabulary()
        wanted = keywords(query)
        unknown = {word for word in wanted if word not in vocabulary}
        if wanted and len(unknown) / len(wanted) >= 0.25:
            alt_coverage, _ = _coverage(alternative, documents)
            if alt_coverage >= 0.7 and distance_ok:
                return True, (
                    f"the learner's wording ({', '.join(sorted(unknown))}) is outside the curriculum vocabulary, "
                    f"and the rewritten query covers {alt_coverage:.0%} of the retrieved text at distance "
                    f"{result['best_distance']}"
                )

    if not distance_ok:
        return False, f"best distance {result['best_distance']} is above the confident range {threshold}"
    return False, f"retrieved text covers {coverage:.0%} of the question, missing {missing}"


def reformulate(query: str, attempt: int = 1) -> str:
    """Rewrite a query with the vocabulary the curriculum actually uses.

    Args:
        query: the learner's original question.
        attempt: which reflection round this is, used to widen the rewrite.
    """
    words = keywords(query)
    expansions: list[str] = []
    for word in sorted(words):
        expansions.extend(SYNONYMS.get(word, [])[: 2 if attempt == 1 else 4])
    if attempt >= 2:
        expansions.extend(["sprints", "curriculum", "module"])
    additions = [term for term in dict.fromkeys(expansions) if term not in query.lower()]
    if not additions:
        return query
    return f"{query} {' '.join(additions)}"


if __name__ == "__main__":
    print(build_index())
    sample = retrieve("How does the checkpointer keep memory between turns?")
    print(sample["latency_ms"], "ms", sample["best_distance"], assess_sufficiency("How does the checkpointer keep memory between turns?", sample))
