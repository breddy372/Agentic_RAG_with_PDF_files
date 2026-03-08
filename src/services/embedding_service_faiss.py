import os
import re
import pickle
from pathlib import Path
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from rank_bm25 import BM25Okapi

from src.utils.rag_utils import RAGUtils
from src.utils.log_config import setup_logger

load_dotenv()

logger = setup_logger(__name__)


def _tokenize(text: str) -> list:
    """Simple whitespace + lowercase tokenizer for BM25."""
    return re.findall(r"\w+", text.lower())


class EmbeddingServiceFaiss:
    """Hybrid RAG service combining dense (FAISS) and sparse (BM25) retrieval
    with Reciprocal Rank Fusion (RRF) for result merging."""

    def __init__(
        self,
        extracted_data_dir: str = "extracted_data",
        persist_dir: str = "faiss_index",
        embedding_model: str = "all-MiniLM-L6-v2",
    ):
        """
        Args:
            extracted_data_dir: Path to the extracted_data directory.
            persist_dir: Directory to save/load the FAISS + BM25 indexes.
            embedding_model: HuggingFace sentence-transformers model name.
        """
        self.extracted_data_dir = os.path.abspath(extracted_data_dir)
        self.persist_dir = os.path.abspath(persist_dir)
        self.embedding_model = embedding_model
        self.embeddings = HuggingFaceEmbeddings(
            model_name=embedding_model,
        )
        self.vector_store = None
        self.bm25_index = None
        self.bm25_documents = []  # Parallel list of Document objects for BM25 results

    def build_index(self) -> None:
        """
        Builds both FAISS (dense) and BM25 (sparse) indexes from extracted_data.
        Saves both to persist_dir.
        """
        raw_docs = RAGUtils.extract_documents_with_metadata(self.extracted_data_dir)

        if not raw_docs:
            logger.warning("No documents found. Indexes were not created.")
            return

        # Convert raw dicts to LangChain Document objects
        documents = [
            Document(page_content=doc["content"], metadata=doc["metadata"])
            for doc in raw_docs
        ]

        # --- Dense index (FAISS) ---
        logger.info(f"Building FAISS index from {len(documents)} documents...")
        self.vector_store = FAISS.from_documents(documents, self.embeddings)

        # --- Sparse index (BM25) ---
        logger.info(f"Building BM25 index from {len(documents)} documents...")
        tokenized_corpus = [_tokenize(doc.page_content) for doc in documents]
        self.bm25_index = BM25Okapi(tokenized_corpus)
        self.bm25_documents = documents

        # Save both to disk
        Path(self.persist_dir).mkdir(parents=True, exist_ok=True)
        self.vector_store.save_local(self.persist_dir)

        bm25_path = Path(self.persist_dir) / "bm25_data.pkl"
        with open(bm25_path, "wb") as f:
            pickle.dump({
                "bm25_index": self.bm25_index,
                "documents": self.bm25_documents,
            }, f)

        logger.info(f"FAISS + BM25 indexes saved to {self.persist_dir}")

    def load_index(self) -> None:
        """
        Loads previously saved FAISS and BM25 indexes from persist_dir.
        """
        if not Path(self.persist_dir).exists():
            logger.error(f"Index directory {self.persist_dir} does not exist. Build the index first.")
            return

        # Load FAISS
        self.vector_store = FAISS.load_local(
            self.persist_dir,
            self.embeddings,
            allow_dangerous_deserialization=True,
        )

        # Load BM25
        bm25_path = Path(self.persist_dir) / "bm25_data.pkl"
        if bm25_path.exists():
            with open(bm25_path, "rb") as f:
                bm25_data = pickle.load(f)
                self.bm25_index = bm25_data["bm25_index"]
                self.bm25_documents = bm25_data["documents"]
            logger.info(f"FAISS + BM25 indexes loaded from {self.persist_dir}")
        else:
            logger.warning("BM25 index not found. Only dense search will be available.")

    def _dense_search(self, query: str, k: int = 20) -> list:
        """FAISS similarity search returning (Document, rank) pairs."""
        if self.vector_store is None:
            return []
        return self.vector_store.similarity_search(query, k=k)

    def _sparse_search(self, query: str, k: int = 20) -> list:
        """BM25 keyword search returning top-k Documents."""
        if self.bm25_index is None or not self.bm25_documents:
            return []

        tokenized_query = _tokenize(query)
        scores = self.bm25_index.get_scores(tokenized_query)

        # Get top-k indices sorted by score descending
        top_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:k]
        return [self.bm25_documents[i] for i in top_indices if scores[i] > 0]

    def _reciprocal_rank_fusion(
        self, dense_results: list, sparse_results: list, k: int = 60
    ) -> list:
        """
        Merges dense and sparse results using Reciprocal Rank Fusion (RRF).

        RRF score = sum( 1 / (k + rank) ) across all result lists.

        Args:
            dense_results: Documents from FAISS search.
            sparse_results: Documents from BM25 search.
            k: RRF constant (default 60, standard value).

        Returns:
            List of Documents sorted by fused score (best first).
        """
        fused_scores = {}  # doc_key -> (score, Document)

        for rank, doc in enumerate(dense_results):
            doc_key = (doc.metadata.get("source_file", ""), doc.metadata.get("page_number", 0))
            if doc_key not in fused_scores:
                fused_scores[doc_key] = [0.0, doc]
            fused_scores[doc_key][0] += 1.0 / (k + rank + 1)

        for rank, doc in enumerate(sparse_results):
            doc_key = (doc.metadata.get("source_file", ""), doc.metadata.get("page_number", 0))
            if doc_key not in fused_scores:
                fused_scores[doc_key] = [0.0, doc]
            fused_scores[doc_key][0] += 1.0 / (k + rank + 1)

        # Sort by fused score descending
        sorted_results = sorted(fused_scores.values(), key=lambda x: x[0], reverse=True)
        return [doc for _, doc in sorted_results]

    def search(self, query: str, k: int = 5, mode: str = "hybrid") -> list:
        """
        Performs retrieval against the indexes.

        Args:
            query: The search query string.
            k: Number of top results to return.
            mode: Search mode — "hybrid" (default), "dense", or "sparse".

        Returns:
            List of LangChain Document objects with page_content and metadata.
        """
        if mode == "dense":
            results = self._dense_search(query, k=k)
        elif mode == "sparse":
            results = self._sparse_search(query, k=k)
        else:
            # Hybrid: fetch more candidates from each, then fuse
            fetch_k = k * 4
            dense_results = self._dense_search(query, k=fetch_k)
            sparse_results = self._sparse_search(query, k=fetch_k)
            results = self._reciprocal_rank_fusion(dense_results, sparse_results)[:k]

        logger.info(
            f"[{mode.upper()}] Search returned {len(results)} results "
            f"for query: '{query[:80]}...'"
        )
        return results
