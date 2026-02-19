"""
05_rag_agent.py - RAG (Retrieval-Augmented Generation) Agent

This example demonstrates:
- Document loading and chunking
- Vector embeddings with sentence-transformers
- FAISS vector store for retrieval
- RAG-enhanced agent responses

Prerequisites:
- AWS credentials configured
- Claude 4 Sonnet enabled in Bedrock (us-west-2)
- sentence-transformers, faiss-cpu installed
"""

import os
from typing import List, Dict, Any
from dataclasses import dataclass
import numpy as np
from strands import Agent, tool
from strands.models.bedrock import BedrockModel

# Set AWS region
os.environ.setdefault("AWS_DEFAULT_REGION", "us-west-2")


@dataclass
class Document:
    """Represents a document chunk."""
    content: str
    metadata: Dict[str, Any]
    embedding: np.ndarray = None


class SimpleVectorStore:
    """Simple in-memory vector store using FAISS."""

    def __init__(self, embedding_dim: int = 384):
        self.documents: List[Document] = []
        self.embedding_dim = embedding_dim
        self.index = None
        self._init_faiss()

    def _init_faiss(self):
        """Initialize FAISS index."""
        try:
            import faiss
            self.index = faiss.IndexFlatL2(self.embedding_dim)
        except ImportError:
            print("FAISS not installed. Using simple numpy similarity.")
            self.index = None

    def add_documents(self, documents: List[Document]):
        """Add documents to the store."""
        self.documents.extend(documents)

        if self.index is not None:
            import faiss
            embeddings = np.array([doc.embedding for doc in documents]).astype('float32')
            self.index.add(embeddings)

    def search(self, query_embedding: np.ndarray, k: int = 5) -> List[Document]:
        """Search for similar documents."""
        if self.index is not None:
            import faiss
            query = np.array([query_embedding]).astype('float32')
            distances, indices = self.index.search(query, k)
            return [self.documents[i] for i in indices[0] if i < len(self.documents)]
        else:
            # Fallback to numpy cosine similarity
            similarities = []
            for doc in self.documents:
                sim = np.dot(query_embedding, doc.embedding) / (
                    np.linalg.norm(query_embedding) * np.linalg.norm(doc.embedding)
                )
                similarities.append((sim, doc))
            similarities.sort(reverse=True, key=lambda x: x[0])
            return [doc for _, doc in similarities[:k]]


class EmbeddingModel:
    """Wrapper for sentence-transformers embeddings."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            self.dimension = self.model.get_sentence_embedding_dimension()
        except ImportError:
            print("sentence-transformers not installed. Using random embeddings for demo.")
            self.model = None
            self.dimension = 384

    def embed(self, text: str) -> np.ndarray:
        """Generate embedding for text."""
        if self.model:
            return self.model.encode(text)
        else:
            # Fallback to random embeddings for demo
            np.random.seed(hash(text) % 2**32)
            return np.random.rand(self.dimension).astype('float32')

    def embed_batch(self, texts: List[str]) -> np.ndarray:
        """Generate embeddings for multiple texts."""
        if self.model:
            return self.model.encode(texts)
        else:
            return np.array([self.embed(t) for t in texts])


class DocumentProcessor:
    """Handles document loading and chunking."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def chunk_text(self, text: str, metadata: Dict = None) -> List[Document]:
        """Split text into overlapping chunks."""
        chunks = []
        start = 0
        metadata = metadata or {}

        while start < len(text):
            end = start + self.chunk_size

            # Try to break at sentence boundary
            if end < len(text):
                # Look for sentence end
                for punct in ['. ', '! ', '? ', '\n\n']:
                    last_punct = text[start:end].rfind(punct)
                    if last_punct != -1:
                        end = start + last_punct + len(punct)
                        break

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(Document(
                    content=chunk_text,
                    metadata={**metadata, "chunk_index": len(chunks)}
                ))

            start = end - self.chunk_overlap

        return chunks

    def load_text_file(self, filepath: str) -> List[Document]:
        """Load and chunk a text file."""
        with open(filepath, 'r', encoding='utf-8') as f:
            text = f.read()
        return self.chunk_text(text, {"source": filepath})


class RAGAgent:
    """Agent with RAG capabilities."""

    def __init__(self):
        self.embedding_model = EmbeddingModel()
        self.vector_store = SimpleVectorStore(self.embedding_model.dimension)
        self.processor = DocumentProcessor()

        # Configure Bedrock model
        self.model = BedrockModel(
            model_id="us.anthropic.claude-sonnet-4-20250514-v1:0",
            region_name="us-west-2",
            temperature=0.3,
        )

        # Create retrieval tool
        self.retrieval_tool = self._create_retrieval_tool()

        # Create agent
        self.agent = Agent(
            model=self.model,
            tools=[self.retrieval_tool],
            system_prompt="""You are a helpful assistant with access to a knowledge base.
When answering questions:
1. Use the search_knowledge_base tool to find relevant information
2. Base your answers on the retrieved information
3. If the information isn't in the knowledge base, say so
4. Always cite which documents you're using
5. Be accurate and don't make up information not in the sources"""
        )

    def _create_retrieval_tool(self):
        """Create the retrieval tool."""
        vector_store = self.vector_store
        embedding_model = self.embedding_model

        @tool
        def search_knowledge_base(query: str, num_results: int = 5) -> str:
            """
            Search the knowledge base for relevant information.

            Args:
                query: The search query
                num_results: Number of results to return (default 5)

            Returns:
                Relevant document chunks from the knowledge base
            """
            # Generate query embedding
            query_embedding = embedding_model.embed(query)

            # Search vector store
            results = vector_store.search(query_embedding, k=num_results)

            if not results:
                return "No relevant information found in the knowledge base."

            # Format results
            formatted = []
            for i, doc in enumerate(results, 1):
                source = doc.metadata.get('source', 'Unknown')
                formatted.append(f"[Source {i}: {source}]\n{doc.content}")

            return "\n\n---\n\n".join(formatted)

        return search_knowledge_base

    def add_documents(self, texts: List[str], metadatas: List[Dict] = None):
        """Add documents to the knowledge base."""
        metadatas = metadatas or [{}] * len(texts)

        all_chunks = []
        for text, metadata in zip(texts, metadatas):
            chunks = self.processor.chunk_text(text, metadata)
            all_chunks.extend(chunks)

        # Generate embeddings
        print(f"Generating embeddings for {len(all_chunks)} chunks...")
        for chunk in all_chunks:
            chunk.embedding = self.embedding_model.embed(chunk.content)

        # Add to vector store
        self.vector_store.add_documents(all_chunks)
        print(f"Added {len(all_chunks)} chunks to knowledge base.")

    def add_file(self, filepath: str):
        """Add a text file to the knowledge base."""
        chunks = self.processor.load_text_file(filepath)

        for chunk in chunks:
            chunk.embedding = self.embedding_model.embed(chunk.content)

        self.vector_store.add_documents(chunks)
        print(f"Added {len(chunks)} chunks from {filepath}")

    def query(self, question: str) -> str:
        """Query the RAG agent."""
        return str(self.agent(question))


# Sample knowledge base content for demo
SAMPLE_KNOWLEDGE_BASE = [
    {
        "content": """
        Data Center Infrastructure Investment Guide 2026

        The data center industry is experiencing unprecedented growth driven by AI workloads.
        Hyperscalers (Amazon, Microsoft, Google, Meta) are investing over $700 billion in 2026.

        Key Infrastructure Categories:

        1. Power & Electrical Infrastructure
        - Companies: Schneider Electric, Eaton, ABB, Vertiv
        - Focus: UPS systems, switchgear, PDUs, power distribution
        - Growth driver: AI data centers require 1,800W+ per GPU

        2. Cooling Solutions
        - Companies: Vertiv, Modine, nVent Electric
        - Focus: Liquid cooling, immersion cooling, thermal management
        - Growth driver: Traditional air cooling insufficient for AI workloads

        3. Optical Networking
        - Companies: Amphenol, Coherent, Lumentum, Fabrinet
        - Focus: 800G/1.6T transceivers, fiber optics
        - Growth driver: AI clusters require 10-100x more fiber
        """,
        "metadata": {"source": "DC_Infrastructure_Guide", "category": "overview"}
    },
    {
        "content": """
        Nuclear Power for Data Centers

        Big Tech is going nuclear for reliable baseload power:

        Microsoft: $1.6B, 20-year deal to restart Three Mile Island (835MW)
        Amazon: $20B+ investment, X-energy partnership for 5GW SMRs by 2039
        Google: First corporate SMR fleet deal with Kairos Power (500MW by 2030)

        Top Nuclear Stocks:
        - NuScale Power (SMR): First NRC-certified SMR design
        - Constellation Energy (CEG): Largest US nuclear fleet, Microsoft deal
        - Cameco (CCJ): Largest Western uranium producer
        - Centrus Energy (LEU): Only US domestic HALEU supplier

        The nuclear renaissance is driven by:
        - Data centers needing 24/7 baseload power
        - AI workloads projected to reach 123 GW by 2035
        - Carbon-free energy requirements
        """,
        "metadata": {"source": "Nuclear_Power_Report", "category": "energy"}
    },
    {
        "content": """
        Copper: AI's Hidden Bottleneck

        Copper is critical infrastructure for data centers:

        Demand Statistics:
        - Single hyperscale DC needs up to 50,000 tonnes of copper
        - Data center copper demand: 475,000 tons in 2026
        - Global deficit: 320,000+ tons expected in 2026

        Price Outlook:
        - Current: $11,700/ton (record high)
        - JPMorgan Q2 2026: $12,500/ton
        - UBS End 2026: $13,000/ton

        Top Copper Stocks:
        - Freeport-McMoRan (FCX): 70% of US refined copper production
        - Southern Copper (SCCO): 76% pure copper exposure
        - Global X Copper ETF (COPX): +97% in 2025
        """,
        "metadata": {"source": "Copper_Analysis", "category": "commodities"}
    },
]


def main():
    print("=" * 60)
    print("RAG AGENT WITH AWS BEDROCK & STRANDS")
    print("=" * 60)

    # Create RAG agent
    rag_agent = RAGAgent()

    # Load sample knowledge base
    print("\n[Loading Knowledge Base...]")
    for doc in SAMPLE_KNOWLEDGE_BASE:
        rag_agent.add_documents([doc["content"]], [doc["metadata"]])

    print(f"\nKnowledge base loaded with {len(rag_agent.vector_store.documents)} chunks.")

    # Example queries
    queries = [
        "What are the key power infrastructure companies for data centers?",
        "Which tech companies are investing in nuclear power?",
        "Why is copper important for AI data centers?",
        "What is the price outlook for copper?",
        "Tell me about cooling solutions for AI workloads.",
    ]

    print("\n" + "=" * 60)
    print("EXAMPLE QUERIES")
    print("=" * 60)

    for query in queries:
        print(f"\n--- Query: {query} ---")
        response = rag_agent.query(query)
        print(f"\nResponse:\n{response}")
        print("-" * 40)

    # Interactive mode
    print("\n" + "=" * 60)
    print("INTERACTIVE MODE (type 'quit' to exit)")
    print("=" * 60)

    while True:
        try:
            user_query = input("\nYour question: ").strip()
            if user_query.lower() in ['quit', 'exit', 'q']:
                break
            if user_query:
                response = rag_agent.query(user_query)
                print(f"\nAnswer:\n{response}")
        except KeyboardInterrupt:
            break

    print("\nGoodbye!")


if __name__ == "__main__":
    main()
