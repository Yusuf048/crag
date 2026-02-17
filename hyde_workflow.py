#!/usr/bin/env python3
"""
HyDE (Hypothetical Document Embeddings) Workflow Implementation

This module implements HyDE retrieval method which generates a hypothetical
document for a query, embeds it, and uses that embedding to search for similar
real documents in the vector store.

Paper: "Precise Zero-Shot Dense Retrieval without Relevance Labels"
ArXiv: https://arxiv.org/abs/2212.10496
GitHub: https://github.com/texttron/hyde

Key Concept:
- Traditional RAG: Query -> Embed Query -> Search
- HyDE RAG: Query -> Generate Hypothetical Doc -> Embed Doc -> Search

This improves retrieval by searching with document-like embeddings rather
than query embeddings, which often have different embedding distributions.
"""

from typing import Dict, List, Any, Optional
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_chroma import Chroma


class HyDEWorkflow:
    """
    HyDE (Hypothetical Document Embeddings) Retrieval Workflow

    Implements zero-shot dense retrieval by generating hypothetical documents
    and using their embeddings for vector search.
    """

    def __init__(
        self,
        vector_store: Optional[Chroma] = None,
        llm_model_name: str = "openai/gpt-oss-20b",  # UPDATED: Changed default model
        embed_model_name: str = "text-embedding-nomic-embed-text-v1.5",
        api_base: str = "http://127.0.0.1:1234/v1",
        retriever_top_k: int = 8,
        temperature: float = 0.7,
        chroma_persist_dir: Optional[str] = None,
        collection_name: str = "comparison_collection"
    ):
        """
        Initialize HyDE workflow.

        Args:
            vector_store: Pre-initialized Chroma vector store (optional)
            llm_model_name: Name of LLM model for generation
            embed_model_name: Name of embedding model
            api_base: API base URL (for LM Studio or similar)
            retriever_top_k: Number of documents to retrieve
            temperature: Temperature for hypothetical document generation
            chroma_persist_dir: Directory for Chroma persistence (if vector_store not provided)
            collection_name: Name of Chroma collection
        """
        self.llm_model_name = llm_model_name
        self.embed_model_name = embed_model_name
        self.api_base = api_base
        self.retriever_top_k = retriever_top_k
        self.temperature = temperature

        # Initialize LLM for hypothetical document generation
        # Using ChatOpenAI - LM Studio 0.3.9+ automatically separates reasoning in reasoning_content field
        self.llm = ChatOpenAI(
            model=llm_model_name,
            base_url=api_base,
            api_key="lm-studio",
            temperature=0.3,
            max_tokens=150
        )

        # Initialize embeddings
        self.embeddings = OpenAIEmbeddings(
            model=embed_model_name,
            openai_api_base=api_base,
            openai_api_key="lm-studio",
            check_embedding_ctx_length=False
        )

        # Initialize or use provided vector store
        if vector_store is not None:
            self.vectorstore = vector_store
        elif chroma_persist_dir is not None:
            self.vectorstore = Chroma(
                collection_name=collection_name,
                embedding_function=self.embeddings,
                persist_directory=chroma_persist_dir
            )
        else:
            raise ValueError("Either vector_store or chroma_persist_dir must be provided")

        print(f"HyDE initialized with model: {llm_model_name}")
        print(f"  Retriever top_k: {retriever_top_k}")
        print(f"  Temperature: {temperature}")

    def generate_hypothetical_document(self, query: str) -> str:
        """
        Generate a hypothetical document that would answer the query.

        This is the core of HyDE - we create a "fake" document that represents
        what an ideal answer would look like, then use its embedding to find
        real documents with similar content.

        LM Studio 0.3.9+ automatically separates reasoning into reasoning_content field,
        so response.content contains only the final answer.

        Args:
            query: User's question

        Returns:
            Generated hypothetical document (reasoning automatically excluded)
        """
        # Simple prompt for hypothetical document generation
        messages = [
            {
                "role": "user",
                "content": f"""Answer this question in 2-3 sentences as if writing a Wikipedia paragraph.

Question: {query}

Answer:"""
            }
        ]

        try:
            # ChatOpenAI automatically uses the chat completions API
            # LM Studio separates reasoning into reasoning_content field automatically
            response = self.llm.invoke(messages)
            hypothetical_doc = response.content.strip()

            # Debug: Check if there's reasoning_content in the response
            if hasattr(response, 'response_metadata'):
                metadata = response.response_metadata
                if 'reasoning_content' in metadata:
                    print(f"[HyDE DEBUG] Reasoning was separated: {metadata['reasoning_content'][:100]}...")

            # Simple fallback if too short
            if len(hypothetical_doc) < 10:
                return query

            return hypothetical_doc
        except Exception as e:
            print(f"[HyDE ERROR] {e}")
            return query

    def retrieve_documents(self, query: str, top_k: Optional[int] = None) -> List[Dict[str, Any]]:
        """
        Retrieve documents using HyDE approach.

        Steps:
        1. Generate hypothetical document from query
        2. Embed the hypothetical document
        3. Search vector store using hypothetical document embedding

        Args:
            query: User's question
            top_k: Number of documents to retrieve (overrides default)

        Returns:
            List of retrieved documents with metadata
        """
        k = top_k if top_k is not None else self.retriever_top_k

        # Step 1: Generate hypothetical document
        hypothetical_doc = self.generate_hypothetical_document(query)

        print(f"\n[HyDE] Original Query: {query}")
        print(f"[HyDE] Hypothetical Document: {hypothetical_doc[:200]}...")

        # Step 2 & 3: Embed and search (handled by vectorstore)
        # We search using the hypothetical document instead of the query
        retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": k}
        )
        # FIXED: Use invoke() instead of deprecated get_relevant_documents()
        docs = retriever.invoke(hypothetical_doc)

        # Format results
        retrieved = []
        for doc in docs:
            retrieved.append({
                'content': doc.page_content,
                'metadata': doc.metadata
            })

        print(f"[HyDE] Retrieved {len(retrieved)} documents")
        return retrieved

    def generate_answer(self, query: str, documents: List[Dict[str, Any]], dataset_name: str = "") -> str:
        """
        Generate final answer using retrieved documents.

        LM Studio 0.3.9+ automatically separates reasoning into reasoning_content field,
        so response.content contains only the final answer.

        Args:
            query: User's question
            documents: Retrieved documents
            dataset_name: Dataset name for prompt customization (NEW)

        Returns:
            Generated answer (reasoning automatically excluded)
        """
        # Check if we need concise answers (for 2WikiMultihopQA)
        use_concise = dataset_name == "2wikimultihopqa"

        # Prepare context from documents
        context = "\n\n".join([
            f"Document {i+1}:\n{doc['content']}"
            for i, doc in enumerate(documents)
        ])

        # Generate answer using chat format
        if use_concise:
            prompt_content = f"""Answer the following question using ONLY the context provided.
Give a SHORT, DIRECT answer - just the answer itself with no explanation.
Do not include reasoning, tables, or formatting. Just the answer.

Context:
{context}

Question: {query}

Answer (be concise - just the answer, nothing else):"""
        else:
            prompt_content = f"""Answer the following question based on the provided context. Be concise and specific.

Context:
{context}

Question: {query}

Answer:"""

        messages = [
            {
                "role": "user",
                "content": prompt_content
            }
        ]

        try:
            # ChatOpenAI automatically uses the chat completions API
            # LM Studio separates reasoning into reasoning_content field automatically
            response = self.llm.invoke(messages)
            return response.content.strip()
        except Exception as e:
            print(f"Error generating answer: {e}")
            return f"Error: {str(e)}"

    def query(self, question: str, top_k: Optional[int] = None, dataset_name: str = "") -> Dict[str, Any]:
        """
        Main query method - retrieves documents and generates answer.

        Args:
            question: User's question
            top_k: Number of documents to retrieve (optional override)
            dataset_name: Dataset name for prompt customization (NEW)

        Returns:
            Dictionary containing:
            - response: Generated answer
            - documents: Retrieved documents
            - hypothetical_document: Generated hypothetical document
        """
        # Generate hypothetical document
        hypothetical_doc = self.generate_hypothetical_document(question)

        # Retrieve documents using HyDE
        documents = self.retrieve_documents(question, top_k)

        # Generate answer
        answer = self.generate_answer(question, documents, dataset_name=dataset_name)

        return {
            'response': answer,
            'generation': answer,  # Alias for compatibility
            'documents': documents,
            'hypothetical_document': hypothetical_doc,
            'method': 'HyDE'
        }


# Example usage and testing
if __name__ == "__main__":
    """
    Example usage of HyDE workflow.
    Requires LM Studio running with appropriate models.
    """
    import sys

    # Check if vector store path is provided
    if len(sys.argv) < 2:
        print("Usage: python hyde_workflow.py <vector_store_path>")
        print("Example: python hyde_workflow.py ./vector_stores/chroma_comparison")
        sys.exit(1)

    vector_store_path = sys.argv[1]

    # Initialize HyDE
    hyde = HyDEWorkflow(
        chroma_persist_dir=vector_store_path,
        llm_model_name="openai/gpt-oss-20b",  # UPDATED: Changed to user's model
        embed_model_name="text-embedding-nomic-embed-text-v1.5",
        api_base="http://127.0.0.1:1234/v1",
        retriever_top_k=5
    )

    # Test query
    test_question = "What is the capital of France?"
    print(f"\n{'='*80}")
    print(f"Testing HyDE with question: {test_question}")
    print(f"{'='*80}\n")

    result = hyde.query(test_question)

    print(f"\n{'='*80}")
    print(f"RESULTS")
    print(f"{'='*80}")
    print(f"\nHypothetical Document:\n{result['hypothetical_document']}")
    print(f"\nRetrieved {len(result['documents'])} documents")
    print(f"\nFinal Answer:\n{result['response']}")
    print(f"\n{'='*80}")
