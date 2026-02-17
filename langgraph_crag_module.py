"""
Module wrapper for CRAG implementation to work with comparison framework.
Provides a clean interface to the CRAG workflow from langgraph_crag.ipynb.
"""

import os
import sys
from typing import Dict, List, Any, Optional
from dataclasses import dataclass
import time

# LangChain imports
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_community.tools.tavily_search import TavilySearchResults

# LangGraph imports
from langgraph.graph import END, StateGraph
from typing_extensions import TypedDict


class GraphState(TypedDict):
    """
    Represents the state of our graph.
    """
    question: str
    generation: str
    documents: List[str]
    relevance: str
    dataset_name: str  # NEW: Track dataset for prompt customization


# Prompt templates for different datasets
CONCISE_PROMPT_TEMPLATE = """Answer the following question using ONLY the context provided.
Give a SHORT, DIRECT answer - just the answer itself with no explanation.
Do not include reasoning, tables, or formatting. Just the answer.

Context: {context}

Question: {question}

Answer (be concise - just the answer, nothing else):"""

CONCISE_PROMPT_NO_CONTEXT = """Answer the following question.
Give a SHORT, DIRECT answer - just the answer itself with no explanation.
If you don't know, say "I don't know".

Question: {question}

Answer (be concise - just the answer, nothing else):"""

DEFAULT_PROMPT_TEMPLATE = """You are an assistant for question-answering tasks.
Use the following context to answer the question.
If you don't know the answer, just say that you don't know.

Context: {context}

Question: {question}

Answer:"""

DEFAULT_PROMPT_NO_CONTEXT = """You are an assistant for question-answering tasks.
The question is: {question}

Unfortunately, no relevant documents were found to answer this question.
Please provide the best answer you can based on your knowledge, or indicate if you cannot answer.

Answer:"""


class CRAGWorkflow:
    """
    CRAG (Corrective Retrieval-Augmented Generation) workflow implementation.
    """

    def __init__(self,
                 vector_store=None,
                 llm_model_name: str = "gemma-3-12b-it-dwq",
                 embed_model_name: str = "text-embedding-nomic-embed-text-v1.5",
                 api_base: str = "http://127.0.0.1:1234/v1",
                 collection_name: str = "rag-chroma",
                 chunk_size: int = 250,
                 chunk_overlap: int = 0,
                 retriever_top_k: int = 8):
        """
        Initialize CRAG workflow.

        Args:
            vector_store: Existing vector store (if None, creates new one)
            llm_model_name: Name of the LLM model to use
            embed_model_name: Name of the embedding model
            api_base: API base URL for LM Studio
            collection_name: Name of the ChromaDB collection
            chunk_size: Size of text chunks
            chunk_overlap: Overlap between chunks
            retriever_top_k: Number of documents to fetch per query (modified)
        """
        print("\n=== Initializing CRAG Workflow ===")

        # Initialize LLM
        self.llm = ChatOpenAI(model=llm_model_name, temperature=0, openai_api_base=api_base, openai_api_key="lm-studio")
        # UPDATED: Use same model for grading instead of compact-7b to save RAM
        self.llm_grade = ChatOpenAI(model=llm_model_name, temperature=0, openai_api_base=api_base, openai_api_key="lm-studio")
        print(f"  ✓ LLM initialized: {llm_model_name}")

        # Initialize embeddings
        self.embed_model = OpenAIEmbeddings(
            model=embed_model_name,
            openai_api_base=api_base,
            openai_api_key="lm-studio",
            check_embedding_ctx_length=False
        )
        print(f"  ✓ Embeddings initialized: {embed_model_name}")

        # Initialize or use provided vector store
        if vector_store:
            self.vectorstore = vector_store
            print(f"  ✓ Using provided vector store")
        else:
            self.vectorstore = Chroma(
                collection_name=collection_name,
                embedding_function=self.embed_model,
                persist_directory="./chroma_db"
            )
            print(f"  ✓ Created new vector store: {collection_name}")

        # NOTE (modified): store and apply configurable retrieval amount
        self.retriever_top_k = retriever_top_k
        # self.retriever = self.vectorstore.as_retriever(
        #     search_kwargs={"k": 8}
        # )
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": self.retriever_top_k}
        )

        # Initialize web search (optional)
        try:
            self.web_search_tool = TavilySearchResults(k=3)
            print("  ✓ Web search initialized")
        except:
            self.web_search_tool = None
            print("  ⚠ Web search not available (no API key)")

        # Build the workflow graph
        self.app = self._build_graph()
        print("  ✓ CRAG workflow graph built")

    def _build_graph(self):
        """Build the CRAG workflow graph."""

        workflow = StateGraph(GraphState)

        # Define nodes
        workflow.add_node("retrieve", self._retrieve)
        workflow.add_node("grade_documents", self._grade_documents)
        workflow.add_node("generate", self._generate)
        workflow.add_node("transform_query", self._transform_query)
        workflow.add_node("web_search", self._web_search)

        # Build graph
        workflow.set_entry_point("retrieve")
        workflow.add_edge("retrieve", "grade_documents")
        workflow.add_conditional_edges(
            "grade_documents",
            self._decide_to_generate,
            {
                "transform_query": "transform_query",
                "generate": "generate",
            },
        )
        workflow.add_edge("transform_query", "web_search")
        workflow.add_edge("web_search", "generate")
        workflow.add_edge("generate", END)

        return workflow.compile()

    def set_retriever_top_k(self, top_k: int):
        """Update retriever's top_k setting (modified)."""
        self.retriever_top_k = top_k
        if hasattr(self.retriever, "search_kwargs"):
            self.retriever.search_kwargs["k"] = top_k

    def _retrieve(self, state: GraphState) -> GraphState:
        """Retrieve documents from vectorstore."""
        question = state["question"]
        documents = self.retriever.get_relevant_documents(question)

        # Convert documents to strings
        doc_strings = [doc.page_content for doc in documents]

        return {"documents": doc_strings, "question": question}

    def _grade_documents(self, state: GraphState) -> GraphState:
        """Grade the relevance of retrieved documents."""
        question = state["question"]
        documents = state["documents"]

        # Grade each document
        grade_prompt = PromptTemplate(
            template="""You are a grader assessing relevance of a retrieved document to a user question.
            Here is the retrieved document: {document}
            Here is the user question: {question}

            If the document contains keywords or information related to the user question, grade it as relevant.
            Give a binary score 'yes' or 'no' to indicate whether the document is relevant to the question.
            Provide the binary score as a JSON object with a single key 'score' and value 'yes' or 'no'.

            Response:""",
            input_variables=["question", "document"],
        )

        grader = grade_prompt | self.llm_grade | JsonOutputParser()

        filtered_docs = []
        for doc in documents:
            try:
                score = grader.invoke({"question": question, "document": doc})
                if score.get("score", "no").lower() == "yes":
                    filtered_docs.append(doc)
            except:
                # If parsing fails, try alternative grading
                grade_result = self._alternative_grade(question, doc)
                if grade_result:
                    filtered_docs.append(doc)

        # Determine if web search is needed (only if NO documents are relevant)
        search = "Yes" if len(filtered_docs) == 0 else "No"

        return {"documents": filtered_docs, "question": question, "relevance": search}

    def _alternative_grade(self, question: str, document: str) -> bool:
        """Alternative grading method with more lenient evaluation."""
        grade_prompt = PromptTemplate(
            template="""Assess if this document is relevant to answer the question.

            Question: {question}
            Document: {document}

            Is this document helpful for answering the question? Reply with just YES or NO.""",
            input_variables=["question", "document"]
        )

        try:
            grader = grade_prompt | self.llm_grade | StrOutputParser()
            result = grader.invoke({"question": question, "document": document})

            # More lenient parsing
            result_lower = result.lower()
            if "yes" in result_lower and "no" not in result_lower[:result_lower.index("yes")]:
                return True

            # Check for keyword overlap as fallback
            question_words = set(question.lower().split())
            doc_words = set(document.lower().split())
            overlap = question_words.intersection(doc_words)

            # If significant overlap, consider relevant
            if len(overlap) > min(3, len(question_words) // 3):
                return True

        except Exception as e:
            print(f"Alternative grading error: {e}")

        return False

    def _decide_to_generate(self, state: GraphState) -> str:
        """Decide whether to generate answer or search web."""
        relevance = state.get("relevance", "No")

        if relevance == "Yes":
            return "transform_query"
        else:
            return "generate"

    def _generate(self, state: GraphState) -> GraphState:
        """Generate final answer using retrieved documents."""
        question = state["question"]
        documents = state["documents"]
        dataset_name = state.get("dataset_name", "")

        # Select prompt template based on dataset
        # Use concise prompts for 2WikiMultihopQA (expects short, extractive answers)
        use_concise = dataset_name == "2wikimultihopqa"

        # Create generation prompt
        if documents:
            context = "\n\n".join(documents)
            if use_concise:
                prompt_template = CONCISE_PROMPT_TEMPLATE
            else:
                prompt_template = DEFAULT_PROMPT_TEMPLATE
        else:
            context = ""
            if use_concise:
                prompt_template = CONCISE_PROMPT_NO_CONTEXT
            else:
                prompt_template = DEFAULT_PROMPT_NO_CONTEXT

        prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["question", "context"] if documents else ["question"]
        )

        rag_chain = prompt | self.llm | StrOutputParser()

        if documents:
            generation = rag_chain.invoke({"question": question, "context": context})
        else:
            generation = rag_chain.invoke({"question": question})

        return {"documents": documents, "question": question, "generation": generation, "dataset_name": dataset_name}

    def _transform_query(self, state: GraphState) -> GraphState:
        """Transform the query for better web search."""
        question = state["question"]

        # Query rewriting prompt
        prompt = PromptTemplate(
            template="""You are generating a web search query.
            Convert the following question into a better search query:

            Question: {question}

            Search Query:""",
            input_variables=["question"],
        )

        rewriter = prompt | self.llm | StrOutputParser()
        transformed = rewriter.invoke({"question": question})

        return {"documents": state.get("documents", []), "question": transformed}

    def _web_search(self, state: GraphState) -> GraphState:
        """Perform web search to supplement retrieval."""
        question = state["question"]

        if self.web_search_tool:
            try:
                # Perform web search
                results = self.web_search_tool.invoke({"query": question})

                # Extract content from results
                web_docs = []
                for result in results:
                    if isinstance(result, dict) and 'content' in result:
                        web_docs.append(result['content'])

                return {"documents": web_docs, "question": question}
            except Exception as e:
                print(f"Web search error: {e}")
                return {"documents": [], "question": question}
        else:
            # No web search available, return empty docs
            return {"documents": [], "question": question}

    def run(self, question: str, top_k: Optional[int] = None, dataset_name: str = "") -> Dict[str, Any]:
        """
        Run the CRAG workflow for a given question.

        Args:
            question: The question to answer
            top_k: Optional override for retrieval depth (modified)
            dataset_name: Dataset name for prompt customization (NEW)

        Returns:
            Dictionary containing the generation and other metadata
        """
        start_time = time.time()

        if top_k is not None:
            self.set_retriever_top_k(top_k)

        # Create initial state
        initial_state = {
            "question": question,
            "generation": "",
            "documents": [],
            "relevance": "No",
            "dataset_name": dataset_name  # NEW: Pass dataset name for prompt selection
        }

        # Run the workflow
        try:
            result = self.app.invoke(initial_state)
            total_time = time.time() - start_time

            return {
                "generation": result.get("generation", ""),
                "documents": result.get("documents", []),
                "relevance": result.get("relevance", "No"),
                "time": total_time,
                "response": result.get("generation", "")  # Alias for compatibility
            }
        except Exception as e:
            print(f"Error in CRAG workflow: {e}")
            return {
                "generation": f"Error: {str(e)}",
                "documents": [],
                "relevance": "Error",
                "time": time.time() - start_time,
                "response": f"Error: {str(e)}"
            }

    def query(self, question: str, top_k: Optional[int] = None, dataset_name: str = "") -> Dict[str, Any]:
        """
        Alias for run() method for compatibility with REAR interface.

        Args:
            question: The question to answer
            top_k: Optional override for retrieval depth (modified)
            dataset_name: Dataset name for prompt customization (NEW)

        Returns:
            Dictionary containing the response
        """
        return self.run(question, top_k=top_k, dataset_name=dataset_name)


# Regular RAG implementation (without corrective mechanisms)
class RegularRAGWorkflow:
    """
    Regular RAG workflow without CRAG's corrective mechanisms.
    """

    def __init__(self,
                 vector_store=None,
                 llm_model_name: str = "gemma-3-12b-it-dwq",
                 embed_model_name: str = "text-embedding-nomic-embed-text-v1.5",
                 api_base: str = "http://127.0.0.1:1234/v1",
                 collection_name: str = "rag-chroma",
                 chunk_size: int = 250,
                 chunk_overlap: int = 0,
                 retriever_top_k: int = 8):
        """
        Initialize Regular RAG workflow.
        """
        print("\n=== Initializing Regular RAG Workflow ===")

        # Initialize LLM
        self.llm = ChatOpenAI(model=llm_model_name, temperature=0, openai_api_base=api_base, openai_api_key="lm-studio")
        print(f"  ✓ LLM initialized: {llm_model_name}")

        # Initialize embeddings
        self.embed_model = OpenAIEmbeddings(
            model=embed_model_name,
            openai_api_base=api_base,
            openai_api_key="lm-studio",
            check_embedding_ctx_length=False
        )
        print(f"  ✓ Embeddings initialized: {embed_model_name}")

        # Initialize or use provided vector store
        if vector_store:
            self.vectorstore = vector_store
            print(f"  ✓ Using provided vector store")
        else:
            self.vectorstore = Chroma(
                collection_name=collection_name,
                embedding_function=self.embed_model,
                persist_directory="./chroma_db"
            )
            print(f"  ✓ Created new vector store: {collection_name}")

        # NOTE (modified): store configurable retrieval amount
        self.retriever_top_k = retriever_top_k
        # self.retriever = self.vectorstore.as_retriever(
        #     search_kwargs={"k": 8}
        # )
        self.retriever = self.vectorstore.as_retriever(
            search_kwargs={"k": self.retriever_top_k}
        )

    def set_retriever_top_k(self, top_k: int):
        """Update retriever top_k for future queries (modified)."""
        self.retriever_top_k = top_k
        if hasattr(self.retriever, "search_kwargs"):
            self.retriever.search_kwargs["k"] = top_k

    def run(self, question: str, top_k: Optional[int] = None, dataset_name: str = "") -> Dict[str, Any]:
        """
        Run the Regular RAG workflow for a given question.

        Args:
            question: The question to answer
            top_k: Optional override for retrieval depth (modified)
            dataset_name: Dataset name for prompt customization (NEW)

        Returns:
            Dictionary containing the generation and other metadata
        """
        start_time = time.time()

        # Select prompt template based on dataset
        use_concise = dataset_name == "2wikimultihopqa"

        try:
            if top_k is not None:
                self.set_retriever_top_k(top_k)

            # Retrieve documents
            documents = self.retriever.get_relevant_documents(question)
            doc_strings = [doc.page_content for doc in documents]

            # Generate answer
            if doc_strings:
                context = "\n\n".join(doc_strings)
                # NEW: Use concise prompt for 2WikiMultihopQA
                if use_concise:
                    prompt_template = CONCISE_PROMPT_TEMPLATE
                else:
                    prompt_template = DEFAULT_PROMPT_TEMPLATE

                prompt = PromptTemplate(
                    template=prompt_template,
                    input_variables=["question", "context"]
                )

                rag_chain = prompt | self.llm | StrOutputParser()
                generation = rag_chain.invoke({"question": question, "context": context})
            else:
                generation = "No relevant documents found to answer the question."

            total_time = time.time() - start_time

            return {
                "generation": generation,
                "documents": doc_strings,
                "time": total_time,
                "response": generation  # Alias for compatibility
            }
        except Exception as e:
            print(f"Error in Regular RAG workflow: {e}")
            return {
                "generation": f"Error: {str(e)}",
                "documents": [],
                "time": time.time() - start_time,
                "response": f"Error: {str(e)}"
            }

    def query(self, question: str, top_k: Optional[int] = None, dataset_name: str = "") -> Dict[str, Any]:
        """
        Alias for run() method for compatibility.
        """
        return self.run(question, top_k=top_k, dataset_name=dataset_name)
