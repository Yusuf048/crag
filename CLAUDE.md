# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

This is a Corrective RAG (CRAG) implementation using LangGraph. The project implements an active RAG system that grades retrieved documents for relevance and supplements retrieval with web search when needed. The implementation is primarily contained in a Jupyter notebook (`langgraph_crag.ipynb`).

## Development Environment

- Python 3.11.13 with conda virtual environment located in `cragenv/`
- Main implementation: `langgraph_crag.ipynb` (Jupyter notebook)
- Environment activation: `source cragenv/bin/activate`

## Key Dependencies

- **LangChain ecosystem**: langchain, langchain-core, langchain-community, langchain-chroma, langchain-ollama, langchain-openai
- **LangGraph**: For building the RAG workflow graph
- **Vector DB**: ChromaDB with Nomic embeddings
- **LLMs**: Ollama (Gemma3:12b) and LMStudio support
- **Web Search**: Tavily API for supplemental web search
- **Document Processing**: BeautifulSoup4, tiktoken for text splitting

## Common Development Commands

```bash
# Activate the virtual environment
source cragenv/bin/activate

# Install a new package
pip install <package_name>

# Run Jupyter to work with the notebook
jupyter notebook langgraph_crag.ipynb

# List installed packages
pip list

# Run Python scripts (if created)
python <script_name>.py
```

## Architecture

The CRAG system implements a state machine workflow with the following components:

1. **State Management**: Uses `GraphState` with a dictionary of keys to maintain conversation state
2. **Main Nodes**:
   - `retrieve`: Fetches documents from ChromaDB vector store
   - `grade_documents`: Evaluates document relevance to the query
   - `generate`: Produces final answer using retrieved/searched documents
   - `transform_query`: Optimizes query for web search
   - `web_search`: Supplements retrieval using Tavily API

3. **Workflow Logic**:
   - Retrieves documents from vector store
   - Grades each document for relevance
   - If any document is irrelevant, transforms query and performs web search
   - Generates answer using relevant documents (either from retrieval or web search)

4. **Key Configuration**:
   - Embeddings: Nomic-embed-text:v1.5 via Ollama
   - LLM: Gemma3:12b via Ollama (configurable)
   - Vector Store: ChromaDB with collection "rag-chroma"
   - Chunk size: 250 tokens with no overlap
   - Web Search: Tavily API (requires TAVILY_API_KEY environment variable)

## Environment Variables

The notebook sets these environment variables:
- `USER_AGENT`: Set to 'myagent' for web scraping
- `TAVILY_API_KEY`: Required for web search functionality (currently hardcoded in notebook)

## Working with the Notebook

The notebook contains all implementation logic. Key cells include:
- Package installation
- Document loading and vector store setup
- Node function definitions (retrieve, generate, grade_documents, transform_query, web_search)
- Graph construction and compilation
- Example queries demonstrating the CRAG workflow

To modify the system:
- Adjust LLM models in the node functions
- Modify document sources in the retriever setup
- Change relevance grading logic in `grade_documents`
- Customize the graph workflow in the StateGraph construction