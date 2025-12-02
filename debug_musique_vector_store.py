#!/usr/bin/env python3
"""
Debug script to check MuSiQue vector store issue
"""
import sys
from pathlib import Path
from dataset_loaders import DatasetLoader
from langchain_core.documents import Document as LangchainDoc
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings

def main():
    print("="*80)
    print("MuSiQue Vector Store Debug")
    print("="*80)

    # 1. Load MuSiQue data
    print("\n1. Loading MuSiQue data...")
    loader = DatasetLoader()
    questions, documents = loader.load_dataset(
        'musique',
        'musique/data/musique_ans_v1.0_dev.jsonl',
        max_questions=5
    )

    print(f"   Loaded {len(questions)} questions")
    print(f"   Extracted {len(documents)} documents")

    if len(documents) == 0:
        print("   ERROR: No documents extracted!")
        return

    # 2. Check document format
    print("\n2. Checking document format...")
    first_doc = documents[0]
    print(f"   First document keys: {list(first_doc.keys())}")
    print(f"   Has 'content': {'content' in first_doc}")
    print(f"   Has 'title': {'title' in first_doc}")
    print(f"   Content length: {len(first_doc.get('content', ''))} chars")
    print(f"   Content preview: {first_doc.get('content', '')[:100]}...")

    # 3. Create test vector store
    print("\n3. Creating test vector store...")

    embeddings = OpenAIEmbeddings(
        model="text-embedding-nomic-embed-text-v1.5",
        openai_api_base="http://127.0.0.1:1234/v1",
        openai_api_key="lm-studio",
        check_embedding_ctx_length=False
    )

    # Convert to Langchain documents
    docs = []
    for doc in documents:
        docs.append(LangchainDoc(
            page_content=doc['content'],
            metadata={'title': doc['title']}
        ))

    print(f"   Created {len(docs)} Langchain documents")

    # Create vector store
    persist_dir = "vector_stores/musique_debug_test"
    import shutil
    if Path(persist_dir).exists():
        shutil.rmtree(persist_dir)

    vectorstore = Chroma.from_documents(
        documents=docs,
        embedding=embeddings,
        collection_name="comparison_collection",
        persist_directory=persist_dir
    )

    print(f"   Vector store created at {persist_dir}")

    # 4. Test retrieval
    print("\n4. Testing retrieval...")

    test_query = questions[0]['question']
    print(f"   Test query: {test_query}")

    # Try different k values
    for k in [1, 5, 10, 20]:
        try:
            results = vectorstore.similarity_search(test_query, k=k)
            print(f"   k={k}: Retrieved {len(results)} documents")
            if results:
                print(f"      First result title: {results[0].metadata.get('title', 'No title')}")
                print(f"      First result content: {results[0].page_content[:100]}...")
        except Exception as e:
            print(f"   k={k}: ERROR - {e}")

    # 5. Check collection directly
    print("\n5. Checking collection directly...")
    collection = vectorstore._collection
    count = collection.count()
    print(f"   Collection document count: {count}")

    if count == 0:
        print("   ERROR: Vector store is empty after creation!")
    elif count != len(docs):
        print(f"   WARNING: Expected {len(docs)} documents, found {count}")
    else:
        print(f"   ✓ Document count matches")

    # 6. Test with HyDE workflow
    print("\n6. Testing with HyDE workflow...")
    from hyde_workflow import HyDEWorkflow

    hyde = HyDEWorkflow(
        vector_store=vectorstore,
        llm_model_name="openai/gpt-oss-20b",
        retriever_top_k=5
    )

    retrieved_docs = hyde.retrieve_documents(test_query)
    print(f"   HyDE retrieved {len(retrieved_docs)} documents")

    if len(retrieved_docs) == 0:
        print("   ERROR: HyDE retrieval returned 0 documents!")
    else:
        print(f"   ✓ HyDE retrieval working")
        print(f"      First doc title: {retrieved_docs[0]['metadata'].get('title', 'No title')}")

    print("\n" + "="*80)
    print("Debug complete")
    print("="*80)

if __name__ == '__main__':
    main()
