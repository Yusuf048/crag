#!/usr/bin/env python3
"""
Utility script to manage vector stores for RAG comparison.
Provides functions to create, inspect, and manage vector stores.
"""

import os
import sys
import json
import shutil
import argparse
from pathlib import Path
from typing import List, Dict, Optional
import pandas as pd
from tqdm import tqdm

# Add paths
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_ollama import OllamaEmbeddings
from langchain.text_splitter import RecursiveCharacterTextSplitter


class VectorStoreManager:
    """Manager for vector store operations."""

    def __init__(self, vector_store_dir: str = "./vector_stores"):
        """Initialize vector store manager."""
        self.vector_store_dir = Path(vector_store_dir)
        self.vector_store_dir.mkdir(parents=True, exist_ok=True)
        self.persist_dir = self.vector_store_dir / "chroma_comparison"
        self.config_file = self.vector_store_dir / "vector_store_config.json"

    def info(self) -> Dict:
        """Get information about existing vector store."""
        if not self.config_file.exists():
            return {"exists": False}

        with open(self.config_file, 'r') as f:
            config = json.load(f)

        # Check if actual database exists
        db_file = self.persist_dir / "chroma.sqlite3"
        config["exists"] = db_file.exists()
        config["size_mb"] = round(sum(f.stat().st_size for f in self.persist_dir.rglob('*')) / (1024 * 1024), 2) if db_file.exists() else 0

        return config

    def clear(self, confirm: bool = False):
        """Clear existing vector store."""
        if not confirm:
            response = input("Are you sure you want to delete the existing vector store? (yes/no): ")
            if response.lower() != 'yes':
                print("Cancelled.")
                return False

        if self.persist_dir.exists():
            shutil.rmtree(self.persist_dir)
            print(f"✓ Removed vector store at {self.persist_dir}")

        if self.config_file.exists():
            os.remove(self.config_file)
            print(f"✓ Removed configuration file")

        return True

    def create_from_hotpotqa(self, hotpotqa_path: str, max_articles: int = 500):
        """Create vector store from HotPotQA dataset."""
        print(f"\nCreating vector store from HotPotQA dataset...")
        print(f"  Source: {hotpotqa_path}")
        print(f"  Max articles: {max_articles}")

        # Load HotPotQA data
        with open(hotpotqa_path, 'r') as f:
            data = json.load(f)

        if isinstance(data, dict):
            questions = [data]
        else:
            questions = data

        # Extract documents from context
        documents = []
        seen_titles = set()

        for item in tqdm(questions[:max_articles], desc="Extracting documents"):
            for ctx in item.get('context', []):
                if isinstance(ctx, list) and len(ctx) >= 2:
                    title = ctx[0]
                    if title not in seen_titles:
                        content = ' '.join(ctx[1:])
                        if content:
                            documents.append(Document(
                                page_content=content,
                                metadata={'title': title, 'source': 'hotpotqa'}
                            ))
                            seen_titles.add(title)

        print(f"\n✓ Extracted {len(documents)} unique documents")

        # Create vector store
        self._create_vector_store(documents, hotpotqa_path, max_articles)

    def create_from_wikipedia(self, wikipedia_path: str, max_articles: int = 500):
        """Create vector store from Wikipedia dump."""
        print(f"\nCreating vector store from Wikipedia dump...")
        print(f"  Source: {wikipedia_path}")
        print(f"  Max articles: {max_articles}")

        # This is a placeholder - implement actual Wikipedia parsing
        print("⚠ Wikipedia parsing not yet implemented")
        print("  Please use HotPotQA data source instead")

    def _create_vector_store(self, documents: List[Document], source_path: str, max_articles: int):
        """Create the actual vector store from documents."""
        print("\nCreating vector store...")

        # Clear existing if present
        if self.persist_dir.exists():
            print("  Removing existing vector store...")
            shutil.rmtree(self.persist_dir)

        # Initialize embeddings
        embeddings = OllamaEmbeddings(model="nomic-embed-text:v1.5")
        print("  ✓ Initialized embeddings")

        # Split documents into chunks
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=250,
            chunk_overlap=0,
            length_function=len
        )

        splits = text_splitter.split_documents(documents)
        print(f"  ✓ Split into {len(splits)} chunks")

        # Create vector store
        vectorstore = Chroma.from_documents(
            documents=splits,
            embedding=embeddings,
            collection_name="comparison_collection",
            persist_directory=str(self.persist_dir)
        )
        print(f"  ✓ Created vector store with {len(splits)} chunks")

        # Save configuration
        config = {
            'created_at': pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S'),
            'num_documents': len(documents),
            'num_chunks': len(splits),
            'max_articles': max_articles,
            'source_path': source_path,
            'source_type': 'hotpotqa' if 'hotpot' in source_path.lower() else 'wikipedia'
        }

        with open(self.config_file, 'w') as f:
            json.dump(config, f, indent=2)

        print("  ✓ Saved configuration")
        print(f"\n✓ Vector store created successfully at {self.persist_dir}")

    def test_retrieval(self, query: str = "What is the capital of France?"):
        """Test vector store retrieval."""
        info = self.info()
        if not info.get("exists"):
            print("✗ No vector store found. Create one first.")
            return

        print(f"\nTesting retrieval with query: '{query}'")

        # Load vector store
        embeddings = OllamaEmbeddings(model="nomic-embed-text:v1.5")
        vectorstore = Chroma(
            collection_name="comparison_collection",
            embedding_function=embeddings,
            persist_directory=str(self.persist_dir)
        )

        # Create retriever and search
        retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
        docs = retriever.get_relevant_documents(query)

        print(f"\n✓ Retrieved {len(docs)} documents:")
        for i, doc in enumerate(docs, 1):
            print(f"\n{i}. {doc.metadata.get('title', 'Unknown')}")
            print(f"   Content: {doc.page_content[:200]}...")

    def export_stats(self, output_file: str = None):
        """Export vector store statistics."""
        info = self.info()

        if not info.get("exists"):
            print("✗ No vector store found.")
            return

        if output_file:
            with open(output_file, 'w') as f:
                json.dump(info, f, indent=2)
            print(f"✓ Exported stats to {output_file}")
        else:
            print("\nVector Store Statistics:")
            print("-" * 40)
            for key, value in info.items():
                print(f"{key}: {value}")


def main():
    """Main function for command-line interface."""
    parser = argparse.ArgumentParser(description='Manage vector stores for RAG comparison')

    subparsers = parser.add_subparsers(dest='command', help='Command to run')

    # Info command
    parser_info = subparsers.add_parser('info', help='Show vector store information')
    parser_info.add_argument('--dir', type=str, default='./vector_stores',
                            help='Vector store directory')

    # Clear command
    parser_clear = subparsers.add_parser('clear', help='Clear existing vector store')
    parser_clear.add_argument('--dir', type=str, default='./vector_stores',
                             help='Vector store directory')
    parser_clear.add_argument('--force', action='store_true',
                             help='Skip confirmation prompt')

    # Create command
    parser_create = subparsers.add_parser('create', help='Create new vector store')
    parser_create.add_argument('--source', type=str, required=True,
                              help='Path to data source (HotPotQA JSON or Wikipedia dump)')
    parser_create.add_argument('--type', choices=['hotpotqa', 'wikipedia'],
                              default='hotpotqa', help='Type of data source')
    parser_create.add_argument('--max-articles', type=int, default=500,
                              help='Maximum articles to process')
    parser_create.add_argument('--dir', type=str, default='./vector_stores',
                              help='Vector store directory')

    # Test command
    parser_test = subparsers.add_parser('test', help='Test vector store retrieval')
    parser_test.add_argument('--query', type=str,
                            default="What is the capital of France?",
                            help='Test query')
    parser_test.add_argument('--dir', type=str, default='./vector_stores',
                            help='Vector store directory')

    # Export command
    parser_export = subparsers.add_parser('export', help='Export vector store statistics')
    parser_export.add_argument('--output', type=str, help='Output file path')
    parser_export.add_argument('--dir', type=str, default='./vector_stores',
                              help='Vector store directory')

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        return

    # Initialize manager
    manager = VectorStoreManager(args.dir)

    # Execute command
    if args.command == 'info':
        info = manager.info()
        if info.get("exists"):
            print("\n✓ Vector store exists")
            print("-" * 40)
            for key, value in info.items():
                if key != "exists":
                    print(f"{key}: {value}")
        else:
            print("\n✗ No vector store found")

    elif args.command == 'clear':
        manager.clear(confirm=args.force)

    elif args.command == 'create':
        if args.type == 'hotpotqa':
            manager.create_from_hotpotqa(args.source, args.max_articles)
        else:
            manager.create_from_wikipedia(args.source, args.max_articles)

    elif args.command == 'test':
        manager.test_retrieval(args.query)

    elif args.command == 'export':
        manager.export_stats(args.output)


if __name__ == "__main__":
    main()