"""
Compression methods for RAG pipelines.

This module contains implementations of various document compression methods
that can be used in RAG (Retrieval-Augmented Generation) pipelines to reduce
the token count of retrieved documents while preserving relevant information.

Available Compressors:
- RECOMP: Extractive and abstractive compression with selective augmentation
- AutoCompressors: Learned summary vectors for context compression
"""

from .recomp import RECOMPWorkflow, ExtractiveCompressor, AbstractiveCompressor, RECOMPConfig
from .autocompressor import AutoCompressorWorkflow, AutoCompressorConfig

__all__ = [
    # RECOMP
    "RECOMPWorkflow",
    "ExtractiveCompressor",
    "AbstractiveCompressor",
    "RECOMPConfig",
    # AutoCompressors
    "AutoCompressorWorkflow",
    "AutoCompressorConfig",
]
