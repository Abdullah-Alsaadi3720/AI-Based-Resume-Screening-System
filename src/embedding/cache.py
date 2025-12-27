"""Embedding cache manager for storing and retrieving pre-computed embeddings.

Reduces repeated encoding by caching embeddings to disk using pickle.
Useful for iterative experimentation and parameter tuning.
"""
from __future__ import annotations

import os
import pickle
import hashlib
from typing import Dict, List, Optional, Tuple
import numpy as np
from pathlib import Path


class EmbeddingCache:
    """Manages caching of text embeddings to disk.
    
    Uses pickle format for efficient storage and retrieval.
    Cache keys are based on text content hash to ensure correctness.
    """
    
    def __init__(self, cache_dir: str = ".embedding_cache"):
        """Initialize cache.
        
        Args:
            cache_dir: Directory to store cache files
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(exist_ok=True)
    
    def get_cache_path(self, model_name: str) -> Path:
        """Get cache file path for a model."""
        safe_name = model_name.replace('/', '_').replace('\\', '_')
        return self.cache_dir / f"embeddings_{safe_name}.pkl"
    
    def load_cache(self, model_name: str) -> Dict[str, np.ndarray]:
        """Load cached embeddings from disk.
        
        Args:
            model_name: Name of the embedding model
            
        Returns:
            Dictionary mapping text hashes to embeddings, or empty dict if not found
        """
        cache_path = self.get_cache_path(model_name)
        
        if not cache_path.exists():
            return {}
        
        try:
            with open(cache_path, 'rb') as f:
                return pickle.load(f)
        except Exception as e:
            print(f"Warning: Failed to load cache from {cache_path}: {e}")
            return {}
    
    def save_cache(self, model_name: str, cache_dict: Dict[str, np.ndarray]) -> None:
        """Save embeddings to disk.
        
        Args:
            model_name: Name of the embedding model
            cache_dict: Dictionary of text hashes to embeddings
        """
        cache_path = self.get_cache_path(model_name)
        
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(cache_dict, f)
        except Exception as e:
            print(f"Warning: Failed to save cache to {cache_path}: {e}")
    
    def hash_text(self, text: str) -> str:
        """Generate hash of text for cache key.
        
        Args:
            text: Text to hash
            
        Returns:
            SHA256 hash of the text
        """
        return hashlib.sha256(text.encode()).hexdigest()
    
    def get_embeddings(
        self,
        texts: List[str],
        model_name: str,
        encoder,
        batch_size: int = 32
    ) -> Tuple[List[np.ndarray], Dict[str, np.ndarray]]:
        """Get embeddings with caching.
        
        Returns cached embeddings when available, computes and caches new ones otherwise.
        
        Args:
            texts: List of texts to embed
            model_name: Name of embedding model
            encoder: Encoder object with encode() method
            batch_size: Batch size for encoding
            
        Returns:
            Tuple of (embeddings list, updated cache dict)
        """
        # Load existing cache
        cache = self.load_cache(model_name)
        
        # Separate cached and uncached texts
        text_hashes = [self.hash_text(t) for t in texts]
        cached_embeddings = [cache.get(h) for h in text_hashes]
        uncached_indices = [i for i, emb in enumerate(cached_embeddings) if emb is None]
        
        # Compute uncached embeddings
        new_embeddings = []
        if uncached_indices:
            uncached_texts = [texts[i] for i in uncached_indices]
            new_embeddings = encoder.encode(uncached_texts, batch_size=batch_size, normalize=True)
            
            # Update cache
            for idx, embedding in zip(uncached_indices, new_embeddings):
                cache[text_hashes[idx]] = embedding
            
            self.save_cache(model_name, cache)
        
        # Assemble final embeddings list
        embeddings = []
        new_idx = 0
        for i, cached_emb in enumerate(cached_embeddings):
            if cached_emb is not None:
                embeddings.append(cached_emb)
            else:
                embeddings.append(new_embeddings[new_idx])
                new_idx += 1
        
        return embeddings, cache
    
    def clear_cache(self, model_name: Optional[str] = None) -> None:
        """Clear cache files.
        
        Args:
            model_name: Specific model to clear, or None to clear all
        """
        if model_name:
            cache_path = self.get_cache_path(model_name)
            if cache_path.exists():
                cache_path.unlink()
        else:
            # Clear all cache files
            for cache_file in self.cache_dir.glob("embeddings_*.pkl"):
                cache_file.unlink()
    
    def cache_stats(self) -> Dict[str, int]:
        """Get cache statistics.
        
        Returns:
            Dictionary with cache information
        """
        stats = {}
        for cache_file in self.cache_dir.glob("embeddings_*.pkl"):
            try:
                with open(cache_file, 'rb') as f:
                    cache_dict = pickle.load(f)
                    model_name = cache_file.stem.replace("embeddings_", "")
                    stats[model_name] = len(cache_dict)
            except Exception as e:
                print(f"Error reading {cache_file}: {e}")
        
        return stats
