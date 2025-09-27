"""
Smart model management for EduQuery that handles both local development and cloud deployment.
This module provides automatic fallback from local submodules to HuggingFace Hub downloads.
"""

import os
from typing import Optional
from sentence_transformers import SentenceTransformer
from .logging_config import get_logger

logger = get_logger(__name__)

# Default model configurations (in order of preference)
DEFAULT_MODELS = [
    {
        "name": "all-MiniLM-L6-v2", 
        "local_path": "models/all-MiniLM-L6-v2",
        "hf_name": "sentence-transformers/all-MiniLM-L6-v2",
        "description": "Faster, smaller model for cloud deployment"
    },
    {
        "name": "all-mpnet-base-v2",
        "local_path": "models/all-mpnet-base-v2",
        "hf_name": "sentence-transformers/all-mpnet-base-v2",
        "description": "Best overall performance, recommended"
    },
    {
        "name": "multi-qa-mpnet-base-dot-v1",
        "local_path": "models/multi-qa-mpnet-base-dot-v1", 
        "hf_name": "sentence-transformers/multi-qa-mpnet-base-dot-v1",
        "description": "Optimized for question-answering"
    }
]

def get_model_config(model_name_or_path: str) -> Optional[dict]:
    """Get model configuration by name or path."""
    for config in DEFAULT_MODELS:
        if (model_name_or_path == config["name"] or 
            model_name_or_path == config["local_path"] or
            model_name_or_path == config["hf_name"]):
            return config
    return None

def is_local_model_available(local_path: str) -> bool:
    """Check if local model exists and has required files."""
    if not os.path.exists(local_path):
        return False
    
    # Check for essential model files
    required_files = [
        "config.json",
        "pytorch_model.bin",
        "tokenizer.json"
    ]
    
    for file in required_files:
        if not os.path.exists(os.path.join(local_path, file)):
            logger.debug(f"Missing required file: {file} in {local_path}")
            return False
    
    return True

def load_embedding_model(model_path: str = "models/all-mpnet-base-v2") -> Optional[SentenceTransformer]:
    """
    Smart model loading with automatic fallback:
    1. Try local path (for development with submodules)
    2. Try HuggingFace model name (for cloud deployment)
    3. Fallback to alternative models if primary fails
    
    Args:
        model_path: Local path or model name
        
    Returns:
        Loaded SentenceTransformer model or None if all attempts fail
    """
    logger.info(f"Attempting to load embedding model: {model_path}")
    
    # Strategy 1: Try exact path/name as provided
    try:
        model = _try_load_model(model_path)
        if model:
            return model
    except Exception as e:
        logger.warning(f"Failed to load model from {model_path}: {e}")
    
    # Strategy 2: If it's a local path, try the HuggingFace equivalent
    config = get_model_config(model_path)
    if config:
        logger.info(f"Trying HuggingFace fallback: {config['hf_name']}")
        try:
            model = _try_load_model(config["hf_name"])
            if model:
                logger.info(f"Successfully loaded from HuggingFace: {config['hf_name']}")
                return model
        except Exception as e:
            logger.warning(f"HuggingFace fallback failed: {e}")
    
    # Strategy 3: Try all available models as fallbacks
    logger.warning("Trying fallback models...")
    for fallback_config in DEFAULT_MODELS:
        if fallback_config["local_path"] == model_path or fallback_config["hf_name"] == model_path:
            continue  # Skip the one we already tried
            
        logger.info(f"Trying fallback: {fallback_config['name']}")
        
        # Try local first, then HuggingFace
        for path in [fallback_config["local_path"], fallback_config["hf_name"]]:
            try:
                model = _try_load_model(path)
                if model:
                    logger.info(f"Fallback successful: {path}")
                    return model
            except Exception as e:
                logger.debug(f"Fallback {path} failed: {e}")
    
    logger.error("All model loading attempts failed!")
    return None

def _try_load_model(model_path: str) -> Optional[SentenceTransformer]:
    """Try to load a model from given path/name."""
    # For local paths, check if available first
    if model_path.startswith("models/"):
        if not is_local_model_available(model_path):
            logger.debug(f"Local model not available: {model_path}")
            return None
    
    logger.info(f"Loading model: {model_path}")
    model = SentenceTransformer(model_path, device='cpu')
    logger.info(f"Successfully loaded model: {model_path}")
    return model

def get_recommended_model_for_cloud() -> str:
    """Get the recommended model for cloud deployment (smaller, faster)."""
    return "sentence-transformers/all-MiniLM-L6-v2"

def get_recommended_model_for_local() -> str:
    """Get the recommended model for local development (best quality)."""
    return "models/all-mpnet-base-v2"

def validate_model_setup() -> dict:
    """
    Validate the current model setup and provide recommendations.
    
    Returns:
        Dictionary with validation results and recommendations
    """
    results = {
        "local_models_available": [],
        "missing_local_models": [],
        "recommended_cloud_model": get_recommended_model_for_cloud(),
        "recommended_local_model": get_recommended_model_for_local(),
        "deployment_ready": False
    }
    
    # Check local models
    for config in DEFAULT_MODELS:
        if is_local_model_available(config["local_path"]):
            results["local_models_available"].append(config)
        else:
            results["missing_local_models"].append(config)
    
    # Determine if ready for cloud deployment
    # Cloud deployment doesn't need local models, so it's always ready
    results["deployment_ready"] = True
    
    return results