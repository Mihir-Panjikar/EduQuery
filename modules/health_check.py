"""
Health check and system status utilities for EduQuery.
Useful for monitoring deployment status and system health.
"""

import os
import logging
from datetime import datetime
from typing import Dict, Any
from modules.subject_processor import get_available_subjects

logger = logging.getLogger(__name__)


def get_system_status() -> Dict[str, Any]:
    """
    Get comprehensive system status including configuration, 
    available subjects, and health checks.
    """
    try:
        # Get configuration
        data_folder = os.getenv("DATA_FOLDER", "./data")
        indices_folder = os.getenv("INDICES_FOLDER", "./indices")
        model_path = os.getenv("MODEL_PATH", "models/all-mpnet-base-v2")
        
        # Check if folders exist
        data_exists = os.path.exists(data_folder)
        indices_exists = os.path.exists(indices_folder)
        
        # Get available subjects
        available_subjects = []
        if data_exists:
            available_subjects = get_available_subjects(data_folder)
        
        # Check initialized subjects
        initialized_subjects = []
        if indices_exists:
            for subject in available_subjects:
                subject_indices_folder = os.path.join(indices_folder, subject)
                faiss_file = os.path.join(subject_indices_folder, "faiss_index.idx")
                chunks_file = os.path.join(subject_indices_folder, "chunks.json")
                
                if os.path.exists(faiss_file) and os.path.exists(chunks_file):
                    initialized_subjects.append(subject)
        
        # Check Groq configuration
        groq_configured = bool(os.getenv("GROQ_API_KEY"))
        
        status = {
            "status": "healthy" if data_exists and groq_configured else "warning",
            "timestamp": datetime.now().isoformat(),
            "configuration": {
                "data_folder": data_folder,
                "indices_folder": indices_folder,
                "model_path": model_path,
                "data_folder_exists": data_exists,
                "indices_folder_exists": indices_exists,
                "groq_configured": groq_configured
            },
            "subjects": {
                "available": available_subjects,
                "initialized": initialized_subjects,
                "total_available": len(available_subjects),
                "total_initialized": len(initialized_subjects)
            }
        }
        
        return status
        
    except Exception as e:
        logger.error(f"Error getting system status: {e}")
        return {
            "status": "error",
            "error": str(e),
            "timestamp": datetime.now().isoformat()
        }


def check_deployment_readiness() -> Dict[str, Any]:
    """
    Check if the system is ready for deployment.
    Returns readiness status and any issues found.
    """
    issues = []
    warnings = []
    
    # Check essential environment variables
    if not os.getenv("GROQ_API_KEY"):
        issues.append("GROQ_API_KEY not configured")
    
    # Check data folder
    data_folder = os.getenv("DATA_FOLDER", "./data")
    if not os.path.exists(data_folder):
        issues.append(f"Data folder not found: {data_folder}")
    else:
        subjects = get_available_subjects(data_folder)
        if not subjects:
            warnings.append("No subjects found in data folder")
    
    # Check required files
    required_files = ["app.py", "requirements.txt"]
    for file in required_files:
        if not os.path.exists(file):
            issues.append(f"Required file missing: {file}")
    
    # Determine readiness
    is_ready = len(issues) == 0
    status = "ready" if is_ready else "not_ready"
    
    return {
        "ready": is_ready,
        "status": status,
        "issues": issues,
        "warnings": warnings,
        "checks_passed": len(issues) == 0 and len(warnings) == 0
    }