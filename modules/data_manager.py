"""
Data management module for EduQuery admin panel.
Handles file upload, deletion, and organization of subject data.
"""

import streamlit as st
import os
import shutil
from datetime import datetime
from typing import List, Dict, Any, Optional
from .logging_config import get_logger

logger = get_logger(__name__)


def get_data_folder() -> str:
    """Get the data folder path from configuration."""
    try:
        # Try Streamlit secrets first
        return st.secrets["general"]["DATA_FOLDER"]
    except (KeyError, FileNotFoundError):
        # Fall back to environment variable
        return os.getenv("DATA_FOLDER", "./data")


def get_available_subjects(data_folder: str) -> List[str]:
    """Get list of available subjects from data folder."""
    subjects = []
    try:
        if os.path.exists(data_folder):
            for item in os.listdir(data_folder):
                item_path = os.path.join(data_folder, item)
                if os.path.isdir(item_path):
                    subjects.append(item)
        return sorted(subjects)
    except Exception as e:
        logger.error(f"Error getting subjects: {e}")
        return []


def get_subject_files(data_folder: str, subject: str) -> List[Dict[str, Any]]:
    """Get list of files in a subject folder with metadata."""
    files = []
    subject_path = os.path.join(data_folder, subject)
    
    if not os.path.exists(subject_path):
        return files
    
    try:
        for root, dirs, filenames in os.walk(subject_path):
            for filename in filenames:
                if filename.startswith('.'):
                    continue
                    
                file_path = os.path.join(root, filename)
                relative_path = os.path.relpath(file_path, subject_path)
                
                # Get file info
                stat = os.stat(file_path)
                file_size = stat.st_size
                
                # Format file size
                if file_size < 1024:
                    size_str = f"{file_size} B"
                elif file_size < 1024 * 1024:
                    size_str = f"{file_size / 1024:.1f} KB"
                else:
                    size_str = f"{file_size / (1024 * 1024):.1f} MB"
                
                files.append({
                    "name": filename,
                    "path": relative_path,
                    "full_path": file_path,
                    "size": file_size,
                    "size_str": size_str,
                    "extension": os.path.splitext(filename)[1].lower()
                })
        
        return sorted(files, key=lambda x: x["name"].lower())
    
    except Exception as e:
        logger.error(f"Error getting files for subject {subject}: {e}")
        return []


def create_subject_folder(data_folder: str, subject_name: str) -> bool:
    """Create a new subject folder."""
    try:
        subject_path = os.path.join(data_folder, subject_name)
        os.makedirs(subject_path, exist_ok=True)
        logger.info(f"Created subject folder: {subject_name}")
        return True
    except Exception as e:
        logger.error(f"Error creating subject folder {subject_name}: {e}")
        return False


def delete_file(file_path: str, subject: Optional[str] = None) -> bool:
    """Delete a file safely and track the change."""
    try:
        if os.path.exists(file_path):
            os.remove(file_path)
            logger.info(f"Deleted file: {file_path}")
            
            # Track the change if subject is provided
            if subject:
                track_subject_change(subject)
            else:
                # Try to extract subject from file path
                data_folder = get_data_folder()
                if data_folder in file_path:
                    rel_path = os.path.relpath(file_path, data_folder)
                    subject_name = rel_path.split(os.sep)[0]
                    track_subject_change(subject_name)
            
            return True
        return False
    except Exception as e:
        logger.error(f"Error deleting file {file_path}: {e}")
        return False


def delete_subject_folder(data_folder: str, subject_name: str) -> bool:
    """Delete an entire subject folder and its contents, including indices."""
    try:
        subject_path = os.path.join(data_folder, subject_name)
        if os.path.exists(subject_path):
            shutil.rmtree(subject_path)
            logger.info(f"Deleted subject folder: {subject_name}")
            
            # Also delete the corresponding indices
            delete_subject_indices(subject_name)
            
            # Remove from pending changes since subject no longer exists
            if "pending_changes" in st.session_state and subject_name in st.session_state.pending_changes:
                st.session_state.pending_changes.remove(subject_name)
            
            return True
        return False
    except Exception as e:
        logger.error(f"Error deleting subject folder {subject_name}: {e}")
        return False


def save_uploaded_file(uploaded_file, data_folder: str, subject: str) -> bool:
    """Save an uploaded file to the subject folder and track the change."""
    try:
        subject_path = os.path.join(data_folder, subject)
        os.makedirs(subject_path, exist_ok=True)
        
        file_path = os.path.join(subject_path, uploaded_file.name)
        
        # Check if file already exists
        if os.path.exists(file_path):
            return False  # File already exists
        
        # Save the file
        with open(file_path, "wb") as f:
            f.write(uploaded_file.read())
        
        logger.info(f"Saved uploaded file: {file_path}")
        
        # Track the change for index rebuilding
        track_subject_change(subject)
        
        return True
        
    except Exception as e:
        logger.error(f"Error saving uploaded file: {e}")
        return False


def get_supported_file_types() -> List[str]:
    """Get list of supported file types."""
    return [".pdf", ".docx", ".pptx", ".ppt"]


def is_supported_file(filename: str) -> bool:
    """Check if file type is supported."""
    ext = os.path.splitext(filename)[1].lower()
    return ext in get_supported_file_types()


def get_storage_stats(data_folder: str) -> Dict[str, Any]:
    """Get storage statistics for the data folder."""
    try:
        total_size = 0
        file_count = 0
        subject_count = 0
        
        if os.path.exists(data_folder):
            subjects = get_available_subjects(data_folder)
            subject_count = len(subjects)
            
            for subject in subjects:
                files = get_subject_files(data_folder, subject)
                file_count += len(files)
                total_size += sum(f["size"] for f in files)
        
        # Format total size
        if total_size < 1024:
            size_str = f"{total_size} B"
        elif total_size < 1024 * 1024:
            size_str = f"{total_size / 1024:.1f} KB"
        elif total_size < 1024 * 1024 * 1024:
            size_str = f"{total_size / (1024 * 1024):.1f} MB"
        else:
            size_str = f"{total_size / (1024 * 1024 * 1024):.1f} GB"
        
        return {
            "total_size": total_size,
            "size_str": size_str,
            "file_count": file_count,
            "subject_count": subject_count
        }
        
    except Exception as e:
        logger.error(f"Error getting storage stats: {e}")
        return {
            "total_size": 0,
            "size_str": "0 B",
            "file_count": 0,
            "subject_count": 0
        }


# === Change Tracking and Index Management ===

def initialize_change_tracking():
    """Initialize change tracking in session state."""
    if "pending_changes" not in st.session_state:
        st.session_state.pending_changes = set()
    if "last_index_update" not in st.session_state:
        st.session_state.last_index_update = {}


def track_subject_change(subject: str):
    """Track that a subject has pending changes."""
    initialize_change_tracking()
    st.session_state.pending_changes.add(subject)
    logger.info(f"Tracked change for subject: {subject}")


def get_pending_changes():
    """Get set of subjects with pending changes."""
    initialize_change_tracking()
    return st.session_state.pending_changes.copy()


def clear_pending_changes():
    """Clear all pending changes."""
    initialize_change_tracking()
    st.session_state.pending_changes.clear()


def get_indices_folder() -> str:
    """Get the indices folder path from configuration."""
    try:
        # Try Streamlit secrets first
        return st.secrets["general"]["INDICES_FOLDER"]
    except (KeyError, FileNotFoundError):
        # Fall back to environment variable
        return os.getenv("INDICES_FOLDER", "./indices")


def delete_subject_indices(subject: str) -> bool:
    """Delete all index files for a subject."""
    try:
        indices_folder = get_indices_folder()
        subject_indices_path = os.path.join(indices_folder, subject)
        
        if os.path.exists(subject_indices_path):
            shutil.rmtree(subject_indices_path)
            logger.info(f"Deleted indices for subject: {subject}")
            return True
        else:
            logger.info(f"No indices found for subject: {subject}")
            return True
    except Exception as e:
        logger.error(f"Error deleting indices for {subject}: {e}")
        return False


def rebuild_subject_index(subject: str, data_folder: str, indices_folder: str, model_path: str) -> bool:
    """Rebuild the index for a specific subject."""
    try:
        # Import here to avoid circular imports
        from modules.application import EduQueryCore
        
        logger.info(f"Rebuilding index for subject: {subject}")
        
        # First delete old indices
        if not delete_subject_indices(subject):
            logger.error(f"Failed to delete old indices for {subject}")
            return False
        
        # Create new index
        core = EduQueryCore(model_path, data_folder, indices_folder)
        if not core.load_model():
            logger.error(f"Failed to load model for rebuilding {subject} index")
            return False
        
        success = core.initialize_subject(subject)
        core.unload_model()
        
        if success:
            # Update last index update timestamp
            if "last_index_update" not in st.session_state:
                st.session_state.last_index_update = {}
            st.session_state.last_index_update[subject] = datetime.now().isoformat()
            logger.info(f"Successfully rebuilt index for {subject}")
        else:
            logger.error(f"Failed to rebuild index for {subject}")
        
        return success
        
    except Exception as e:
        logger.error(f"Error rebuilding index for {subject}: {e}")
        return False


def check_index_status(subject: str) -> Dict[str, Any]:
    """Check if subject index exists and get status information."""
    try:
        indices_folder = get_indices_folder()
        subject_indices_path = os.path.join(indices_folder, subject)
        
        faiss_index = os.path.join(subject_indices_path, "faiss_index.idx")
        chunks_file = os.path.join(subject_indices_path, "chunks.json")
        bm25_file = os.path.join(subject_indices_path, "bm25.json")
        
        status = {
            "exists": os.path.exists(faiss_index) and os.path.exists(chunks_file),
            "has_faiss": os.path.exists(faiss_index),
            "has_chunks": os.path.exists(chunks_file), 
            "has_bm25": os.path.exists(bm25_file),
            "last_updated": None,
            "needs_rebuild": subject in get_pending_changes()
        }
        
        # Get last modification time of index files
        if status["has_faiss"]:
            faiss_mtime = os.path.getmtime(faiss_index)
            status["last_updated"] = datetime.fromtimestamp(faiss_mtime).isoformat()
        
        return status
        
    except Exception as e:
        logger.error(f"Error checking index status for {subject}: {e}")
        return {"exists": False, "error": str(e), "needs_rebuild": False}


def get_model_path() -> str:
    """Get the model path from configuration."""
    try:
        # Try Streamlit secrets first
        return st.secrets["general"]["MODEL_PATH"]
    except (KeyError, FileNotFoundError):
        # Fall back to environment variable
        return os.getenv("MODEL_PATH", "models/all-mpnet-base-v2")