import os
import json
import faiss
import numpy as np
from rank_bm25 import BM25Okapi
from typing import List, Dict, Optional, Any
from .text_extraction import extract_text_from_pdf, extract_text_from_docx, extract_text_from_ppt
from .simple_preprocess import chunk_text
from .logging_config import get_logger

logger = get_logger(__name__)


def get_available_subjects(data_folder: str) -> List[str]:
    """
    Dynamically discover subjects by scanning folder names in the data directory.
    """
    subjects = []
    try:
        if not os.path.exists(data_folder):
            logger.warning(f"Data folder '{data_folder}' does not exist")
            os.makedirs(data_folder, exist_ok=True)
            return subjects

        for item in os.listdir(data_folder):
            item_path = os.path.join(data_folder, item)
            if os.path.isdir(item_path):
                has_files = False
                for _, _, files in os.walk(item_path):
                    if files:
                        has_files = True
                        break

                if has_files:
                    subjects.append(item)
                else:
                    logger.info(f"Skipping empty subject folder: {item}")
    except Exception as e:
        logger.error(f"Error discovering subjects: {e}")

    return sorted(subjects)


def extract_document_text(file_path: str) -> str:
    """Extract text from document based on file extension."""
    ext = os.path.splitext(file_path)[1].lower()

    if ext == '.pdf':
        return extract_text_from_pdf(file_path)
    elif ext == '.docx':
        return extract_text_from_docx(file_path)
    elif ext in ['.pptx', '.ppt']:
        return extract_text_from_ppt(file_path)
    else:
        logger.warning(f"Unsupported file type: {ext} in {file_path}")
        return ""


def process_subject_knowledge_base(data_folder: str, indices_folder: str, subject: str, model) -> bool:
    """
    Process all document files for a specific subject and build knowledge base.
    """
    subject_folder = os.path.join(
        data_folder, subject)
    subject_indices_folder = os.path.join(indices_folder, subject)

    os.makedirs(subject_indices_folder, exist_ok=True)

    faiss_index_file = os.path.join(subject_indices_folder, "faiss_index.idx")
    chunks_file = os.path.join(subject_indices_folder, "chunks.json")
    bm25_file = os.path.join(subject_indices_folder, "bm25.json")

    chunks = []
    sources = []

    try:
        for root, _, files in os.walk(subject_folder):
            for file in files:
                file_path = os.path.join(root, file)
                relative_path = os.path.relpath(file_path, subject_folder)

                if file.startswith('.'):
                    continue

                logger.info(f"Processing file: {relative_path}")

                # Extracting text based on file type
                if file.lower().endswith('.pdf'):
                    text = extract_text_from_pdf(file_path)
                elif file.lower().endswith('.docx'):
                    text = extract_text_from_docx(file_path)
                elif file.lower().endswith(('.pptx', '.ppt')):
                    text = extract_text_from_ppt(file_path)
                else:
                    logger.warning(f"Unsupported file format: {file}")
                    continue

                if not text:
                    logger.warning(f"No text extracted from {relative_path}")
                    continue

                text_chunks = chunk_text(text)

                if text_chunks:
                    chunks.extend(text_chunks)
                    sources.extend([relative_path] * len(text_chunks))

        if not chunks:
            logger.warning(f"No content extracted for subject: {subject}")
            return False

        # Adjusting batch size based on GPU memory
        batch_size = 24
        all_embeddings = []
        logger.info(
            f"Encoding {len(chunks)} chunks in batches of {batch_size}...")
        for i in range(0, len(chunks), batch_size):
            batch_chunks = chunks[i:i+batch_size]
            try:
                # Ensure model is on the correct device (redundant if loaded correctly, but safe)
                # device = next(model.parameters()).device
                # batch_embeddings = model.encode(batch_chunks, device=device)
                batch_embeddings = model.encode(batch_chunks)
                all_embeddings.append(batch_embeddings)
                logger.debug(
                    f"Encoded batch {i//batch_size + 1}/{(len(chunks) + batch_size - 1)//batch_size}")
            except Exception as batch_e:
                logger.error(
                    f"Error encoding batch starting at index {i}: {batch_e}")

                raise batch_e

        if not all_embeddings:
            logger.error(
                "No embeddings were generated, possibly due to errors in all batches.")
            return False

        embeddings = np.concatenate(all_embeddings, axis=0)

        embeddings = embeddings.astype('float32')

        # Create FAISS index with proper dimensionality
        dimension = embeddings.shape[1]
        index = faiss.IndexFlatL2(dimension)

        logger.info(f"Adding {len(embeddings)} embeddings to FAISS index.")

        index.add(embeddings) # type: ignore
        logger.info("Embeddings added successfully.")

        faiss.write_index(index, faiss_index_file)

        # Save chunks and metadata
        with open(chunks_file, "w") as f:
            json.dump({
                "chunks": chunks,
                "sources": sources
            }, f)

        # Create and save BM25 index data
        try:
            tokenized_corpus = [chunk.split() for chunk in chunks]
            bm25 = BM25Okapi(tokenized_corpus)
            
            # Save BM25 tokenized corpus for reconstruction
            # BM25 will recompute internal parameters automatically
            bm25_data = {
                "tokenized_corpus": tokenized_corpus,
                "k1": bm25.k1,
                "b": bm25.b
            }
            
            with open(bm25_file, "w") as f:
                json.dump(bm25_data, f)
            
            logger.info(f"BM25 index saved for {subject}")
        except Exception as bm25_error:
            logger.warning(f"Failed to create BM25 index for {subject}: {bm25_error}")
            # Continue without BM25 - system can still work with FAISS only
        
        logger.info(
            f"Successfully created knowledge base for {subject} with {len(chunks)} chunks")
        return True

    except Exception as e:
        logger.error(f"Error building knowledge base for {subject}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return False


def calculate_relevance(chunk: str, query: str, model) -> float:
    """Calculate semantic relevance between chunk and query"""
    try:
        chunk_embedding = model.encode([chunk], convert_to_numpy=True)[0]
        query_embedding = model.encode([query], convert_to_numpy=True)[0]
        similarity = np.dot(chunk_embedding, query_embedding) / (
            np.linalg.norm(chunk_embedding) * np.linalg.norm(query_embedding)
        )
        return float(similarity)
    except Exception:
        return 0.5


def normalize_bm25_scores(scores: List[float]) -> List[float]:
    """Normalize BM25 scores to 0-1 range using min-max normalization"""
    if not scores or all(score == 0 for score in scores):
        return scores
    
    min_score = min(scores)
    max_score = max(scores)
    
    if max_score == min_score:
        return [0.5] * len(scores)
    
    return [(score - min_score) / (max_score - min_score) for score in scores]


def get_answer_for_subject(query: str, subject: str, indices_folder: str, model) -> Optional[List[Dict[str, Any]]]:
    """Get answer for a specific subject, returning structured results."""
    subject_indices_folder = os.path.join(indices_folder, subject)
    faiss_index_file = os.path.join(subject_indices_folder, "faiss_index.idx")
    chunks_file = os.path.join(subject_indices_folder, "chunks.json")
    bm25_file = os.path.join(subject_indices_folder, "bm25.json")

    if not os.path.exists(faiss_index_file) or not os.path.exists(chunks_file):
        logger.error(f"Knowledge base for {subject} not found")
        return None

    try:
        with open(chunks_file, "r") as f:
            data = json.load(f)
            text_chunks = data["chunks"]
            sources = data.get("sources", ["unknown"] * len(text_chunks))

        # FAISS retrieval
        query_embedding = model.encode([query], convert_to_numpy=True)
        index = faiss.read_index(faiss_index_file)

        k_initial = 5
        D, faiss_idx = index.search(query_embedding.astype(
            'float32'), k_initial)

        # BM25 retrieval with proper saved index usage
        faiss_results = [(idx, score) for idx, score in zip(faiss_idx[0].tolist(), D[0].tolist())]
        bm25_results = []
        
        if os.path.exists(bm25_file):
            try:
                with open(bm25_file, "r") as f:
                    bm25_data = json.load(f)
                
                # Reconstruct BM25 from saved data
                tokenized_corpus = bm25_data["tokenized_corpus"]
                bm25 = BM25Okapi(tokenized_corpus)
                
                # BM25 will automatically compute these during initialization
                # No need to manually restore internal state
                
                bm25_scores = bm25.get_scores(query.split())
                
                # Get top BM25 results with scores
                bm25_top_indices = np.argsort(bm25_scores)[-k_initial:][::-1]
                bm25_results = [(idx, bm25_scores[idx]) for idx in bm25_top_indices if bm25_scores[idx] > 0]
                
                logger.debug(f"BM25 retrieved {len(bm25_results)} results")
            except Exception as e:
                logger.warning(f"Failed to use saved BM25 index: {e}, falling back to FAISS only")
        
        # Combine and normalize scores from both retrievers
        all_candidates = {}
        
        # Add FAISS results (convert distance to similarity score)
        for idx, distance in faiss_results:
            if 0 <= idx < len(text_chunks):
                # Convert L2 distance to similarity (lower distance = higher similarity)
                similarity = 1.0 / (1.0 + distance)
                all_candidates[idx] = {"faiss_score": similarity, "bm25_score": 0.0}
        
        # Add BM25 results
        for idx, score in bm25_results:
            if 0 <= idx < len(text_chunks):
                if idx in all_candidates:
                    all_candidates[idx]["bm25_score"] = float(score)
                else:
                    all_candidates[idx] = {"faiss_score": 0.0, "bm25_score": float(score)}
        
        # Convert to list for processing
        all_idx = list(all_candidates.keys())

        # Enhanced re-ranking with weighted fusion
        scored_results_data = []
        
        # Normalize scores for fusion
        if all_candidates:
            faiss_scores = [cand["faiss_score"] for cand in all_candidates.values()]
            bm25_scores = [cand["bm25_score"] for cand in all_candidates.values()]
            
            # Normalize to 0-1 range
            max_faiss = max(faiss_scores) if max(faiss_scores) > 0 else 1.0
            max_bm25 = max(bm25_scores) if max(bm25_scores) > 0 else 1.0
            
            for idx in all_idx:
                if 0 <= idx < len(text_chunks):
                    chunk = text_chunks[idx]
                    source = sources[idx]
                    
                    # Get normalized scores
                    norm_faiss = all_candidates[idx]["faiss_score"] / max_faiss
                    norm_bm25 = all_candidates[idx]["bm25_score"] / max_bm25
                    
                    # Weighted fusion (60% semantic, 40% lexical)
                    fusion_score = 0.6 * norm_faiss + 0.4 * norm_bm25
                    
                    # Final semantic relevance for fine-tuning
                    semantic_relevance = calculate_relevance(chunk, query, model)
                    
                    # Combined final score (70% fusion, 30% semantic relevance)
                    final_score = 0.7 * fusion_score + 0.3 * semantic_relevance
                    
                    scored_results_data.append({
                        "id": f"chunk_{idx}",
                        "text": chunk,
                        "source": source,
                        "score": final_score,
                        "faiss_score": norm_faiss,
                        "bm25_score": norm_bm25,
                        "semantic_score": semantic_relevance
                    })

        # Sorting by relevance score
        scored_results_data.sort(key=lambda x: x["score"], reverse=True)

        final_results = scored_results_data[:5]

        return final_results if final_results else None

    except Exception as e:
        logger.error(f"Error retrieving answer for {subject}: {e}")
        import traceback
        logger.error(traceback.format_exc())
        return None
