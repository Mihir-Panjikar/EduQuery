from typing import List, Dict, Optional, Any
import os
import traceback
import importlib.util
from .logging_config import get_logger

logger = get_logger(__name__)

# Check if groq is installed
groq_installed = importlib.util.find_spec("groq") is not None
if not groq_installed:
    logger.error("Groq package not installed. Install with: pip install groq")
    raise ImportError("Groq package is required for this version")
else:
    from groq import Groq

def get_groq_config():
    """Get Groq configuration from Streamlit secrets or environment variables."""
    try:
        # Try to import streamlit for secrets access (will only work in Streamlit context)
        import streamlit as st
        try:
            api_key = st.secrets["general"]["GROQ_API_KEY"]
            model = st.secrets["general"].get("GROQ_MODEL", "llama-3.1-8b-instant")
            max_tokens = int(st.secrets["general"].get("GROQ_MAX_TOKENS", "300"))
            temperature = float(st.secrets["general"].get("GROQ_TEMPERATURE", "0.1"))
            return api_key, model, max_tokens, temperature
        except (KeyError, FileNotFoundError):
            # Fall back to environment variables
            pass
    except ImportError:
        # Not in Streamlit context, use environment variables
        pass
    
    # Default to environment variables with rate-limit optimized settings
    api_key = os.getenv("GROQ_API_KEY")
    model = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")
    max_tokens = int(os.getenv("GROQ_MAX_TOKENS", "300"))
    temperature = float(os.getenv("GROQ_TEMPERATURE", "0.1"))
    return api_key, model, max_tokens, temperature


def get_fallback_models():
    """Get list of fallback models in order of preference (cost-optimized)."""
    return [
        {
            "name": "llama-3.1-8b-instant",
            "description": "Primary: Fastest and cheapest",
            "max_tokens": 300,
            "cost_per_1m_input": 0.05,
            "cost_per_1m_output": 0.08
        },
        {
            "name": "gemma2-9b-it", 
            "description": "Fallback 1: Good balance of cost and performance",
            "max_tokens": 300,
            "cost_per_1m_input": 0.20,
            "cost_per_1m_output": 0.20
        },
        {
            "name": "mixtral-8x7b-32768",
            "description": "Fallback 2: Larger context, higher cost",
            "max_tokens": 300,
            "cost_per_1m_input": 0.24,
            "cost_per_1m_output": 0.24
        }
    ]

# Groq configuration
GROQ_API_KEY, GROQ_MODEL, GROQ_MAX_TOKENS, GROQ_TEMPERATURE = get_groq_config()
FALLBACK_MODELS = get_fallback_models()


def synthesize_answer_with_llm(query: str, retrieved_chunks: List[Dict[str, Any]], model_name: str = "groq") -> Optional[str]:
    """
    Generates a synthesized answer using Groq LLM based on retrieved context.

    Args:
        query: The original user query.
        retrieved_chunks: A list of dictionaries, each containing 'text' and 'source'.
        model_name: Identifier for the model (kept for backward compatibility, always uses Groq).

    Returns:
        A synthesized answer string, or a specific error message string, or None if no context.
    """

    if not retrieved_chunks:
        logger.warning("No chunks provided for synthesis.")
        return None  # Return None if no chunks, let the caller handle it

    # Use Groq for synthesis
    return _synthesize_with_groq(query, retrieved_chunks)


def _prepare_context(retrieved_chunks: List[Dict[str, Any]], max_chars: int = 8000) -> tuple[str, Dict[str, str]]:
    """
    Prepare context from retrieved chunks for LLM synthesis.
    
    Args:
        retrieved_chunks: List of chunks with text and source information
        max_chars: Maximum characters for context
        
    Returns:
        Tuple of (context_string, source_mapping)
    """
    context_parts = []
    source_mapping = {}
    
    for i, chunk_data in enumerate(retrieved_chunks):
        source_id = f"Source [{i+1}]"
        chunk_text = chunk_data.get('text', '')
        # Limit chunk length for context window
        context_parts.append(f"{source_id}:\n{chunk_text[:1500]}")
        source_mapping[source_id] = chunk_data.get('source', 'Unknown')

    context_string = "\n\n".join(context_parts)

    # Adjust overall context limit if necessary
    if len(context_string) > max_chars:
        context_string = context_string[:max_chars] + "\n... [Context Truncated]"
        logger.warning(f"Context string truncated to {max_chars} characters.")
    
    return context_string, source_mapping


def _create_synthesis_prompt(query: str, context_string: str) -> str:
    """
    Create the synthesis prompt for LLM.
    
    Args:
        query: User query
        context_string: Prepared context
        
    Returns:
        Formatted prompt string
    """
    return f'''You are an AI assistant for the EduQuery college chatbot. Your primary goal is to provide a comprehensive and detailed answer to the user's query based *only* on the provided context paragraphs (labeled Source [1], Source [2], etc.). Do not use any external knowledge or information you might have.

User Query: "{query}"

Context:
---
{context_string}
---

Instructions:
1.  Carefully analyze the User Query and the provided Context paragraphs.
2.  Synthesize a thorough and elaborate answer to the query using *only* information explicitly stated in the Context. Explain the concepts clearly and provide as much relevant detail as found in the sources.
3.  If the context contains the answer, formulate it clearly and comprehensively. Cite the source(s) using the format (Source [N]) where the information was found. Combine information from multiple sources if needed, citing all relevant ones, and ensure the synthesized answer flows logically.
4.  If the context *does not* contain sufficient information relevant to the query to provide a detailed answer, respond with: "The provided context does not contain specific information to answer this query in detail." Do not attempt to guess or infer an answer.
5.  Structure the answer logically. Use bullet points or numbered lists if it helps clarity for complex information or steps.
6.  If the context is too long or complex, summarize the key points before synthesizing the answer.
7.  Do not include any disclaimers or unnecessary information in your response.
8.  Provide the answer using the sentences and phrases from the context. Do not use your own words or paraphrase.
Answer:
'''


def _make_groq_request_with_fallback(client, prompt):
    """
    Make Groq API request with fallback models if primary fails.
    
    Args:
        client: Groq client instance
        prompt: The prompt to send
        
    Returns:
        API response object
        
    Raises:
        Exception: If all models fail
    """
    # Start with configured primary model
    models_to_try = [GROQ_MODEL] + [model["name"] for model in FALLBACK_MODELS if model["name"] != GROQ_MODEL]
    
    last_error = None
    
    for i, model_name in enumerate(models_to_try):
        try:
            logger.info(f"Attempting request with model: {model_name} (attempt {i+1}/{len(models_to_try)})")
            
            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": prompt}
                ],
                temperature=GROQ_TEMPERATURE,
                max_tokens=GROQ_MAX_TOKENS,
                top_p=0.9
            )
            
            logger.info(f"✅ Success with model: {model_name}")
            return response
            
        except Exception as e:
            last_error = e
            error_str = str(e).lower()
            
            # Check if it's a model-specific error that warrants trying fallback
            if any(keyword in error_str for keyword in [
                "model", "decommissioned", "not found", "unavailable", 
                "invalid", "unsupported", "deprecated"
            ]):
                logger.warning(f"❌ Model {model_name} failed: {e}")
                if i < len(models_to_try) - 1:  # Not the last model
                    logger.info("🔄 Trying fallback model...")
                    continue
            else:
                # Rate limit or other non-model error, don't try fallbacks
                logger.error(f"Non-model error with {model_name}: {e}")
                raise e
    
    # If we get here, all models failed
    logger.error(f"All models failed. Last error: {last_error}")
    raise Exception(f"All Groq models failed. Last error: {last_error}")


def _synthesize_with_groq(query: str, retrieved_chunks: List[Dict[str, Any]]) -> Optional[str]:
    """
    Generate answer using Groq LLM with retrieved context and fallback models.
    
    Args:
        query: User question
        retrieved_chunks: List of relevant document chunks
        
    Returns:
        Generated answer or error message
    """
    # Check if groq is available
    if not groq_installed:
        error_msg = "Error: Groq package not installed. Install with: pip install groq"
        logger.error(error_msg)
        return error_msg
    
    # Check if API key is provided
    if not GROQ_API_KEY:
        error_msg = "Error: GROQ_API_KEY environment variable not set"
        logger.error(error_msg)
        return error_msg

    try:
        # Prepare context from retrieved chunks
        context_string, source_mapping = _prepare_context(retrieved_chunks)
        
        # Create synthesis prompt
        prompt = _create_synthesis_prompt(query, context_string)
        
        # Initialize Groq client
        client = Groq(api_key=GROQ_API_KEY)
        
        # Make request with fallback models
        response = _make_groq_request_with_fallback(client, prompt)
        
        # Extract and return the generated text
        if response and response.choices and len(response.choices) > 0:
            content = response.choices[0].message.content
            if content:
                answer = content.strip()
                logger.info("Answer synthesis completed successfully")
                return answer
            else:
                logger.error("Empty content in response from Groq API")
                return "Error: Empty content in response from Groq API"
        else:
            logger.error("No valid response choices from Groq API")
            return "Error: No valid response from Groq API"
            
    except Exception as e:
        error_msg = f"Error during synthesis: {str(e)}"
        logger.error(f"Synthesis failed: {e}")
        logger.error(f"Traceback: {traceback.format_exc()}")
        return error_msg


