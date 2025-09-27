"""
Rate limit handler for Groq API integration.
Provides graceful handling of rate limits and usage monitoring.
"""

import time
import logging
from typing import Optional, Dict, Any
from functools import wraps

logger = logging.getLogger(__name__)


class RateLimitHandler:
    """Handle Groq API rate limits gracefully."""
    
    def __init__(self):
        self.last_request_time = 0
        self.min_request_interval = 1.0  # Minimum 1 second between requests
        self.retry_attempts = 3
        self.base_retry_delay = 2.0
    
    def wait_if_needed(self):
        """Ensure minimum interval between requests."""
        current_time = time.time()
        time_since_last = current_time - self.last_request_time
        
        if time_since_last < self.min_request_interval:
            sleep_time = self.min_request_interval - time_since_last
            logger.info(f"Rate limiting: waiting {sleep_time:.2f} seconds")
            time.sleep(sleep_time)
        
        self.last_request_time = time.time()
    
    def handle_rate_limit_error(self, error: Exception, attempt: int) -> bool:
        """
        Handle rate limit errors with exponential backoff.
        Returns True if should retry, False otherwise.
        """
        if "429" in str(error) or "rate limit" in str(error).lower():
            if attempt < self.retry_attempts:
                # Exponential backoff
                delay = self.base_retry_delay * (2 ** attempt)
                logger.warning(f"Rate limit hit. Retrying in {delay} seconds (attempt {attempt + 1}/{self.retry_attempts})")
                time.sleep(delay)
                return True
            else:
                logger.error(f"Rate limit exceeded after {self.retry_attempts} attempts")
                return False
        return False
    
    def parse_rate_limit_headers(self, response_headers: Dict[str, Any]) -> Dict[str, Any]:
        """Parse rate limit information from response headers."""
        rate_limit_info = {}
        
        if hasattr(response_headers, 'get'):
            rate_limit_info = {
                'requests_remaining': response_headers.get('x-ratelimit-remaining-requests'),
                'tokens_remaining': response_headers.get('x-ratelimit-remaining-tokens'),
                'requests_reset': response_headers.get('x-ratelimit-reset-requests'),
                'tokens_reset': response_headers.get('x-ratelimit-reset-tokens'),
                'retry_after': response_headers.get('retry-after')
            }
            
            # Log rate limit status
            if rate_limit_info.get('tokens_remaining'):
                tokens_remaining_str = rate_limit_info['tokens_remaining']
                if tokens_remaining_str is not None:
                    tokens_remaining = int(tokens_remaining_str)
                    if tokens_remaining < 1000:  # Warn when getting low
                        logger.warning(f"Token rate limit getting low: {tokens_remaining} remaining")
        
        return rate_limit_info


def with_rate_limiting(rate_handler: Optional[RateLimitHandler] = None):
    """Decorator to add rate limiting to Groq API calls."""
    if rate_handler is None:
        rate_handler = RateLimitHandler()
    
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(rate_handler.retry_attempts):
                try:
                    # Wait if needed to respect rate limits
                    rate_handler.wait_if_needed()
                    
                    # Make the API call
                    result = func(*args, **kwargs)
                    
                    return result
                    
                except Exception as e:
                    # Check if it's a rate limit error and should retry
                    if rate_handler.handle_rate_limit_error(e, attempt):
                        continue
                    else:
                        # Re-raise if not a rate limit error or retries exhausted
                        raise e
            
            # If we get here, all retries failed
            raise Exception("All retry attempts exhausted due to rate limiting")
        
        return wrapper
    return decorator


def get_usage_estimate(text_length: int, response_tokens: int = 300) -> Dict[str, Any]:
    """
    Estimate token usage and cost for a request.
    Rough estimation: ~4 characters per token for English text.
    """
    estimated_input_tokens = text_length // 4
    estimated_output_tokens = response_tokens
    total_tokens = estimated_input_tokens + estimated_output_tokens
    
    # Llama 3.1 8B Instant pricing: $0.05 input, $0.08 output per million tokens
    input_cost = (estimated_input_tokens / 1_000_000) * 0.05
    output_cost = (estimated_output_tokens / 1_000_000) * 0.08
    total_cost = input_cost + output_cost
    
    return {
        'estimated_input_tokens': estimated_input_tokens,
        'estimated_output_tokens': estimated_output_tokens,
        'total_tokens': total_tokens,
        'estimated_cost_usd': total_cost,
        'cost_breakdown': {
            'input_cost': input_cost,
            'output_cost': output_cost
        }
    }


def log_usage_stats(query: str, context_length: int, response_tokens: int):
    """Log usage statistics for monitoring."""
    usage = get_usage_estimate(len(query) + context_length, response_tokens)
    
    logger.info(f"Usage stats: {usage['total_tokens']} tokens, ~${usage['estimated_cost_usd']:.6f}")
    
    # Warn if single request is expensive for demo purposes
    if usage['estimated_cost_usd'] > 0.001:  # > $0.001 per request
        logger.warning(f"High cost request: ${usage['estimated_cost_usd']:.6f}")


# Global rate limit handler instance
rate_limit_handler = RateLimitHandler()