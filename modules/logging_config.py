"""
BetterStack Logtail logging configuration for EduQuery.
This module sets up centralized logging to BetterStack for better log management and monitoring.
"""

import logging
import os
import sys
from typing import Optional
from .custom_betterstack_handler import CustomBetterStackHandler


def get_logging_token() -> Optional[str]:
    """Get BetterStack logging token from environment variables or Streamlit secrets."""
    try:
        # Try Streamlit secrets first (for cloud deployment)
        import streamlit as st
        try:
            return st.secrets["general"]["LOGGING_SOURCE_TOKEN"]
        except (KeyError, FileNotFoundError):
            pass
    except ImportError:
        # Not in Streamlit context
        pass
    
    # Fall back to environment variables
    return os.getenv("LOGGING_SOURCE_TOKEN")


def get_logging_endpoint() -> str:
    """Get BetterStack logging endpoint from environment variables or use default."""
    try:
        # Try Streamlit secrets first
        import streamlit as st
        try:
            return st.secrets["general"].get("LOGGING_ENDPOINT", "https://s1532510.eu-nbg-2.betterstackdata.com")
        except (KeyError, FileNotFoundError):
            pass
    except ImportError:
        pass
    
    # Fall back to environment variables, with regional endpoint as default
    return os.getenv("LOGGING_ENDPOINT", "https://s1532510.eu-nbg-2.betterstackdata.com")


def setup_logging(app_name: str = "eduquery", log_level: int = logging.INFO) -> logging.Logger:
    """
    Set up centralized logging with BetterStack Logtail integration.
    
    Args:
        app_name: Name of the application/component
        log_level: Logging level (default: INFO)
        
    Returns:
        Configured logger instance
    """
    # Get or create logger
    logger = logging.getLogger(app_name)
    
    # Avoid duplicate handlers if already configured
    if logger.handlers:
        return logger
    
    logger.setLevel(log_level)
    
    # Prevent propagation to root logger to avoid duplicate logs
    logger.propagate = False
    
    # Create formatter for console output
    console_formatter = logging.Formatter(
        fmt='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Always add console handler for local development
    console_handler = logging.StreamHandler(sys.stderr)
    console_handler.setLevel(log_level)
    console_handler.setFormatter(console_formatter)
    logger.addHandler(console_handler)
    
    # Add BetterStack handler if token is available
    logging_token = get_logging_token()
    if logging_token:
        try:
            # Create BetterStack handler with correct endpoint
            logging_endpoint = get_logging_endpoint()
            logtail_handler = CustomBetterStackHandler(
                source_token=logging_token,
                endpoint=logging_endpoint
            )
            
            logtail_handler.setLevel(log_level)
            
            # BetterStack handles its own formatting, but we can add basic formatting
            # for consistency across handlers
            logtail_formatter = logging.Formatter(
                fmt='%(name)s - %(levelname)s - %(message)s'
            )
            logtail_handler.setFormatter(logtail_formatter)
            
            logger.addHandler(logtail_handler)
            
            # Log success message (will appear in both console and BetterStack)
            logger.info("✅ BetterStack Logtail logging initialized successfully")
            
        except Exception as e:
            # Only log to console if BetterStack fails
            console_error_msg = f"❌ Failed to initialize BetterStack Logtail: {e}"
            logger.error(console_error_msg, exc_info=True)
    else:
        logger.warning("⚠️ LOGGING_SOURCE_TOKEN not found. BetterStack logging disabled.")
    
    return logger


def get_logger(name: str) -> logging.Logger:
    """
    Get a logger instance with BetterStack integration.
    
    Args:
        name: Logger name (usually __name__)
        
    Returns:
        Configured logger instance
    """
    # Use the module name or create a child logger
    if name == "__main__":
        return setup_logging("eduquery-main")
    elif name.startswith("modules."):
        component = name.replace("modules.", "")
        return setup_logging(f"eduquery-{component}")
    else:
        return setup_logging(f"eduquery-{name}")


# Initialize root logger for the application
def create_simple_logger(logger_name: str = "my_app") -> logging.Logger:
    """
    Create a simple logger following BetterStack best practices (similar to your sample).
    
    Args:
        logger_name: Name for the logger
    
    Returns:
        Configured logger with console + BetterStack handlers
    """
    # Get BetterStack source token
    source_token = get_logging_token()
    
    # Create logger
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    
    # Clear existing handlers to avoid duplicates
    if logger.handlers:
        logger.handlers.clear()
    
    # Prevent propagation to avoid duplicate logs
    logger.propagate = False
    
    # Add BetterStack (Logtail) handler if token available
    if source_token:
        try:
            # Use custom handler that works reliably
            endpoint = get_logging_endpoint()
            logtail_handler = CustomBetterStackHandler(
                source_token=source_token,
                endpoint=endpoint
            )
            logtail_handler.setLevel(logging.INFO)
            logger.addHandler(logtail_handler)
        except Exception as e:
            print(f"Failed to add BetterStack handler: {e}")
    
    # Optional: also log to console
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    logger.addHandler(console_handler)
    
    return logger


def init_app_logging():
    """Initialize application-wide logging configuration."""
    # Disable existing basicConfig to avoid conflicts
    root_logger = logging.getLogger()
    
    # Clear any existing handlers from root logger
    for handler in root_logger.handlers[:]:
        root_logger.removeHandler(handler)
    
    # Set up main application logger
    app_logger = setup_logging("eduquery-app", logging.INFO)
    
    # Log application startup
    app_logger.info("🚀 EduQuery application logging initialized")
    
    return app_logger