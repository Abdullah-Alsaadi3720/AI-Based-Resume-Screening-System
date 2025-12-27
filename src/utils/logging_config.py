"""Structured logging configuration for the resume screening system.

Provides consistent logging across all modules with file and console output.
"""
from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logging(
    log_level: str = "INFO",
    log_file: Optional[str] = None,
    module_name: str = __name__
) -> logging.Logger:
    """Set up logging for a module.
    
    Args:
        log_level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional file path to write logs
        module_name: Name of the module being logged
        
    Returns:
        Configured logger instance
    """
    logger = logging.getLogger(module_name)
    
    # Avoid duplicate handlers
    if logger.handlers:
        return logger
    
    # Set log level
    log_level_int = getattr(logging, log_level.upper(), logging.INFO)
    logger.setLevel(log_level_int)
    
    # Format string for logs
    log_format = (
        "[%(asctime)s] %(name)s - %(levelname)s - %(funcName)s:%(lineno)d - %(message)s"
    )
    formatter = logging.Formatter(log_format, datefmt="%Y-%m-%d %H:%M:%S")
    
    # Console handler (always enabled)
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(log_level_int)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler (optional)
    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        
        file_handler = logging.FileHandler(log_path)
        file_handler.setLevel(log_level_int)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def get_logger(module_name: str) -> logging.Logger:
    """Get logger for a specific module.
    
    Args:
        module_name: Usually __name__ of the calling module
        
    Returns:
        Logger instance
    """
    return logging.getLogger(module_name)


# Example usage in modules:
# from src.utils.logging_config import setup_logging
# logger = setup_logging(__name__)
# logger.info("Pipeline started")
