import os
import logging
from datetime import datetime

def setup_logging():
    """Setup logging configuration for PhySimAI"""
    
    # Create logs directory if it doesn't exist
    log_dir = "logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # Get log level from environment
    log_level = os.getenv("LOG_LEVEL", "INFO").upper()
    log_file = os.getenv("LOG_FILE", "./logs/physimai.log")
    
    # Ensure log file directory exists
    log_file_dir = os.path.dirname(log_file)
    if not os.path.exists(log_file_dir):
        os.makedirs(log_file_dir)

    # Configure logging
    logging.basicConfig(
        level=getattr(logging, log_level),
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()  # Also log to console
        ]
    )
    
    logger = logging.getLogger("PhySimAI")
    logger.info("Logging system initialized")
    return logger

def get_logger(name):
    """Get a logger instance"""
    return logging.getLogger(f"PhySimAI.{name}")
