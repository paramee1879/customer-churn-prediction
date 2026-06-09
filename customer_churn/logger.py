"""
logger.py — Logging configuration for Customer Churn Predictor
"""
import logging
import os
from datetime import datetime

LOG_DIR  = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs')
LOG_FILE = os.path.join(LOG_DIR, 'logs.log')

os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s | %(levelname)-8s | %(name)s | %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S',
    handlers=[
        logging.FileHandler(LOG_FILE),
        logging.StreamHandler(),
    ]
)

def get_logger(name: str = 'churn_predictor') -> logging.Logger:
    """Return a named logger."""
    return logging.getLogger(name)


def log_prediction(logger, input_data: dict, result: dict) -> None:
    """Log a prediction event."""
    logger.info(
        f"PREDICTION | model={result.get('model_used')} | "
        f"churn={result.get('prediction')} | "
        f"prob={result.get('churn_prob')}% | "
        f"risk={result.get('risk_level')} | "
        f"contract={input_data.get('Contract')} | "
        f"tenure={input_data.get('tenure')}mo"
    )
