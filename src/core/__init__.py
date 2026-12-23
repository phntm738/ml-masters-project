"""Core package containing ML-models"""

from .models import check_models
from .predict import model_predict

__all__ = ["check_models", "model_predict"]
