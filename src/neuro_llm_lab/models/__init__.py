"""Model zoo: classical baseline, CNN/CNN-LSTM, and a time-series transformer."""

from neuro_llm_lab.models.baseline import ClassicalBaseline
from neuro_llm_lab.models.cnn import CNN1D
from neuro_llm_lab.models.factory import build_deep_model, count_parameters
from neuro_llm_lab.models.transformer import TimeSeriesTransformer

__all__ = [
    "ClassicalBaseline",
    "CNN1D",
    "TimeSeriesTransformer",
    "build_deep_model",
    "count_parameters",
]
