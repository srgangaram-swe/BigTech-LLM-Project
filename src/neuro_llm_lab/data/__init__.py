"""Data layer: synthetic generation, IO, preprocessing, windowing, datasets."""

from neuro_llm_lab.data.synthetic import RawDataset, generate_dataset
from neuro_llm_lab.data.windowing import WindowedDataset, window_dataset

__all__ = [
    "RawDataset",
    "generate_dataset",
    "WindowedDataset",
    "window_dataset",
]
