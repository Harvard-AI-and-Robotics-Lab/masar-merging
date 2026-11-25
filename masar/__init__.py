"""MASAR (Margin-Aware Spectral Adaptation): merging LoRA experts from one unlabeled input per task."""

from .method import masar

__all__ = ["masar"]
