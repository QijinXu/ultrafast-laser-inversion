"""Task A candidate-set metrics."""

from .task_a import relative_l2, summarize_candidates
from .dispersion import summarize_candidate_set

__all__ = ["relative_l2", "summarize_candidates", "summarize_candidate_set"]
