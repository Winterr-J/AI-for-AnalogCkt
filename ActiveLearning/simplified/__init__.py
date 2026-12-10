"""Offline fixed-bank candidate generation and selection; no AL execution."""

from .candidate_bank import CandidateBank, generate_candidate_bank, load_candidate_bank, save_candidate_bank
from .candidate_selector import retrieve_shortlist, select_candidates

__all__ = ["CandidateBank", "generate_candidate_bank", "load_candidate_bank",
           "save_candidate_bank", "retrieve_shortlist", "select_candidates",
           "run_simplified_active_learning"]


def __getattr__(name):
    # M2-only consumers must not import the physical/LLM orchestration stack.
    if name == "run_simplified_active_learning":
        from .orchestrator import run_simplified_active_learning
        return run_simplified_active_learning
    raise AttributeError(name)
