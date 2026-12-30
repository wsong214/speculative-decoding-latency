"""Count draft proposals and accepted tokens during Hugging Face assisted generation.

Transformers does not return acceptance counts from generate(). This tracker
wraps the candidate generator used by assisted decoding and records, for each
verify round, how many tokens the draft proposed and how many the target kept.
"""

from __future__ import annotations

from contextlib import contextmanager

from transformers.generation.candidate_generator import (
    AssistedCandidateGenerator,
    AssistedCandidateGeneratorDifferentTokenizers,
)


class AcceptanceTracker:
    def __init__(self) -> None:
        self.proposed = 0
        self.accepted = 0
        self.rounds = 0

    @property
    def acceptance_rate(self) -> float | None:
        if self.proposed <= 0:
            return None
        return self.accepted / self.proposed


def _patch_class(cls, tracker: AcceptanceTracker, originals: list) -> None:
    orig_get = cls.get_candidates
    orig_update = cls.update_candidate_strategy
    originals.append((cls, orig_get, orig_update))

    def get_candidates(self, input_ids, **kwargs):
        candidate_ids, candidate_logits = orig_get(self, input_ids, **kwargs)
        proposed = int(candidate_ids.shape[-1] - input_ids.shape[-1])
        if proposed > 0:
            tracker.proposed += proposed
            tracker.rounds += 1
        return candidate_ids, candidate_logits

    def update_candidate_strategy(self, input_ids, scores, num_matches):
        tracker.accepted += int(num_matches)
        return orig_update(self, input_ids, scores, num_matches)

    cls.get_candidates = get_candidates
    cls.update_candidate_strategy = update_candidate_strategy


@contextmanager
def track_acceptance():
    tracker = AcceptanceTracker()
    originals: list = []
    _patch_class(AssistedCandidateGenerator, tracker, originals)
    _patch_class(AssistedCandidateGeneratorDifferentTokenizers, tracker, originals)
    try:
        yield tracker
    finally:
        for cls, orig_get, orig_update in originals:
            cls.get_candidates = orig_get
            cls.update_candidate_strategy = orig_update
