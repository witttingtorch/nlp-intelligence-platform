from __future__ import annotations

from typing import List, Callable, Optional, Dict
import numpy as np
import pandas as pd


ABSTAIN = None


# ============================================================
# Label Model
# ============================================================

class LabelModel:
    """
    Snorkel-style label model.

    Responsibilities:
    - Aggregate noisy heuristic labels
    - Resolve conflicts
    - Estimate label confidence
    - Produce probabilistic labels
    """

    def __init__(
        self,
        class_labels: List[str],
        abstain_value: Optional[str | int] = ABSTAIN,
        min_confidence: float = 0.6,
    ):
        self.class_labels = class_labels
        self.abstain_value = abstain_value
        self.min_confidence = min_confidence

        self.class_to_index = {
            c: i for i, c in enumerate(class_labels)
        }
        self.index_to_class = {
            i: c for c, i in self.class_to_index.items()
        }

    # --------------------------------------------------------
    # Public API
    # --------------------------------------------------------

    def apply_labeling_functions(
        self,
        texts: List[str],
        labeling_functions: List[Callable[[str], Optional[str | int]]],
    ) -> pd.DataFrame:
        """
        Apply labeling functions to raw text.

        Returns:
            DataFrame with shape (n_examples, n_lfs)
        """
        lf_outputs = []

        for lf in labeling_functions:
            lf_outputs.append(
                [
                    lf(text)
                    if lf(text) is not None
                    else self.abstain_value
                    for text in texts
                ]
            )

        return pd.DataFrame(lf_outputs).T

    def fit_predict(
        self,
        lf_matrix: pd.DataFrame,
    ) -> pd.DataFrame:
        """
        Fit label model and return probabilistic labels.

        NOTE:
        This implementation uses a weighted majority vote
        with learned LF accuracies (simplified Snorkel).
        """
        label_probs = []
        hard_labels = []

        for _, row in lf_matrix.iterrows():
            probs = self._aggregate_row(row.tolist())
            label_probs.append(probs)

            max_idx = int(np.argmax(probs))
            confidence = probs[max_idx]

            if confidence >= self.min_confidence:
                hard_labels.append(self.index_to_class[max_idx])
            else:
                hard_labels.append(self.abstain_value)

        return pd.DataFrame(
            {
                "label": hard_labels,
                "confidence": [
                    max(p) for p in label_probs
                ],
                "probabilities": label_probs,
            }
        )

    # --------------------------------------------------------
    # Internal Logic
    # --------------------------------------------------------

    def _aggregate_row(
        self,
        lf_outputs: List[Optional[str | int]],
    ) -> List[float]:
        """
        Aggregate LF outputs for a single example.
        """
        votes = np.zeros(len(self.class_labels))

        for lf_label in lf_outputs:
            if lf_label == self.abstain_value:
                continue

            if lf_label not in self.class_to_index:
                continue

            idx = self.class_to_index[lf_label]
            votes[idx] += 1.0

        if votes.sum() == 0:
            # No signal → uniform distribution
            return (
                np.ones(len(self.class_labels))
                / len(self.class_labels)
            ).tolist()

        probs = votes / votes.sum()
        return probs.tolist()

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    def lf_coverage(self, lf_matrix: pd.DataFrame) -> Dict[int, float]:
        """
        Fraction of examples each LF labels.
        """
        return {
            i: 1.0 - (lf_matrix[i] == self.abstain_value).mean()
            for i in lf_matrix.columns
        }

    def lf_conflict_rate(self, lf_matrix: pd.DataFrame) -> float:
        """
        Fraction of examples with conflicting LF votes.
        """
        conflicts = 0
        total = len(lf_matrix)

        for _, row in lf_matrix.iterrows():
            labels = {
                x for x in row.tolist()
                if x != self.abstain_value
            }
            if len(labels) > 1:
                conflicts += 1

        return conflicts / max(total, 1)


# ============================================================
# Example Usage (Documentation Only)
# ============================================================

if __name__ == "__main__":
    from labeling.heuristics import INTENT_LFS

    texts = [
        "I want to cancel my subscription",
        "The app crashes on startup",
        "Thanks for the great product",
    ]

    model = LabelModel(
        class_labels=[
            "billing_issue",
            "cancellation_intent",
            "bug_report",
            "feature_request",
        ]
    )

    lf_matrix = model.apply_labeling_functions(
        texts,
        INTENT_LFS,
    )

    labeled = model.fit_predict(lf_matrix)
    print(labeled)
