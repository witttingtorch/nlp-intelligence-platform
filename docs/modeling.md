# Modeling Strategy

## Problem Framing

The platform solves three tightly coupled NLP tasks:

1. **Intent Classification** – What does the user want?
2. **Sentiment Detection** – How does the user feel?
3. **Churn Risk Estimation** – How likely is the user to disengage?

These tasks share linguistic structure and user context, making them ideal for **multi-task learning**.

---

## Model Architecture

### Shared Encoder

* Transformer-based encoder (e.g., DeBERTa)
* Handles long-form, noisy user text
* Produces contextual embeddings

### Task-Specific Heads

| Task      | Output     | Loss                 |
| --------- | ---------- | -------------------- |
| Intent    | Multiclass | Cross-Entropy        |
| Sentiment | Multiclass | Cross-Entropy        |
| Churn     | Binary     | Binary Cross-Entropy |

---

## Why Multi-Task Learning

* Improves generalization
* Reduces inference latency
* Lowers infrastructure cost
* Encourages shared semantic understanding

---

## Training Strategy

* Weak supervision for scalable labeling
* Stratified sampling to handle class imbalance
* Mixed precision for efficiency
* Distributed training support

---

## Evaluation Metrics

| Task      | Primary Metrics    |
| --------- | ------------------ |
| Intent    | Macro F1, Accuracy |
| Sentiment | Macro F1           |
| Churn     | AUC-ROC, PR-AUC    |

Calibration is evaluated separately to ensure trustworthy probabilities.

---

## Model Selection & Promotion

A model is promoted to production only if it:

* Beats the current baseline
* Meets calibration thresholds
* Passes latency and memory constraints

---

## Failure Modes Considered

* Class collapse
* Overconfident predictions
* Data drift
* Feature skew

Mitigations are built into monitoring and retraining workflows.

---

## Why This Modeling Approach Works in Production

This strategy balances:

* Predictive performance
* System constraints
* Interpretability
* Long-term maintainability
