# Operational Runbooks

## Purpose

This document defines **standard operating procedures** for running, debugging, and recovering the NLP Intelligence Platform in production.

---

## Incident Severity Levels

| Severity | Description               | Action                |
| -------- | ------------------------- | --------------------- |
| SEV-1    | Service unavailable       | Immediate rollback    |
| SEV-2    | Latency or error spike    | Throttle / scale      |
| SEV-3    | Model quality degradation | Investigate & retrain |

---

## Common Incidents & Responses

### High Latency (P95 > SLA)

**Symptoms**:

* Slow responses
* Timeouts

**Actions**:

1. Check autoscaling status
2. Verify CPU / memory usage
3. Enable load shedding
4. Roll back if unresolved

---

### Prediction Drift Detected

**Symptoms**:

* Sudden change in class distribution
* Confidence collapse

**Actions**:

1. Compare embeddings to reference window
2. Validate input data
3. Trigger retraining pipeline

---

### Model Deployment Failure

**Symptoms**:

* Pods failing readiness checks

**Actions**:

1. Inspect logs
2. Roll back deployment
3. Validate model artifacts

---

## Rollback Procedure

1. Identify last healthy deployment
2. Execute Kubernetes rollback
3. Confirm health endpoint
4. Notify stakeholders

---

## Retraining Playbook

* Verify data freshness
* Validate labels
* Train candidate model
* Run offline evaluation
* Promote only if gates pass

---

## Post-Incident Review

Every SEV-1 or SEV-2 incident requires:

* Root cause analysis
* Timeline reconstruction
* Preventive action items

---

## Ownership & Escalation

* Primary owner: ML Platform Team
* Escalation channel: #ml-incidents
* SLA owner: Platform Engineering

---

## Why These Runbooks Matter

Runbooks ensure:

* Fast recovery
* Reduced human error
* Predictable operations
* Production trust
