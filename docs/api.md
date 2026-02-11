# NLP Intelligence Platform — API Documentation

## Overview

The NLP Intelligence Platform API provides **real-time natural language understanding** for downstream systems. It exposes low-latency, production-grade endpoints for:

* 🎯 Intent classification
* 😃 Sentiment analysis
* ⚠️ Churn risk prediction

The API is designed for **high availability**, **strict latency SLAs**, and **safe operation at scale**.

---

## Base URL

```
https://<your-domain>/api/v1
```

* Protocol: HTTPS
* Format: JSON
* Authentication: Bearer Token
* P95 Latency SLA: ≤ 120 ms

---

## Authentication

All endpoints require a Bearer token.

```
Authorization: Bearer <API_TOKEN>
```

Tokens are:

* Environment-scoped
* Rotatable
* Audited on every request

---

## Common Headers

| Header        | Required | Description              |
| ------------- | -------- | ------------------------ |
| Authorization | ✅        | Bearer token             |
| Content-Type  | ✅        | application/json         |
| X-Request-ID  | ❌        | Client-provided trace ID |

---

## Health Check

### GET /health

Used by:

* Kubernetes readiness & liveness probes
* Load balancers
* CI/CD smoke tests

#### Response

```json
{
  "status": "ok",
  "service": "nlp-intelligence-api",
  "version": "v1"
}
```

---

## Inference Endpoint

### POST /predict

Runs NLP inference on one or more text inputs.

---

### Request Schema

```json
{
  "inputs": [
    {
      "id": "msg_123",
      "text": "I am thinking of cancelling my subscription.",
      "metadata": {
        "user_id": "u_456",
        "locale": "en-US"
      }
    }
  ]
}
```

#### Field Definitions

| Field    | Type   | Required | Description                  |
| -------- | ------ | -------- | ---------------------------- |
| id       | string | ✅        | Client reference ID          |
| text     | string | ✅        | Raw text (≤ 512 chars)       |
| metadata | object | ❌        | Optional contextual features |

---

### Response Schema

```json
{
  "predictions": [
    {
      "id": "msg_123",
      "intent": {
        "label": "cancellation_intent",
        "confidence": 0.91
      },
      "sentiment": {
        "label": "negative",
        "confidence": 0.87
      },
      "churn_risk": {
        "score": 0.82,
        "bucket": "high"
      },
      "model_version": "multitask-v3.2.1",
      "latency_ms": 74
    }
  ]
}
```

---

## Output Semantics

### Intent Labels

* billing_issue
* feature_request
* bug_report
* cancellation_intent
* general_query
* unknown

### Sentiment Labels

* positive
* neutral
* negative

### Churn Risk Buckets

| Bucket | Score Range |
| ------ | ----------- |
| Low    | < 0.3       |
| Medium | 0.3 – 0.6   |
| High   | > 0.6       |

---

## Batching Behavior

* Adaptive server-side batching
* Max batch size: 32
* Max batch latency: 20 ms

Clients do not need to manage batching explicitly.

---

## Error Handling

### Error Format

```json
{
  "error": {
    "code": "INVALID_INPUT",
    "message": "Text length exceeds maximum allowed",
    "request_id": "req_789"
  }
}
```

### Common Error Codes

| Code           | HTTP | Description        |
| -------------- | ---- | ------------------ |
| INVALID_INPUT  | 400  | Malformed request  |
| UNAUTHORIZED   | 401  | Invalid token      |
| RATE_LIMITED   | 429  | Too many requests  |
| INTERNAL_ERROR | 500  | Unexpected failure |

---

## Rate Limiting

| Limit               | Value   |
| ------------------- | ------- |
| Requests per minute | 600     |
| Burst               | Allowed |

---

## Privacy & Compliance

* PII is redacted before inference
* Raw text is not persisted
* Logs exclude user identifiers
* GDPR delete requests are supported

---

## Observability

Each response includes:

* model_version
* latency_ms

Internally tracked:

* Request throughput
* Error rate
* Prediction distributions
* Drift indicators

---

## Versioning

* URL-based versioning (/v1)
* Backward compatibility within major versions
* Breaking changes require new version

---

## Design Principles

* Contract-first API design
* Stateless inference
* Explicit confidence reporting
* Safe fallback defaults
* Production observability
