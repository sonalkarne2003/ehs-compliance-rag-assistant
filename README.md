# EHS Compliance RAG Assistant

A role-aware Retrieval-Augmented Generation (RAG) backend built with **FastAPI**, **PostgreSQL (`pgvector`)**, and **SQLAlchemy (Async)** for querying Environmental, Health, and Safety (EHS) compliance documents with citation-backed answers, abstention handling, and audit logging.

---

## Architecture Overview

- **API Layer:** FastAPI + Uvicorn serving REST and Server-Sent Events (SSE) endpoints, validated with Pydantic.
- **Auth & RBAC:** JWT bearer authentication enforcing role-based access control (`employee`, `ehs_staff`, `ehs_manager`) across `public`, `internal`, and `restricted` document tiers via SQL pre-filtering before retrieval.
- **Storage & Hybrid Retrieval:** PostgreSQL with `pgvector` (HNSW vector index) combined with full-text search, fused with Reciprocal Rank Fusion (RRF), and refined with a cross-encoder reranker.
- **Grounded Generation:** Answers include inline citations to retrieved chunks. If confidence falls below threshold or supporting context is missing, the assistant abstains rather than fabricating guidance.
- **Audit Logging:** Every query, user role, and retrieval decision is logged for compliance traceability.
- **Containerization:** Dockerized FastAPI service using **CPU-only PyTorch** (`python:3.13-slim`) to keep image size and RAM usage practical on standard laptops and CI runners.

---

## Project Structure

```text
EHS RAG/
├── app/                    # FastAPI application code (routes, auth, retrieval, models)
├── docker-compose.yml      # Local PostgreSQL (pgvector) service
├── Dockerfile              # CPU-only Python 3.13 FastAPI image
├── requirements.txt        # Python dependencies
├── .env.example            # Environment variable template
└── README.md               # Project documentation