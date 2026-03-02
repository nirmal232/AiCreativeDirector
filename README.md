# AI Creative Director

A multi-agent system that automates product photography creation. Give it a product name and brand, and it generates professional product images with different compositions, then evaluates them against brand guidelines.

Built with **LangGraph** (agent orchestration), **LangChain** (LLM integration), **HuggingFace** (image generation + text models), **FastAPI** (REST API), and **PostgreSQL** (persistence + checkpointing).

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                      LangGraph Workflow                     │
│                                                             │
│  ┌──────────────────┐    ┌─────────────────┐               │
│  │  Composition     │───▶│  Image          │               │
│  │  Analyst         │    │  Generator      │               │
│  │                  │    │                  │               │
│  │  Suggests camera │    │  Generates images│               │
│  │  angles, lighting│    │  via HuggingFace │               │
│  │  backgrounds     │    │  FLUX.1-schnell  │               │
│  └──────────────────┘    └────────┬─────────┘               │
│          │                        │                         │
│          │ MCP Server             │                         │
│          │ (brand assets)         ▼                         │
│          │               ┌─────────────────┐               │
│          │               │  Brand          │               │
│          │               │  Evaluator      │               │
│          │               │                  │               │
│          │               │  Scores images   │               │
│          │               │  0-100 against   │               │
│          │               │  brand guidelines│               │
│          │               └────────┬─────────┘               │
│          │                        │                         │
│          │                        ▼                         │
│          │               ┌─────────────────┐               │
│          │               │  Finalize       │               │
│          │               │  Results        │               │
│          │               │                  │               │
│          │               │  Ranks images    │               │
│          │               │  by score        │               │
│          │               └─────────────────┘               │
│                                                             │
│  Checkpointing ──────────────────────────▶ PostgreSQL       │
└─────────────────────────────────────────────────────────────┘
         │
         ▼
┌─────────────────┐     ┌──────────────────┐
│  FastAPI REST   │     │  File Storage    │
│  API            │     │  (local / S3)    │
└─────────────────┘     └──────────────────┘
```

## Quick Start

### Prerequisites

- Python 3.11+
- A [HuggingFace API token](https://huggingface.co/settings/tokens) (free)
- PostgreSQL (only needed for the full API, not for the demo)

### Installation

```bash
pip install -e ".[dev]"
```

### Set up environment

```bash
cp .env.example .env
# Edit .env and add your HF_API_TOKEN
```

### Run the demo (no database needed)

```bash
python examples/creative_director_demo.py
```

This runs the full LangGraph workflow pipeline with HuggingFace for image generation and mock composition/evaluation agents. Generated images are saved to `examples/demo_output/`.

```bash
# Custom product
python examples/creative_director_demo.py \
  --product-name "Luxury Watch" \
  --category "accessories" \
  --description "Swiss-made automatic chronograph"

# Simple image generation test
python examples/generate_image.py --prompt "A red sneaker on white background"
```

### Run the full API (requires PostgreSQL)

```bash
# Initialize the database
python scripts/init_db.py

# Start the server
python src/main.py
```

API docs available at `http://localhost:8000/docs`.

## Project Structure

```
src/
├── agents/                  # LangGraph agent nodes
│   ├── composition_analyst.py   # Suggests photo compositions
│   ├── image_generator.py       # Generates images via HuggingFace
│   ├── brand_evaluator.py       # Scores images against brand guidelines
│   ├── workflow.py              # LangGraph workflow definition
│   └── state.py                 # Shared workflow state schema
├── api/                     # FastAPI REST API
│   ├── app.py                   # App setup + lifespan
│   ├── routes/                  # Endpoint handlers
│   ├── schemas.py               # Request/response models
│   └── errors.py                # Exception handlers
├── services/                # Business logic
│   ├── creative_director.py     # Main orchestrator service
│   ├── mcp_connector.py         # MCP client with PostgreSQL cache
│   └── checkpoint_recovery.py   # Workflow resume logic
├── models/                  # Data models
│   ├── domain.py                # Core dataclasses (Product, Composition, etc.)
│   ├── database.py              # SQLAlchemy engine setup
│   ├── brand_cache.py           # MCP cache table
│   └── image_record.py          # Image metadata table
├── repositories/            # Database access layer
├── storage/                 # Image file storage (local/S3)
├── config.py                # App settings from env vars
└── main.py                  # Entry point
```

## Key Concepts

### Agents (LangGraph)

Three agents run in sequence as nodes in a LangGraph `StateGraph`. Each reads from and writes to a shared state dictionary. Conditional routing skips downstream agents if a previous step produced no output.

### LangChain

Used for two things:
- **Tools**: The `@tool` decorator wraps HuggingFace calls with a standard interface that supports retry logic
- **Chains**: The composition analyst uses a prompt → LLM → parser chain to get structured output from the text model

### MCP (Model Context Protocol)

The `MCPConnector` fetches brand assets and guidelines from an external MCP server via HTTP. Results are cached in PostgreSQL with configurable TTL and expired-cache fallback when the server is unavailable.

### PostgreSQL

Used for MCP response caching, image metadata storage, and LangGraph workflow checkpointing (enables resuming failed workflows from the last successful step).

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| POST | `/products` | Submit a product for processing |
| GET | `/workflows/{id}/status` | Check workflow progress |
| POST | `/workflows/{id}/resume` | Resume a failed workflow |
| GET | `/images` | List images with filters |
| GET | `/images/{id}` | Get image details |
| GET | `/images/{id}/export` | Export image as PNG/JPEG/WebP |

## Configuration

All configuration is via environment variables (or `.env` file):

| Variable | Description | Required |
|----------|-------------|----------|
| `HF_API_TOKEN` | HuggingFace API token | Yes |
| `DATABASE_URL` | PostgreSQL connection string | For API only |
| `MCP_SERVER_URL` | MCP server URL for brand data | For API only |
| `STORAGE_TYPE` | `local` or `s3` | No (default: local) |

## Tests

```bash
# Run all tests
python -m pytest tests/

# Run with coverage
python -m pytest tests/ --cov=src

# Run a specific test file
python -m pytest tests/test_image_generator.py -v
```

384 tests across 20 test files covering all agents, services, API endpoints, models, and storage.

## License

MIT
