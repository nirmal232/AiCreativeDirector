"""Main application entry point for the AI Creative Director API.

Imports the configured FastAPI app and runs it with uvicorn
for direct execution.

Validates: Requirements 5.1
"""

import uvicorn

from src.api.app import app  # noqa: F401

if __name__ == "__main__":
    uvicorn.run(
        "src.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
