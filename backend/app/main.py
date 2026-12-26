from fastapi import FastAPI

app = FastAPI(
    title="ResearchGraph API",
    description="Research evidence intelligence API",
    version="0.1.0",
)


@app.get("/health", tags=["health"])
def health_check() -> dict[str, str]:
    """Basic liveness endpoint for local development and deployment checks."""
    return {"status": "ok"}
