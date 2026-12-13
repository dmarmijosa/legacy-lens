"""legacy-lens: multi-agent documentation and Q&A for legacy codebases."""

__version__ = "0.1.0"


def main() -> None:
    """Run the API server (``legacy-lens`` console script)."""
    import uvicorn

    from legacy_lens.config import get_settings

    settings = get_settings()
    uvicorn.run(
        "legacy_lens.api.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
    )
