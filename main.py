"""Entry point for knowledge-graph-extractor."""

from src import config


def main() -> None:
    """Print a readiness message and check that the Gemini API key is configured."""
    print("knowledge-graph-extractor ready")
    try:
        config.get_api_key()
    except RuntimeError as exc:
        print(f"Setup needed: {exc}")
    else:
        print("Gemini API key loaded.")


if __name__ == "__main__":
    main()
