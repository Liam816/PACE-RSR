"""Run with python -m tenpack on macOS (spawned workers import pipeline)."""

from .pipeline import complete, main

__all__ = ["complete", "main"]

if __name__ == "__main__":
    main()
