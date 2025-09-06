"""Command-line interface for CatalogIQ index building and health checks."""

import argparse
import sys

from catalogiq.config import get_settings
from catalogiq.engine import CatalogIQEngine
from catalogiq.errors import CatalogIQError
from catalogiq.logging_config import configure_logging


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="catalogiq",
        description="CatalogIQ CLI for index building and environment checks.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    build_cmd = subparsers.add_parser("build-index", help="Encode images and build FAISS index.")
    build_cmd.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Optional limit on number of images to index.",
    )

    subparsers.add_parser("health", help="Verify catalog data files and FAISS index paths.")
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entry point returning POSIX exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    settings = get_settings()
    configure_logging(settings.log_level)

    if args.command == "health":
        checks = {
            "styles_csv": settings.styles_csv_path.is_file(),
            "images_dir": settings.images_dir.is_dir(),
            "faiss_index": settings.faiss_index_path.is_file(),
            "image_paths": settings.image_paths_file.is_file(),
        }
        for name, ok in checks.items():
            status = "OK" if ok else "MISSING"
            print(f"{name:12s}: {status}")
        return 0 if all(checks.values()) else 1

    if args.command == "build-index":
        try:
            engine = CatalogIQEngine(settings=settings)
            count = engine.build_index(max_images=args.max_images)
            print(f"Indexed {count} products into {settings.faiss_index_path}")
            return 0
        except CatalogIQError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 1

    return 1


if __name__ == "__main__":
    raise SystemExit(main())
