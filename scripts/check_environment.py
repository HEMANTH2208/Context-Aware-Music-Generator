"""Environment verification script for AI Melody Generator."""

from __future__ import annotations

import importlib
import logging
import sys
from pathlib import Path

from config import ensure_project_directories

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

REQUIRED_PACKAGES: tuple[str, ...] = (
    "tensorflow",
    "numpy",
    "matplotlib",
    "pretty_midi",
    "flask",
    "requests",
    "pytest",
)


def check_python_version() -> bool:
    """Verify Python 3.11+ is running."""
    major, minor = sys.version_info[:2]
    ok = (major, minor) >= (3, 11)
    if ok:
        logger.info("Python version: %s.%s.%s (OK)", major, minor, sys.version_info[2])
    else:
        logger.error("Python 3.11+ is required, found %s.%s", major, minor)
    return ok


def check_packages() -> dict[str, str | None]:
    """Check that all required packages can be imported and return versions."""
    results: dict[str, str | None] = {}
    for pkg in REQUIRED_PACKAGES:
        try:
            module = importlib.import_module(pkg)
            version = getattr(module, "__version__", None)
            if version is None:
                from importlib.metadata import version as pkg_version

                version = pkg_version(pkg)
            results[pkg] = str(version)
            logger.info("Package %-12s : %s", pkg, version)
        except Exception as exc:
            results[pkg] = None
            logger.error("Missing or broken package %s: %s", pkg, exc)
    return results


def check_environment() -> bool:
    """Run all environment checks and create project directories."""
    ensure_project_directories()
    py_ok = check_python_version()
    pkgs = check_packages()
    pkgs_ok = all(v is not None for v in pkgs.values())
    if py_ok and pkgs_ok:
        logger.info("Environment check PASSED.")
        return True
    logger.error("Environment check FAILED.")
    return False


if __name__ == "__main__":
    success = check_environment()
    sys.exit(0 if success else 1)
