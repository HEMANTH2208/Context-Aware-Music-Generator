"""Automatic dataset download, extraction, and validation for Nottingham MIDI."""

from __future__ import annotations

import logging
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Iterable

import pretty_midi
import requests

from config import NOTTINGHAM_ARCHIVE_URL, RAW_DATASET_DIR

logger = logging.getLogger(__name__)

MIDI_EXTENSIONS: tuple[str, ...] = (".mid", ".midi")
DOWNLOAD_TIMEOUT_SECONDS: int = 60
DOWNLOAD_CHUNK_SIZE: int = 64 * 1024


def get_midi_files(dataset_dir: Path = RAW_DATASET_DIR) -> list[Path]:
    """Return sorted list of MIDI file paths (.mid, .midi) in dataset_dir."""
    if not dataset_dir.exists() or not dataset_dir.is_dir():
        return []
    files = [
        path
        for path in dataset_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in MIDI_EXTENSIONS
    ]
    return sorted(files)


def is_dataset_available(dataset_dir: Path = RAW_DATASET_DIR) -> bool:
    """Check whether dataset_dir exists and contains at least one readable MIDI file."""
    midi_files = get_midi_files(dataset_dir)
    if not midi_files:
        return False
    # Verify at least the first few files are readable MIDI files
    for sample_path in midi_files[:5]:
        try:
            pretty_midi.PrettyMIDI(str(sample_path))
            return True
        except Exception:
            continue
    return False


def download_dataset(
    url: str = NOTTINGHAM_ARCHIVE_URL,
    dest_archive: Path | None = None,
    timeout: int = DOWNLOAD_TIMEOUT_SECONDS,
) -> Path:
    """Download the dataset ZIP archive reliably to a temporary or specified path."""
    if dest_archive is None:
        tmp_dir = Path(tempfile.mkdtemp(prefix="nottingham_dl_"))
        dest_archive = tmp_dir / "nottingham-dataset.zip"
    else:
        dest_archive.parent.mkdir(parents=True, exist_ok=True)

    tmp_download = dest_archive.with_suffix(".zip.part")
    logger.info("Downloading Nottingham MIDI dataset from %s ...", url)

    try:
        with requests.get(url, stream=True, timeout=timeout) as response:
            response.raise_for_status()
            total_bytes = int(response.headers.get("Content-Length", "0") or 0)
            downloaded = 0
            last_logged_pct = -1

            with tmp_download.open("wb") as fh:
                for chunk in response.iter_content(chunk_size=DOWNLOAD_CHUNK_SIZE):
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    if total_bytes > 0:
                        pct = int((downloaded * 100) / total_bytes)
                        if pct // 20 > last_logged_pct // 20:
                            last_logged_pct = pct
                            logger.info(
                                "Download progress: %d%% (%d / %d bytes)",
                                pct,
                                downloaded,
                                total_bytes,
                            )

        if total_bytes > 0 and downloaded != total_bytes:
            raise IOError(
                f"Incomplete download: expected {total_bytes} bytes, got {downloaded} bytes."
            )

        if not zipfile.is_zipfile(tmp_download):
            raise zipfile.BadZipFile("Downloaded file is not a valid ZIP archive.")

        with zipfile.ZipFile(tmp_download, "r") as zf:
            corrupt_member = zf.testzip()
            if corrupt_member is not None:
                raise zipfile.BadZipFile(
                    f"Corrupt archive member detected: {corrupt_member}"
                )

        if dest_archive.exists():
            dest_archive.unlink()
        tmp_download.replace(dest_archive)
        logger.info("Dataset archive verified and saved to %s", dest_archive)
        return dest_archive
    except Exception:
        if tmp_download.exists():
            tmp_download.unlink(missing_ok=True)
        raise


def extract_dataset(
    archive_path: Path,
    target_dir: Path = RAW_DATASET_DIR,
) -> Path:
    """Extract a verified ZIP archive into target_dir without leaving nested root clutter."""
    if not archive_path.exists() or not zipfile.is_zipfile(archive_path):
        raise ValueError(f"Invalid ZIP archive: {archive_path}")

    target_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Extracting dataset archive %s into %s ...", archive_path, target_dir)

    with tempfile.TemporaryDirectory(prefix="nottingham_extract_") as tmp_extract:
        tmp_path = Path(tmp_extract)
        with zipfile.ZipFile(archive_path, "r") as zf:
            zf.extractall(tmp_path)

        # GitHub archives wrap contents in a single top-level directory (e.g. nottingham-dataset-master)
        top_entries = list(tmp_path.iterdir())
        source_root = (
            top_entries[0]
            if len(top_entries) == 1 and top_entries[0].is_dir()
            else tmp_path
        )

        for item in source_root.iterdir():
            dest_item = target_dir / item.name
            if dest_item.exists():
                if dest_item.is_dir():
                    shutil.rmtree(dest_item)
                else:
                    dest_item.unlink()
            shutil.move(str(item), str(dest_item))

    midi_files = get_midi_files(target_dir)
    if not midi_files:
        raise RuntimeError(
            f"Extraction completed, but no MIDI files were found in {target_dir}"
        )

    logger.info("Extracted %d MIDI files into %s", len(midi_files), target_dir)
    return target_dir


def validate_dataset(
    dataset_dir: Path = RAW_DATASET_DIR,
    sample_limit: int | None = None,
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Validate MIDI files in dataset_dir and return (valid_paths, failed_with_reasons)."""
    midi_files = get_midi_files(dataset_dir)
    if sample_limit is not None:
        midi_files = midi_files[:sample_limit]

    valid_files: list[Path] = []
    failed_files: list[tuple[Path, str]] = []

    for path in midi_files:
        try:
            midi = pretty_midi.PrettyMIDI(str(path))
            if not midi.instruments:
                failed_files.append((path, "No instruments in MIDI file"))
                continue
            total_notes = sum(len(inst.notes) for inst in midi.instruments)
            if total_notes == 0:
                failed_files.append((path, "MIDI file contains zero notes"))
                continue
            valid_files.append(path)
        except Exception as exc:
            failed_files.append((path, f"Unreadable MIDI: {exc}"))

    logger.info(
        "Dataset validation: %d valid, %d failed (checked %d files)",
        len(valid_files),
        len(failed_files),
        len(midi_files),
    )
    return valid_files, failed_files


def ensure_dataset(
    dataset_dir: Path = RAW_DATASET_DIR,
    custom_dir: Path | None = None,
    url: str = NOTTINGHAM_ARCHIVE_URL,
) -> list[Path]:
    """Ensure a valid MIDI dataset is available and return all discovered MIDI paths.

    If custom_dir is provided, it is validated and used without downloading.
    Otherwise, dataset_dir is reused if valid; if missing or empty, the
    Nottingham dataset is downloaded, verified, extracted, and validated.
    """
    if custom_dir is not None:
        if not custom_dir.exists() or not custom_dir.is_dir():
            raise FileNotFoundError(
                f"Custom dataset directory does not exist: {custom_dir}"
            )
        midi_files = get_midi_files(custom_dir)
        if not midi_files:
            raise ValueError(
                f"No MIDI (.mid/.midi) files found in custom directory: {custom_dir}"
            )
        logger.info(
            "Using manually supplied dataset directory %s (%d MIDI files)",
            custom_dir,
            len(midi_files),
        )
        return midi_files

    if is_dataset_available(dataset_dir):
        midi_files = get_midi_files(dataset_dir)
        logger.info(
            "Existing valid dataset found in %s (%d MIDI files). Reusing without downloading.",
            dataset_dir,
            len(midi_files),
        )
        return midi_files

    logger.info("Dataset not found or invalid in %s. Starting download...", dataset_dir)
    archive_path = download_dataset(url=url)
    try:
        extract_dataset(archive_path, target_dir=dataset_dir)
    finally:
        # Clean up temporary download directory if created by download_dataset
        if archive_path.parent.name.startswith("nottingham_dl_"):
            shutil.rmtree(archive_path.parent, ignore_errors=True)

    valid_files, _ = validate_dataset(dataset_dir)
    if not valid_files:
        raise RuntimeError(
            f"Downloaded dataset in {dataset_dir} contains no readable MIDI files."
        )
    return get_midi_files(dataset_dir)
