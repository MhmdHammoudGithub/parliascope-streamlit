"""Provision the public SQLite database on hosts with ephemeral storage."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import re
import sqlite3
from tempfile import TemporaryDirectory
from urllib.parse import parse_qs, urlsplit


class PublicDatabaseDownloadError(RuntimeError):
    """The cloud host could not provision a valid public database."""


def _drive_file_id(share_url: str) -> str:
    try:
        url = urlsplit(share_url.strip())
    except ValueError as exc:
        raise PublicDatabaseDownloadError("Use a Google Drive file sharing link.") from exc
    if url.scheme != "https" or url.netloc.lower() not in {"drive.google.com", "drive.google.com:443"}:
        raise PublicDatabaseDownloadError("Use an HTTPS Google Drive file sharing link.")
    match = re.fullmatch(r"/file/(?:u/\d+/)?d/([A-Za-z0-9_-]+)(?:/view)?/?", url.path)
    if match:
        return match[1]
    file_ids = parse_qs(url.query).get("id", [])
    if url.path.rstrip("/") in {"/open", "/uc"} and len(file_ids) == 1:
        if re.fullmatch(r"[A-Za-z0-9_-]+", file_ids[0]):
            return file_ids[0]
    raise PublicDatabaseDownloadError("Use a Google Drive file link for public.sqlite.")


def _validate_public_database(path: Path) -> None:
    try:
        with closing(sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True)) as conn:
            tables = {name for (name,) in conn.execute("SELECT name FROM sqlite_schema WHERE type='table'")}
            if {"metadata", "speeches", "cells"} - tables:
                raise PublicDatabaseDownloadError("The downloaded file lacks the ParliaScope database tables.")
            metadata = {
                key: json.loads(value)
                for key, value in conn.execute("SELECT key,value FROM metadata WHERE key IN ('profile', 'partial')")
            }
            if metadata.get("profile") != "public" or metadata.get("partial") is not False:
                raise PublicDatabaseDownloadError("The Drive file must be a complete public ParlaCAP database.")
            if conn.execute("PRAGMA quick_check").fetchone() != ("ok",):
                raise PublicDatabaseDownloadError("The downloaded SQLite database failed its integrity check.")
    except (sqlite3.Error, ValueError, TypeError) as exc:
        raise PublicDatabaseDownloadError("The downloaded file is not a valid ParliaScope SQLite database.") from exc


def download_public_database(data_dir: Path, drive_url: str) -> Path:
    """Reuse an existing database or publish a verified Drive download atomically."""
    data_dir = data_dir.resolve()
    target = data_dir / "public.sqlite"
    if target.is_file():
        return target
    file_id = _drive_file_id(drive_url)
    try:
        from gdown import download
    except ImportError as exc:
        raise PublicDatabaseDownloadError("Install the current requirements.txt to enable Google Drive downloads.") from exc
    try:
        data_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(prefix=".public-db-", dir=data_dir) as staging_dir:
            staging = Path(staging_dir) / "public.sqlite"
            try:
                result = download(id=file_id, output=str(staging), quiet=True, use_cookies=False,
                                  timeout=(10, 45), retries=1)
            except Exception as exc:
                raise PublicDatabaseDownloadError(
                    "Google Drive could not serve the file. Check that the file is shared as Anyone with the link "
                    "and that viewers can download it. Also check Drive download limits and available host storage."
                ) from exc
            if result is None or not staging.is_file():
                raise PublicDatabaseDownloadError("Google Drive did not return a database file. Check its sharing settings.")
            _validate_public_database(staging)
            staging.replace(target)
    except OSError as exc:
        raise PublicDatabaseDownloadError("The host could not save the public database. Check its storage path and permissions.") from exc
    return target
