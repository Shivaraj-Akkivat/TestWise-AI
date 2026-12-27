"""Tests for the document upload feature."""

from pathlib import Path

import pytest

from src.data_loader import save_upload, ALLOWED_EXTENSIONS


def test_save_upload_txt(tmp_path):
    content = b"Playwright is great for testing."
    dest = save_upload("test.txt", content, upload_dir=tmp_path)
    assert dest.exists()
    assert dest.read_bytes() == content
    assert dest.suffix == ".txt"


def test_save_upload_md(tmp_path):
    content = b"# Testing Guide\n\nUse locators wisely."
    dest = save_upload("guide.md", content, upload_dir=tmp_path)
    assert dest.exists()
    assert dest.read_bytes() == content


def test_save_upload_rejects_unsafe_extension(tmp_path):
    with pytest.raises(ValueError, match="Only .txt, .md files are allowed"):
        save_upload("malware.exe", b"bad content", upload_dir=tmp_path)


def test_save_upload_avoids_overwrite(tmp_path):
    content1 = b"first version"
    content2 = b"second version"
    dest1 = save_upload("doc.txt", content1, upload_dir=tmp_path)
    dest2 = save_upload("doc.txt", content2, upload_dir=tmp_path)
    assert dest1 != dest2  # second save gets a different name
    assert dest1.exists() and dest2.exists()
    assert dest1.read_bytes() == content1
    assert dest2.read_bytes() == content2