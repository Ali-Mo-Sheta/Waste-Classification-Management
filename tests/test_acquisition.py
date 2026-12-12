import zipfile
from pathlib import Path

from src.acquisition.kaggle import kaggle_credentials_present, safe_extract_zip


def test_credentials_absent_by_default(monkeypatch) -> None:
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    monkeypatch.delenv("KAGGLE_CONFIG_DIR", raising=False)
    assert kaggle_credentials_present() is False


def test_credentials_from_environment(monkeypatch) -> None:
    monkeypatch.setenv("KAGGLE_USERNAME", "test-user")
    monkeypatch.setenv("KAGGLE_KEY", "test-key")
    assert kaggle_credentials_present() is True


def test_credentials_from_api_token_without_username(monkeypatch) -> None:
    monkeypatch.delenv("KAGGLE_USERNAME", raising=False)
    monkeypatch.delenv("KAGGLE_KEY", raising=False)
    monkeypatch.setenv("KAGGLE_API_TOKEN", "test-token")
    assert kaggle_credentials_present() is True


def test_safe_extract_zip(tmp_path: Path) -> None:
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("images/train/a.jpg", b"image")
        handle.writestr("labels/train/a.txt", b"0 0.5 0.5 0.2 0.2\n")
    destination = tmp_path / "interim"
    extracted = safe_extract_zip(archive, destination)
    assert len(extracted) == 2
    assert (destination / "images/train/a.jpg").is_file()


def test_safe_extract_rejects_path_traversal(tmp_path: Path) -> None:
    archive = tmp_path / "dataset.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("../outside.txt", b"unsafe")
    try:
        safe_extract_zip(archive, tmp_path / "interim")
    except ValueError as exc:
        assert "Unsafe ZIP path" in str(exc)
    else:
        raise AssertionError("Unsafe archive member was accepted")
