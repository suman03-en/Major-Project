"""
Shared utilities for the Nepali Legal RAG pipeline.

Contains common helpers used across extraction, embedding, and knowledge_base modules.
"""

import re
from collections.abc import Sequence
from pathlib import Path

# Nepali ↔ English digit translation table
NEPALI_DIGITS = '०१२३४५६७८९'
ENGLISH_DIGITS = '0123456789'
_TRANS_TABLE = str.maketrans(NEPALI_DIGITS, ENGLISH_DIGITS)


def nepali_to_int(text: str) -> int | None:
    """
    Convert a Nepali numeral string to an integer.

    Handles mixed Nepali/English digits, commas, and surrounding whitespace.
    Returns None if no digits are found or conversion fails.
    """
    clean = re.sub(r'[^\d०-९,]', '', text)
    clean = clean.replace(',', '')
    if not clean:
        return None
    try:
        return int(clean.translate(_TRANS_TABLE))
    except ValueError:
        return None

def get_ollama_installed_models(host: str) -> list[str]:
    """Retrieve list of installed model names from local Ollama server."""
    import json
    import urllib.error
    import urllib.request

    try:
        req = urllib.request.Request(f"{host}/api/tags", method="GET")
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            if resp.status == 200:
                data = json.loads(resp.read().decode("utf-8"))
                return [m.get("name", "") for m in data.get("models", [])]
    except (urllib.error.URLError, json.JSONDecodeError, OSError):
        return []
    return []

def is_ollama_available(host: str) -> bool:
    """Check if local Ollama server is running and accessible."""
    return len(get_ollama_installed_models(host)) > 0


def discover_dataset_files(
    datasets_or_dir: Path | str | Sequence[Path | str],
    *,
    pattern: str = "*_dataset.json",
) -> list[Path]:
    """Resolve one or more Act dataset paths or directories into sorted, deduplicated file paths."""
    if isinstance(datasets_or_dir, (str, Path)):
        targets = [Path(datasets_or_dir)]
    else:
        targets = [Path(p) for p in datasets_or_dir]

    resolved: list[Path] = []
    seen: set[Path] = set()
    for target in targets:
        if not target.exists():
            raise FileNotFoundError(f"Act dataset path does not exist: {target}")
        if target.is_dir():
            files = sorted(target.glob(pattern))
            if not files:
                raise FileNotFoundError(f"No {pattern} Act datasets found in directory: {target}")
            candidates = files
        else:
            candidates = [target]

        for filepath in candidates:
            norm = filepath.resolve()
            if norm not in seen:
                seen.add(norm)
                resolved.append(filepath)

    if not resolved:
        raise FileNotFoundError("No Act dataset files provided or discovered.")
    return resolved


