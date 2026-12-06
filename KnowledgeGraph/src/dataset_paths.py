from __future__ import annotations

from pathlib import Path

GENRE_SUFFIX = "_desc"


def genre_dirs(root: Path | str) -> tuple[str, ...]:
    try:
        entries = list(Path(root).iterdir())
    except OSError:
        return ()
    return tuple(
        sorted(entry.name for entry in entries if entry.is_dir() and entry.name.endswith(GENRE_SUFFIX))
    )


def resolve_dataset_file(root: Path | str, filename: str) -> Path | None:
    if not filename:
        return None
    base = Path(root).resolve()
    relative = str(filename).replace("\\", "/").lstrip("/")
    direct = (base / relative).resolve()
    if direct.is_file() and base in direct.parents:
        return direct

    genres = genre_dirs(base)
    if relative.split("/", 1)[0] in genres:
        return None
    for genre in genres:
        candidate = (base / genre / relative).resolve()
        if candidate.is_file() and base in candidate.parents:
            return candidate
    return None


def dataset_relative(root: Path | str, path: Path) -> str:
    return path.resolve().relative_to(Path(root).resolve()).as_posix()
