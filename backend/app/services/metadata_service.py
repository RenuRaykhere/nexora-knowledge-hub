from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

logger = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class ResolvedMetadata:
    department: str | None
    category: str | None
    access_level: str


class MetadataResolver:
    """Derives department/category/access level from the folder layout and a JSON mapping.

    Values that cannot be established are left as None rather than guessed.
    """

    def __init__(self, mapping_path: Path) -> None:
        self.folders: dict[str, dict[str, str]] = {}
        self.folder_names: dict[str, str] = {}
        self.categories: dict[str, str] = {}
        self.default_access_level = "employee"
        if mapping_path.exists():
            data = json.loads(mapping_path.read_text(encoding="utf-8"))
            self.folders = {k.lower(): v for k, v in data.get("folders", {}).items()}
            self.folder_names = {k.lower(): k for k in data.get("folders", {})}
            self.categories = {k.lower(): v for k, v in data.get("categories", {}).items()}
            self.default_access_level = data.get("default_access_level", "employee")
        else:
            logger.warning("Metadata mapping not found; department and category will be unset",
                           extra={"path": str(mapping_path)})

    def resolve(self, relative_path: str) -> ResolvedMetadata:
        parts = PurePosixPath(relative_path.replace("\\", "/")).parts
        folder_config: dict[str, str] = {}
        for folder in parts[:-1]:
            if folder.lower() in self.folders:
                folder_config = self.folders[folder.lower()]
                break

        stem = PurePosixPath(parts[-1]).stem.lower().replace("-", "_").replace(" ", "_")
        category = next((label for key, label in self.categories.items() if key in stem), None)

        return ResolvedMetadata(
            department=folder_config.get("department"),
            category=category,
            access_level=folder_config.get("access_level", self.default_access_level),
        )

    def known_departments(self) -> list[str]:
        return sorted({cfg["department"] for cfg in self.folders.values() if cfg.get("department")})

    def folder_for_department(self, department: str) -> str | None:
        for folder, cfg in self.folders.items():
            if cfg.get("department", "").lower() == department.lower():
                return self.folder_names[folder]
        return None

    def known_categories(self) -> list[str]:
        return sorted(set(self.categories.values()))
