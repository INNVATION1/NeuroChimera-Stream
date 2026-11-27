"""Centralized, git-isolated storage directory management and system constants."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
ENV_STORAGE_ROOT: str = "NEUROVOCAL_STORAGE_ROOT"


@dataclass(frozen=True, slots=True)
class StoragePaths:
    """Resolved directories for git-ignored datasets, weights, outputs, and vendor code."""

    root: Path
    data_raw: Path
    data_interim: Path
    data_processed: Path
    models_checkpoints: Path
    models_lexicon: Path
    models_sparc: Path
    models_piper: Path
    models_kokoro: Path
    outputs: Path
    vendor_chimera: Path

    @classmethod
    def from_env(cls, base_override: Path | None = None) -> StoragePaths:
        """Resolve storage paths from override, environment variable, or project root."""
        env_val = os.environ.get(ENV_STORAGE_ROOT)
        if base_override is not None:
            storage_base = base_override.resolve()
        elif env_val:
            storage_base = Path(env_val).expanduser().resolve()
        else:
            storage_base = PROJECT_ROOT

        return cls(
            root=storage_base,
            data_raw=storage_base / "data" / "raw",
            data_interim=storage_base / "data" / "interim",
            data_processed=storage_base / "data" / "processed",
            models_checkpoints=storage_base / "models" / "checkpoints",
            models_lexicon=storage_base / "models" / "lexicon",
            models_sparc=storage_base / "models" / "sparc",
            models_piper=storage_base / "models" / "piper",
            models_kokoro=storage_base / "models" / "kokoro",
            outputs=storage_base / "outputs",
            vendor_chimera=PROJECT_ROOT / "vendor" / "chimera-vocal-synth",
        )

    def ensure_dirs(self) -> StoragePaths:
        """Create all git-ignored data, model, and output directories idempotently."""
        for directory in (
            self.data_raw,
            self.data_interim,
            self.data_processed,
            self.models_checkpoints,
            self.models_lexicon,
            self.models_sparc,
            self.models_piper,
            self.models_kokoro,
            self.outputs,
        ):
            directory.mkdir(parents=True, exist_ok=True)
        return self
