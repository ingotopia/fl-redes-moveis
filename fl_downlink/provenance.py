"""Provenance of the frozen Stage I protocol and of historical artefacts.

Historical notebooks protect their Flower caches with source digests:

* Notebook 13 computes ``PROTOCOL_DIGEST`` over ``pyproject.toml`` and nine
  source files (:data:`PROTOCOL_V1_FILES`).
* Notebooks 14b and 15b compute an *application digest* over
  ``pyproject.toml``, every ``pytorchexample/**/*.py`` file and the helper
  modules embedded in the notebook. Relative paths are hashed with
  ``str(path)``, so the value depends on the operating-system separator: the
  14b digest recorded on Windows is reproduced only with ``"\\"``.

If any of those bytes change, re-executing a historical notebook treats every
cached run as incompatible and starts new Flower training. This module
recomputes the digests so that tests can prove the frozen files are intact.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import tokenize
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

#: Files hashed by notebook 13 (order matters).
PROTOCOL_V1_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "pytorchexample/task.py",
    "pytorchexample/client_app.py",
    "pytorchexample/server_app.py",
    "pytorchexample/data/ingarch.py",
    "pytorchexample/data/nonlinear_experiment.py",
    "pytorchexample/data/dataset.py",
    "pytorchexample/models/polynomial.py",
    "pytorchexample/models/mlp.py",
    "pytorchexample/metrics.py",
)

#: Digests recorded by the historical runs (see ``provenance/protocol_digests.json``).
RECORDED_DIGESTS: dict[str, str] = {
    "experiment_13_protocol": "966e3bd81b73eb9761180746f336edb04eeced65619501d24ad9629bdb591862",
    "experiment_14b_application_windows": "a97fa9ce7cbe36136d8117d918fe5535fe4a7ab0098d3f5604a6c4c34dd840f7",
    "experiment_15b_application": "edcc0e85ecf8608f767fa8136fb1098f4a73ab3ef7b3273ce5ed541172afbb4c",
}

#: Notebook cells that embed the Flower helper modules of each adaptation experiment.
EMBEDDED_APP_SOURCES: dict[str, tuple[str, tuple[str, ...]]] = {
    "experiment_14b_application_windows": (
        "notebooks/14b_wsl2_safe_resume.ipynb",
        ("PHASE14B_COMMON", "PHASE14B_CLIENT", "PHASE14B_SERVER"),
    ),
    "experiment_15b_application": (
        "notebooks/15b_abrupt_gamma_adaptation.ipynb",
        ("PHASE15B_COMMON", "PHASE15B_CLIENT", "PHASE15B_SERVER"),
    ),
}

_CHUNK = 1024 * 1024


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    """SHA-256 of a file, read in 1 MiB blocks (same as the notebooks' ``sha_file``)."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(_CHUNK), b""):
            digest.update(block)
    return digest.hexdigest()


def protocol_digest_v1(root: Path) -> str:
    """Recompute notebook 13's ``PROTOCOL_DIGEST``."""

    digest = hashlib.sha256()
    for relative in PROTOCOL_V1_FILES:
        file = root / relative
        digest.update(relative.encode())
        digest.update(file.read_bytes() if file.is_file() else b"<missing>")
    return digest.hexdigest()


def embedded_sources(notebook: Path, names: Sequence[str]) -> list[str]:
    """Return string constants assigned to ``names`` in a notebook code cell."""

    document = json.loads(notebook.read_text(encoding="utf-8"))
    for cell in document["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        if not all(f"{name} =" in source or f"{name}=" in source for name in names):
            continue
        values: dict[str, str] = {}
        for node in ast.parse(source).body:
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                if node.targets[0].id in names:
                    values[node.targets[0].id] = ast.literal_eval(node.value)
        if set(values) == set(names):
            return [values[name] for name in names]
    raise LookupError(f"Embedded sources {names} not found in {notebook}")


def application_digest(root: Path, embedded: Sequence[str], separator: str = "/") -> str:
    """Recompute the 14b/15b application digest with a given path separator."""

    digest = hashlib.sha256()
    digest.update((root / "pyproject.toml").read_bytes())
    for path in sorted((root / "pytorchexample").rglob("*.py")):
        relative = path.relative_to(root).as_posix().replace("/", separator)
        digest.update(relative.encode())
        digest.update(path.read_bytes())
    for code in embedded:
        digest.update(code.encode())
    return digest.hexdigest()


def frozen_files(root: Path) -> list[Path]:
    """Every file whose bytes enter a historical digest."""

    files = [root / "pyproject.toml", *sorted((root / "pytorchexample").rglob("*.py"))]
    return [path for path in files if path.is_file()]


@dataclass
class DigestCheck:
    name: str
    recorded: str
    recomputed: str
    detail: str = ""

    @property
    def matches(self) -> bool:
        return self.recorded == self.recomputed


@dataclass
class ProtocolFreezeReport:
    checks: list[DigestCheck] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return bool(self.checks) and all(check.matches for check in self.checks)

    def as_rows(self) -> list[dict[str, object]]:
        return [
            {"digest": c.name, "recorded": c.recorded, "recomputed": c.recomputed,
             "matches": c.matches, "detail": c.detail}
            for c in self.checks
        ]


def verify_protocol_freeze(root: Path) -> ProtocolFreezeReport:
    """Recompute every recorded historical digest from the current files."""

    report = ProtocolFreezeReport()
    report.checks.append(DigestCheck(
        "experiment_13_protocol", RECORDED_DIGESTS["experiment_13_protocol"],
        protocol_digest_v1(root), "pyproject.toml + 9 source files (notebook 13)",
    ))
    separators = {"experiment_14b_application_windows": "\\", "experiment_15b_application": "/"}
    for name, (notebook, names) in EMBEDDED_APP_SOURCES.items():
        code = embedded_sources(root / notebook, names)
        report.checks.append(DigestCheck(
            name, RECORDED_DIGESTS[name],
            application_digest(root, code, separators[name]),
            f"pyproject.toml + pytorchexample/**/*.py + helpers in {Path(notebook).name}"
            f" (separator {separators[name]!r})",
        ))
    return report


# ---------------------------------------------------------------------------
# Artefact manifest
# ---------------------------------------------------------------------------

MANIFEST_FIELDS = ("path", "bytes", "sha256")


def iter_manifest_files(root: Path, folders: Iterable[str]) -> Iterable[Path]:
    for folder in folders:
        base = root / folder
        if base.is_file():
            yield base
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and ".ipynb_checkpoints" not in path.parts:
                yield path


def build_manifest(root: Path, folders: Iterable[str]) -> list[dict[str, object]]:
    return [
        {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": sha256_file(path)}
        for path in iter_manifest_files(root, folders)
    ]


def write_manifest(rows: list[dict[str, object]], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def verify_manifest(root: Path, manifest: Path) -> list[str]:
    """Return a list of problems (missing or modified files); empty means intact."""

    problems = []
    with manifest.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            path = root / row["path"]
            if not path.is_file():
                problems.append(f"missing: {row['path']}")
            elif sha256_file(path) != row["sha256"]:
                problems.append(f"modified: {row['path']}")
    return problems


# ---------------------------------------------------------------------------
# Notebook fingerprints that ignore comments and Markdown
# ---------------------------------------------------------------------------


def strip_comments(source: str) -> str:
    """Remove ``#`` comments and trailing blanks from Python/IPython source.

    IPython magic and shell lines (``%...``, ``!...``) are kept verbatim. The
    result is used to show that documentation edits did not alter executable
    code: two cells with the same stripped source run the same statements.
    """

    lines = source.splitlines()
    magic = [line.lstrip().startswith(("%", "!")) for line in lines]
    masked = ["#" + line if is_magic else line for line, is_magic in zip(lines, magic)]
    cuts: dict[int, int] = {}
    try:
        for token in tokenize.generate_tokens(io.StringIO("\n".join(masked) + "\n").readline):
            if token.type == tokenize.COMMENT:
                row, column = token.start
                if not magic[row - 1]:
                    cuts[row] = column
    except (tokenize.TokenError, IndentationError, SyntaxError):
        return "\n".join(line.rstrip() for line in lines if line.strip())
    kept = []
    for number, line in enumerate(lines, start=1):
        text = line[: cuts[number]] if number in cuts else line
        if text.strip():
            kept.append(text.rstrip())
    return "\n".join(kept)


def notebook_code_fingerprint(notebook: Path) -> str:
    """Hash of every code cell's comment-free source and stored outputs."""

    document = json.loads(notebook.read_text(encoding="utf-8"))
    payload = []
    for cell in document["cells"]:
        if cell["cell_type"] != "code":
            continue
        source = "".join(cell["source"]) if isinstance(cell["source"], list) else cell["source"]
        payload.append({"source": strip_comments(source), "outputs": cell.get("outputs", [])})
    return sha256_bytes(json.dumps(payload, sort_keys=True, ensure_ascii=False).encode("utf-8"))
