"""Security, secret resolution, declarative deploy, supply-chain pinning, and public repo hygiene tests.

Governing requirements:
# Governing: GOV-0003
"""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent

SKIP_DIRS = {".git", ".venv", "venv", "__pycache__", ".pytest_cache", ".mypy_cache", ".ruff_cache"}
BINARY_EXTENSIONS = {".pyc", ".pyo", ".so", ".dll", ".png", ".jpg", ".jpeg", ".gif", ".ico", ".db", ".sqlite", ".sqlite3", ".whl", ".gz", ".zip"}


def _iter_repo_files() -> list[Path]:
    """Return all repository files excluding VCS, virtualenvs, and cache directories."""
    results: list[Path] = []
    for path in sorted(REPO_ROOT.rglob("*")):
        rel_parts = path.relative_to(REPO_ROOT).parts
        if any(part in SKIP_DIRS for part in rel_parts):
            continue
        if path.is_file():
            results.append(path)
    return results


def _join_backslash_continuations(text: str) -> list[str]:
    """Merge shell/requirements backslash-continued lines into logical lines."""
    logical_lines: list[str] = []
    buf = ""
    for raw_line in text.splitlines():
        stripped = raw_line.rstrip()
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
        else:
            buf += stripped
            logical_lines.append(buf.strip())
            buf = ""
    if buf.strip():
        logical_lines.append(buf.strip())
    return logical_lines


def _validate_hash_pinned_requirements(req_path: Path) -> None:
    """Assert every requirement in a requirements file uses exact == pinning and --hash=sha256:."""
    assert req_path.is_file(), f"Missing requirements file: {req_path}"
    logical_lines = _join_backslash_continuations(req_path.read_text(encoding="utf-8"))

    pkg_entries: list[str] = []
    for line in logical_lines:
        # Remove inline comments while preserving hashes
        code_part = line.split(" #", 1)[0].strip()
        if not code_part or code_part.startswith("#"):
            continue
        if code_part.startswith(("-c ", "--constraint", "-r ", "--requirement")):
            continue
        pkg_entries.append(code_part)

    assert len(pkg_entries) > 0, f"{req_path.name} must contain at least one pinned package"

    pin_re = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*==[^\s;]+")
    hash_re = re.compile(r"--hash=sha256:[0-9a-f]{64}\b")

    for entry in pkg_entries:
        assert not entry.startswith(("-e ", "--editable", "git+", "http://", "https://")), (
            f"Unpinned or editable install forbidden in {req_path.name}: {entry}"
        )
        assert pin_re.match(entry), (
            f"Package in {req_path.name} must use exact '==' version pin: {entry}"
        )
        assert hash_re.search(entry), (
            f"Package in {req_path.name} is missing '--hash=sha256:...' pin: {entry}"
        )


# Governing: GOV-0003
def test_resolve_secret_uses_secret_manager_and_falls_back_to_env_locally(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """GOV-0003: resolve_secret uses SecretManagerClient.get_secret when enabled and env vars locally."""
    from tripsplit_agent.config import TripSplitSettings, resolve_secret

    requested_resources: list[str] = []

    class FakeSecretManagerClient:
        def get_secret(self, resource_name: str) -> str:
            requested_resources.append(resource_name)
            return "fetched-secret-from-gsm"

    # 1. Local mode: reads environment variable, never calls Secret Manager client
    monkeypatch.setenv("TRIPSPLIT_TEST_SECRET", "local-env-secret")
    local_settings = TripSplitSettings(secret_manager_enabled=False, gcp_project_id=None)
    assert (
        resolve_secret(
            "tripsplit-gemini-api-key",
            "TRIPSPLIT_TEST_SECRET",
            local_settings,
            client=FakeSecretManagerClient(),
        )
        == "local-env-secret"
    )
    assert requested_resources == []

    monkeypatch.delenv("TRIPSPLIT_TEST_SECRET", raising=False)
    assert (
        resolve_secret(
            "tripsplit-gemini-api-key",
            "TRIPSPLIT_TEST_SECRET",
            local_settings,
            client=FakeSecretManagerClient(),
        )
        is None
    )

    # 2. Cloud mode: invokes SecretManagerClient.get_secret(...) with full resource path
    cloud_settings = TripSplitSettings(
        secret_manager_enabled=True,
        gcp_project_id="demo-proj",
    )
    resolved = resolve_secret(
        "tripsplit-gemini-api-key",
        "TRIPSPLIT_TEST_SECRET",
        cloud_settings,
        client=FakeSecretManagerClient(),
    )
    assert resolved == "fetched-secret-from-gsm"
    assert len(requested_resources) == 1
    assert "projects/demo-proj/secrets/tripsplit-gemini-api-key" in requested_resources[0]


# Governing: GOV-0003
def test_repo_contains_zero_terraform_files_and_gitignore_blocks_them() -> None:
    """GOV-0003: public repo contains zero Terraform files/dirs and .gitignore blocks them."""
    forbidden_suffixes = (".tf", ".tfvars", ".tfstate", ".tfstate.backup", ".hcl")
    terraform_violations: list[str] = []

    for path in sorted(REPO_ROOT.rglob("*")):
        rel = path.relative_to(REPO_ROOT)
        if any(part in SKIP_DIRS for part in rel.parts):
            continue
        if path.is_dir() and path.name in {"terraform", ".terraform"}:
            terraform_violations.append(str(rel))
        elif path.is_file():
            name = path.name
            if (
                name.endswith((".tf", ".tfvars", ".tfstate"))
                or ".tfstate." in name
                or name == ".terraform.lock.hcl"
            ):
                terraform_violations.append(str(rel))

    assert terraform_violations == [], (
        f"Terraform files/directories are forbidden in this public repo: {terraform_violations}"
    )

    gitignore = (REPO_ROOT / ".gitignore").read_text(encoding="utf-8")
    for pattern in ("terraform/", "*.tf", "*.tfvars", "*.tfstate"):
        assert pattern in gitignore, f".gitignore must exclude '{pattern}'"


# Governing: GOV-0003
def test_cloud_run_service_manifest_enforces_placeholders_sa_secrets_and_ingress() -> None:
    """GOV-0003: deploy/cloud-run-service.yaml uses placeholders, dedicated SA, secretKeyRef, internal ingress."""
    manifest_path = REPO_ROOT / "deploy" / "cloud-run-service.yaml"
    assert manifest_path.is_file(), "Missing deploy/cloud-run-service.yaml"

    raw_text = manifest_path.read_text(encoding="utf-8")
    doc = yaml.safe_load(raw_text)
    assert isinstance(doc, dict)
    assert doc.get("apiVersion") == "serving.knative.dev/v1"
    assert doc.get("kind") == "Service"

    # Internal + Cloud Load Balancing ingress
    metadata_annotations = (doc.get("metadata") or {}).get("annotations") or {}
    assert (
        metadata_annotations.get("run.googleapis.com/ingress")
        == "internal-and-cloud-load-balancing"
    )

    # Generic project placeholders
    assert "YOUR_PROJECT_ID" in raw_text, "Manifest must use YOUR_PROJECT_ID placeholders"

    pod_spec = ((doc.get("spec") or {}).get("template") or {}).get("spec") or {}
    sa_name = pod_spec.get("serviceAccountName", "")
    assert isinstance(sa_name, str) and sa_name.strip(), (
        "Cloud Run manifest must specify a dedicated serviceAccountName"
    )
    assert "-compute@developer.gserviceaccount.com" not in sa_name, (
        "Must not use the default Compute Engine service account"
    )
    assert "YOUR_PROJECT_ID" in sa_name

    containers = pod_spec.get("containers") or []
    assert len(containers) >= 1
    primary = containers[0]
    assert "YOUR_PROJECT_ID" in str(primary.get("image", ""))

    env_entries: list[dict[str, Any]] = primary.get("env") or []
    secret_refs: dict[str, dict[str, Any]] = {}
    sensitive_name_re = re.compile(r"(API_KEY|SECRET|TOKEN|PASSWORD|DATABASE_URL)", re.IGNORECASE)

    for entry in env_entries:
        name = str(entry.get("name", ""))
        value_from = entry.get("valueFrom")
        if isinstance(value_from, dict) and "secretKeyRef" in value_from:
            secret_refs[name] = value_from["secretKeyRef"]
            assert "value" not in entry, f"Secret env '{name}' must not set plaintext value"
        elif sensitive_name_re.search(name):
            raise AssertionError(
                f"Sensitive env var '{name}' in cloud-run-service.yaml must use valueFrom.secretKeyRef"
            )

    assert len(secret_refs) >= 1, (
        "Cloud Run manifest must inject secrets via valueFrom.secretKeyRef"
    )
    assert "GOOGLE_API_KEY" in secret_refs or "DATABASE_URL" in secret_refs


# Governing: GOV-0003
def test_dockerfile_enforces_nonroot_user_and_require_hashes() -> None:
    """GOV-0003: Dockerfile runs under USER nonroot and enforces pip install --require-hashes."""
    dockerfile_path = REPO_ROOT / "Dockerfile"
    assert dockerfile_path.is_file(), "Missing Dockerfile"

    raw = dockerfile_path.read_text(encoding="utf-8")
    assert re.search(r"(?m)^\s*USER\s+nonroot\s*$", raw), (
        "Dockerfile must drop privileges using 'USER nonroot'"
    )

    logical_lines = _join_backslash_continuations(raw)
    pip_install_lines = [
        line for line in logical_lines if re.search(r"\bpip3?\s+install\b", line)
    ]
    assert len(pip_install_lines) >= 1, "Dockerfile must install Python dependencies via pip install"

    for line in pip_install_lines:
        assert "--require-hashes" in line, f"Dockerfile pip install missing --require-hashes: {line}"

    assert any(
        "--no-cache-dir" in line and "--require-hashes" in line and "requirements.txt" in line
        for line in pip_install_lines
    ), "Dockerfile must run pip install --no-cache-dir --require-hashes -r requirements.txt"


# Governing: GOV-0003
def test_requirements_txt_pins_exact_versions_and_sha256_hashes() -> None:
    """GOV-0003: every requirement in requirements.txt pins == and --hash=sha256:."""
    _validate_hash_pinned_requirements(REPO_ROOT / "requirements.txt")
    dev_req = REPO_ROOT / "requirements-dev.txt"
    if dev_req.is_file():
        _validate_hash_pinned_requirements(dev_req)


# Governing: GOV-0003
def test_ci_workflow_enforces_require_hashes_and_pytest() -> None:
    """GOV-0003: every pip install in .github/workflows/ci.yml passes --require-hashes and runs pytest."""
    ci_path = REPO_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file(), "Missing .github/workflows/ci.yml"

    workflow = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(workflow, dict)

    pip_lines: list[str] = []
    saw_pytest = False
    for job in (workflow.get("jobs") or {}).values():
        for step in job.get("steps") or []:
            run_cmd = step.get("run")
            if not isinstance(run_cmd, str):
                continue
            if "pytest" in run_cmd:
                saw_pytest = True
            for logical in _join_backslash_continuations(run_cmd):
                if re.search(r"\bpip3?\s+install\b", logical):
                    pip_lines.append(logical)

    assert saw_pytest, "CI workflow must execute pytest"
    assert len(pip_lines) >= 1, "CI workflow must install dependencies via pip install"
    for line in pip_lines:
        assert "--require-hashes" in line, f"CI pip install command missing --require-hashes: {line}"


# Governing: GOV-0003
def test_public_repo_hygiene_zero_internal_identifiers_or_hardcoded_secrets() -> None:
    """GOV-0003: zero corporate URLs, emails, bug IDs, or hardcoded real API keys across all repo files."""
    # Assemble forbidden patterns dynamically so this test file never matches itself
    forbidden_patterns: list[tuple[str, re.Pattern[str]]] = [
        ("corporate_domain", re.compile("corp" + r"\.google\.com", re.IGNORECASE)),
        ("internal_g3doc", re.compile("g3doc" + r"\.corp", re.IGNORECASE)),
        ("monorepo_path", re.compile("google" + "3/", re.IGNORECASE)),
        ("corporate_email", re.compile(r"@" + "google" + r"\.com\b", re.IGNORECASE)),
        (
            "internal_go_link",
            re.compile(r"(?<![/:A-Za-z0-9_.-])" + "go" + r"/[a-z0-9][a-z0-9_-]{2,}"),
        ),
        (
            "internal_bug_or_cl_id",
            re.compile(r"(?<![/:A-Za-z0-9_.-])(?:" + "b" + "|" + "cl" + r")/\d{6,}"),
        ),
        ("google_api_key", re.compile("AIza" + r"[0-9A-Za-z_-]{35}")),
        ("openai_api_key", re.compile("sk" + r"-[A-Za-z0-9_-]{20,}")),
        ("github_pat", re.compile("ghp" + r"_[A-Za-z0-9]{20,}")),
        (
            "private_key_block",
            re.compile("-----BEGIN " + r"(?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
        ),
    ]

    violations: list[str] = []
    for path in _iter_repo_files():
        if path.suffix.lower() in BINARY_EXTENSIONS:
            continue
        try:
            content = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        rel_path = str(path.relative_to(REPO_ROOT))
        for label, pattern in forbidden_patterns:
            match = pattern.search(content)
            if match:
                violations.append(f"{rel_path} matched {label}: {match.group(0)!r}")

    assert violations == [], f"Public repo hygiene violations detected: {violations}"

    # Verify .env.example contains placeholders only (no live credentials)
    env_example = (REPO_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "placeholder" in env_example.lower()
