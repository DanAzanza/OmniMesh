"""Cross-Platform Git Hook Installer for OmniMesh Two-Tier Local CI.

Installs or removes a managed `.git/hooks/pre-push` script with strict LF line
endings that runs `scripts/verify_ci.py --require-blender` before every push.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

HOOK_MARKER = "# managed-by: omnimesh-install-git-hooks"
HOOK_FILENAME = "pre-push"

PRE_PUSH_SCRIPT = f"""#!/bin/sh
{HOOK_MARKER}
set -eu

REPO_ROOT="$(git rev-parse --show-toplevel)"

if [ -x "$REPO_ROOT/.venv/Scripts/python.exe" ]; then
    PYTHON_BIN="$REPO_ROOT/.venv/Scripts/python.exe"
elif [ -x "$REPO_ROOT/.venv/bin/python" ]; then
    PYTHON_BIN="$REPO_ROOT/.venv/bin/python"
elif command -v python >/dev/null 2>&1; then
    PYTHON_BIN="python"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="python3"
else
    echo "[ERROR] [pre-push] Could not locate Python interpreter to run verify_ci.py." >&2
    exit 1
fi

if ! "$PYTHON_BIN" "$REPO_ROOT/scripts/verify_ci.py" --require-blender; then
    echo "" >&2
    echo "[FAIL] [pre-push] Full dual-runtime CI gate failed. Push aborted." >&2
    echo "[HINT] Fix the reported failures above. Use 'git push --no-verify' only for emergencies." >&2
    exit 1
fi
"""


def resolve_hooks_dir(repo_root: Path) -> Path:
    """Resolve the repository's Git hooks directory, supporting linked worktrees."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--git-path", "hooks"],
            cwd=repo_root,
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode == 0 and res.stdout.strip():
            hooks_path = Path(res.stdout.strip())
            if not hooks_path.is_absolute():
                hooks_path = repo_root / hooks_path
            return hooks_path
    except OSError:
        pass

    dot_git = repo_root / ".git"
    if dot_git.is_dir():
        return dot_git / "hooks"
    raise FileNotFoundError(f"Could not locate Git hooks directory under '{repo_root}'.")


def _is_managed_hook(hook_path: Path) -> bool:
    return hook_path.is_file() and HOOK_MARKER in hook_path.read_text(encoding="utf-8", errors="replace")


def install_pre_push_hook(repo_root: Path, *, force: bool = False) -> Path:
    """Install the managed LF-encoded pre-push hook, protecting unmanaged custom hooks."""
    hooks_dir = resolve_hooks_dir(repo_root)
    hooks_dir.mkdir(parents=True, exist_ok=True)
    hook_path = hooks_dir / HOOK_FILENAME

    if hook_path.exists() and not _is_managed_hook(hook_path) and not force:
        raise FileExistsError(
            f"Refusing to overwrite unmanaged hook at '{hook_path}'. "
            "Re-run with --force to replace it or remove it manually."
        )

    with hook_path.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(PRE_PUSH_SCRIPT)

    if os.name != "nt":
        hook_path.chmod(0o755)

    return hook_path


def uninstall_pre_push_hook(repo_root: Path) -> bool:
    """Remove the pre-push hook only if it is managed by OmniMesh."""
    hook_path = resolve_hooks_dir(repo_root) / HOOK_FILENAME
    if not hook_path.exists():
        return False
    if not _is_managed_hook(hook_path):
        raise PermissionError(f"Refusing to remove unmanaged hook at '{hook_path}'. Missing marker '{HOOK_MARKER}'.")
    hook_path.unlink()
    return True


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Install or uninstall OmniMesh's managed pre-push Git hook.")
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--force",
        action="store_true",
        help="Overwrite an existing unmanaged pre-push hook.",
    )
    group.add_argument(
        "--uninstall",
        action="store_true",
        help="Remove the pre-push hook if managed by OmniMesh.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None, *, repo_root_override: Path | None = None) -> int:
    """CLI entrypoint for managing the OmniMesh pre-push Git hook."""
    args = _parse_args(argv)
    repo_root = repo_root_override or Path(__file__).resolve().parent.parent

    try:
        if args.uninstall:
            removed = uninstall_pre_push_hook(repo_root)
            if removed:
                print(f"[PASS] Removed managed {HOOK_FILENAME} hook.")
            else:
                print(f"[INFO] No {HOOK_FILENAME} hook found to remove.")
            return 0

        hook_path = install_pre_push_hook(repo_root, force=args.force)
        print(f"[PASS] Installed managed {HOOK_FILENAME} hook at: {hook_path}")
        return 0
    except (FileExistsError, FileNotFoundError, PermissionError, OSError) as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
