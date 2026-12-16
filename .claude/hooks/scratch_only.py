#!/usr/bin/env python3
"""PreToolUse hook: allow Claude's file-writing tools only in its session scratchpads.

Exit 0 = allow, exit 2 = block. Any unexpected error also blocks (fails closed).
"""
import json
import os
import sys


def allowed_roots():
    roots = [os.path.expanduser("~/.claude/plans")]  # plan files
    if hasattr(os, "getuid"):  # Linux/macOS: Claude's per-user scratchpad root
        roots.append(f"/tmp/claude-{os.getuid()}")
    return [os.path.realpath(r) for r in roots]


def main():
    data = json.load(sys.stdin)
    ti = data.get("tool_input") or {}
    target = ti.get("file_path") or ti.get("notebook_path")
    if not target:
        return 0  # not a file-writing call

    cwd = data.get("cwd") or os.getcwd()
    path = os.path.realpath(os.path.join(cwd, os.path.expanduser(target)))
    roots = allowed_roots()
    if any(path == r or path.startswith(r + os.sep) for r in roots):
        return 0

    print(
        "Blocked by .claude/hooks/scratch_only.py: file writes are only allowed "
        f"under {', '.join(roots)} (got {path})",
        file=sys.stderr,
    )
    return 2


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # fail closed
        print(f"Blocked: scratch_only hook failed ({exc!r})", file=sys.stderr)
        sys.exit(2)
