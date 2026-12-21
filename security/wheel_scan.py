#!/usr/bin/env python3
"""Check that RustyLab wheels hold nothing unexpected and cannot reach the network.

RustyLab works entirely offline, so a wheel has no reason to contain networking
code. For every wheel, on every platform, this script verifies that:

1. it contains only the files a RustyLab wheel should: no `.pth` file, script,
   entry point or second binary, all of which can run code by themselves;
2. its Python files are the ones in the matching `vX.Y.Z` tag, and they import
   only the modules listed in PYTHON_IMPORTS;
3. its compiled library names no operating system function that opens a
   connection or starts a program, and no system library outside LIBRARIES; and
4. every web address inside the compiled library is on a host that the tagged
   source cites too, or that is listed in URL_HOSTS.

The wheels are only read, never installed or run, so code that deliberately
hides the names it uses can get past this.

Usage:
    python3 security/wheel_scan.py dist/*.whl       # scan files before uploading them
    python3 security/wheel_scan.py --download DIR   # fetch the newest release's wheels, then scan
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import pathlib
import re
import subprocess
import sys
import urllib.request
import zipfile
import zlib

from pypi_integrity import PYPI_URL, USER_AGENT

ROOT = pathlib.Path(__file__).resolve().parent.parent
WHEEL_NAME = re.compile(r"^rustylab-(\d+\.\d+\.\d+)-[\w.]+-[\w.]+-[\w.]+\.whl$")
NATIVE = {"rustylab/rustylab.abi3.so", "rustylab/rustylab.pyd"}
METADATA = re.compile(
    r"^rustylab-[\d.]+\.dist-info/"
    r"(METADATA|WHEEL|RECORD|licenses/LICENSE|sboms/rustylab\.cyclonedx\.json)$"
)

# Extending any of the lists below is a decision to let RustyLab do something
# new, so it deserves the same review as a change to the code itself.
PYTHON_IMPORTS = {
    "__future__", "collections", "operator", "pathlib", "polars", "re", "sys", "typing",
}
PYTHON_CALLS = {"__import__", "compile", "eval", "exec"}

# Names of imported functions are stored as NUL-terminated text in Linux, Windows
# and macOS binaries alike, and so are names looked up at runtime with `dlsym`.
# `LoadLibraryA` is left out on purpose: Rust's standard library uses it on
# Windows to load dbghelp.dll for backtraces. LIBRARIES covers what it may load.
NETWORK = """
    socket socketpair connect connectx bind listen accept accept4 send sendto sendmsg
    sendmmsg recv recvfrom recvmsg recvmmsg getaddrinfo getnameinfo gethostbyname
    gethostbyname_r gethostbyname2 res_query res_search io_uring_setup
"""
PROCESS = """
    execl execlp execle execv execve execvp execvpe fexecve posix_spawn posix_spawnp
    pidfd_spawn pidfd_spawnp fork vfork system popen dlopen dlmopen memfd_create ptrace
    CreateProcessA CreateProcessW CreateRemoteThread ShellExecuteA ShellExecuteW
    ShellExecuteExW WinExec WriteProcessMemory NSLinkModule
"""
FORBIDDEN = re.compile(
    rb"(?<![\w.$])_{0,2}("
    + "|".join((NETWORK + PROCESS).split()).encode()
    + rb")(?:\$[A-Z0-9_$]+)?\0"
)

LIBRARY = re.compile(
    rb"(?<![\w./@+-])"
    rb"([\w./@+-]+\.(?:dll|dylib|so(?:\.\d+)*)|/System/Library/[\w./-]+)\0",
    re.IGNORECASE,
)
LIBRARIES = re.compile(
    r"(ld-linux-(x86-64|aarch64)\.so\.\d|lib(c|dl|gcc_s|m|pthread|rt)\.so\.\d"
    r"|/usr/lib/lib(System\.B|iconv\.2)\.dylib"
    r"|/System/Library/Frameworks/(CoreFoundation|IOKit)\.framework/Versions/A/\w+"
    r"|(@rpath/)?(lib)?rustylab(\.rustylab)?\.(abi3\.so|dylib|dll)"
    r"|(kernel32|ntdll|bcryptprimitives|dbghelp|python3|vcruntime140(_1)?)\.dll"
    r"|api-ms-win-(core-synch|crt-(heap|math|runtime|string))-l1-\d-\d\.dll)",
    re.IGNORECASE,
)

URL = re.compile(rb"\b(?:https?|wss?|ftp)://([\w.-]+)", re.IGNORECASE)
# Hosts that only dependencies mention. Those cited in `src/`, such as the references
# in docstrings, are read from the tag and need no entry here.
URL_HOSTS = {"docs.rs", "github.com"}


def git(*arguments: str) -> bytes:
    return subprocess.run(
        ["git", "-C", str(ROOT), *arguments], capture_output=True, check=True
    ).stdout


def hosts_in(content: bytes) -> set[str]:
    """The host of every web address in `content`."""
    return {match.group(1).decode().lower().rstrip(".") for match in URL.finditer(content)}


def python_files_at(tag: str) -> dict[str, bytes]:
    """The Python layer as committed under `tag`, keyed by its path in the wheel."""
    paths = git("ls-tree", "-r", "--name-only", tag, "python/rustylab").decode().split("\n")
    return {
        path.removeprefix("python/"): git("show", f"{tag}:{path}")
        for path in paths
        if path.endswith(".py")
    }


def python_problems(name: str, source: bytes) -> list[str]:
    """Imports outside PYTHON_IMPORTS, and calls that run text as code."""
    problems: list[str] = []
    for node in ast.walk(ast.parse(source, name)):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            modules = [node.module or ""]
        elif isinstance(node, ast.Name) and node.id in PYTHON_CALLS:
            problems.append(f"{name}:{node.lineno}: uses {node.id}")
        problems.extend(
            f"{name}:{node.lineno}: imports {module}"
            for module in modules
            if module.split(".")[0] not in PYTHON_IMPORTS
        )
    return problems


def native_problems(name: str, binary: bytes, known_hosts: set[str]) -> list[str]:
    """Functions, libraries and hosts the compiled library should not mention."""
    functions = {match.group(1).decode() for match in FORBIDDEN.finditer(binary)}
    libraries = {match.group(1).decode() for match in LIBRARY.finditer(binary)}
    return (
        [f"{name}: names the system function {item}" for item in sorted(functions)]
        + [
            f"{name}: names the library {item}"
            for item in sorted(libraries)
            if not LIBRARIES.fullmatch(item)
        ]
        + [f"{name}: holds an address on {item}" for item in sorted(hosts_in(binary) - known_hosts)]
    )


def scan(wheel: pathlib.Path) -> list[str]:
    """Everything unexpected about one wheel; an empty list means it passed."""
    if not (match := WHEEL_NAME.match(wheel.name)):
        return ["not named like a RustyLab wheel"]
    tag = f"v{match.group(1)}"
    try:
        expected = python_files_at(tag)
        known_hosts = URL_HOSTS | hosts_in(git("grep", "-hI", "://", tag, "--", "src"))
    except subprocess.CalledProcessError:
        return [f"there is no {tag} tag in this repository to compare it against"]

    problems: list[str] = []
    with zipfile.ZipFile(wheel) as archive:
        names = [entry.filename for entry in archive.infolist() if not entry.is_dir()]
        if len(names) != len(set(names)):
            problems.append("lists the same file more than once")
        if len(NATIVE.intersection(names)) != 1:
            problems.append("does not hold exactly one compiled library")
        problems.extend(f"{name}: missing" for name in sorted(expected.keys() - set(names)))

        for name in sorted(set(names)):
            if name in expected:
                # Wheels built on Windows carry CRLF line endings.
                source = archive.read(name).replace(b"\r\n", b"\n")
                if source != expected[name].replace(b"\r\n", b"\n"):
                    problems.append(f"{name}: differs from {tag}")
                problems.extend(python_problems(name, source))
            elif name in NATIVE:
                problems.extend(native_problems(name, archive.read(name), known_hosts))
            elif not METADATA.match(name):
                problems.append(f"{name}: has no place in a RustyLab wheel")
    return problems


def download(folder: pathlib.Path) -> list[pathlib.Path]:
    """Save every wheel of the newest release on PyPI to `folder`."""

    def fetch(url: str) -> bytes:
        request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        with urllib.request.urlopen(request, timeout=120) as response:
            return response.read()

    folder.mkdir(parents=True, exist_ok=True)
    wheels: list[pathlib.Path] = []
    for file in json.loads(fetch(PYPI_URL))["urls"]:
        if file["packagetype"] != "bdist_wheel":
            continue
        content = fetch(file["url"])
        if hashlib.sha256(content).hexdigest() != file["digests"]["sha256"]:
            sys.exit(f"FAIL: {file['filename']}: download does not match PyPI's SHA-256")
        path = folder / pathlib.PurePath(file["filename"]).name
        path.write_bytes(content)
        wheels.append(path)
    return sorted(wheels)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("wheels", nargs="*", type=pathlib.Path, help="wheels to scan")
    parser.add_argument(
        "--download",
        metavar="DIR",
        type=pathlib.Path,
        help="save the newest release's wheels from PyPI to DIR and scan them too",
    )
    arguments = parser.parse_args()

    wheels = list(arguments.wheels)
    if arguments.download:
        wheels += download(arguments.download)
    if not wheels:
        print("FAIL: there are no wheels to scan")
        return 1

    failed = False
    for wheel in wheels:
        try:
            problems = scan(wheel)
        except (zipfile.BadZipFile, zlib.error):
            problems = ["cannot be read: the file is damaged or incomplete"]
        failed |= bool(problems)
        print(f"{'FAIL' if problems else 'OK'}: {wheel.name}")
        for problem in problems:
            print(f"    {problem}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
