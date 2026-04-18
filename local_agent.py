"""Local machine agent — takes a natural-language task from the user and
executes it on this machine using Claude as the planner and shell/file tools
as the effectors."""

import os
import sys
import subprocess
import shutil

import anthropic
from anthropic import beta_tool


@beta_tool
def run_command(command: str) -> str:
    """Execute a shell command on the local machine and return its output.

    Use this for any task requiring shell access: file manipulation, running
    programs, querying system info, installing packages, etc.

    Args:
        command: The shell command to execute. On Windows without bash, use
            cmd/PowerShell syntax; otherwise use POSIX/bash syntax.
    """
    shell_exec = shutil.which("bash") or True
    try:
        result = subprocess.run(
            command,
            shell=True,
            executable=shell_exec if isinstance(shell_exec, str) else None,
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        return "Error: command timed out after 180 seconds."
    except Exception as e:
        return f"Error running command: {e}"

    parts = []
    if result.stdout:
        parts.append(f"STDOUT:\n{result.stdout}")
    if result.stderr:
        parts.append(f"STDERR:\n{result.stderr}")
    parts.append(f"exit_code={result.returncode}")
    return "\n".join(parts) if parts else "(no output)"


@beta_tool
def read_file(path: str) -> str:
    """Read the contents of a text file from the local filesystem.

    Args:
        path: Absolute or relative path to the file.
    """
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except Exception as e:
        return f"Error reading file: {e}"


@beta_tool
def write_file(path: str, content: str) -> str:
    """Write text content to a file, creating parent directories as needed.
    Overwrites any existing file at that path.

    Args:
        path: Where the file should be written.
        content: Text to write.
    """
    try:
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(content)
        return f"Wrote {len(content)} characters to {path}"
    except Exception as e:
        return f"Error writing file: {e}"


@beta_tool
def list_directory(path: str = ".") -> str:
    """List the contents of a directory.

    Args:
        path: Directory to list. Defaults to the current working directory.
    """
    try:
        entries = []
        for name in sorted(os.listdir(path)):
            full = os.path.join(path, name)
            kind = "DIR " if os.path.isdir(full) else "FILE"
            entries.append(f"{kind}  {name}")
        return "\n".join(entries) if entries else "(empty)"
    except Exception as e:
        return f"Error listing directory: {e}"


def build_system_prompt() -> str:
    return (
        f"You are a local machine automation assistant running on {sys.platform}.\n"
        f"Current working directory: {os.getcwd()}\n\n"
        "Complete the user's task using the available tools. Be direct and efficient:\n"
        "- Use run_command for shell operations.\n"
        "- Use read_file / write_file / list_directory for direct file access.\n"
        "- Chain multiple tool calls as needed to complete the task.\n"
        "- After the task is done, briefly confirm what you did.\n"
        "- If the request is ambiguous, make a reasonable interpretation and proceed.\n"
        "- Prefer bash syntax for shell commands when bash is available."
    )


def ensure_api_key() -> None:
    if os.environ.get("ANTHROPIC_API_KEY"):
        return
    key = input("ANTHROPIC_API_KEY not set. Paste it here: ").strip()
    if not key:
        print("API key required. Exiting.")
        sys.exit(1)
    os.environ["ANTHROPIC_API_KEY"] = key


def main() -> None:
    ensure_api_key()

    print("=" * 60)
    print("Local Machine Agent")
    print(f"cwd: {os.getcwd()}")
    print("=" * 60)

    try:
        task = input("\nWhat would you like me to do?\n> ").strip()
    except (EOFError, KeyboardInterrupt):
        print("\nCancelled.")
        return

    if not task:
        print("No task provided. Exiting.")
        return

    print("\nWorking...\n" + "-" * 60)

    client = anthropic.Anthropic()
    runner = client.beta.messages.tool_runner(
        model="claude-opus-4-7",
        max_tokens=16000,
        system=build_system_prompt(),
        tools=[run_command, read_file, write_file, list_directory],
        messages=[{"role": "user", "content": task}],
    )

    try:
        for message in runner:
            for block in message.content:
                if block.type == "text" and block.text.strip():
                    print(block.text)
                elif block.type == "tool_use":
                    print(f"[tool] {block.name}({_preview_input(block.input)})")
    except anthropic.APIError as e:
        print(f"\nAPI error: {e}")
        sys.exit(1)

    print("-" * 60 + "\nDone.")


def _preview_input(inp: dict) -> str:
    parts = []
    for k, v in inp.items():
        s = str(v).replace("\n", " ")
        if len(s) > 80:
            s = s[:77] + "..."
        parts.append(f"{k}={s!r}")
    return ", ".join(parts)


if __name__ == "__main__":
    main()
