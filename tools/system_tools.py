import re
import subprocess

from langchain_core.tools import tool


TIMEOUT = 15

# Process names that should stay running. Quitting them
# would disrupt the desktop session.
PROTECTED_PROCESSES = {
    "windowserver",
    "loginwindow",
    "kernel_task",
    "launchd",
    "syspolicyd",
    "securityd",
    "coreaudiod",
    "system events",
    "dock",
}

# Spoken names mapped to the macOS application name.
APP_ALIASES = {
    "chrome": "Google Chrome",
    "google chrome": "Google Chrome",
    "safari": "Safari",
    "firefox": "Firefox",
    "edge": "Microsoft Edge",
    "notes": "Notes",
    "finder": "Finder",
    "terminal": "Terminal",
    "iterm": "iTerm",
    "spotify": "Spotify",
    "music": "Music",
    "mail": "Mail",
    "messages": "Messages",
    "calendar": "Calendar",
    "photos": "Photos",
    "preview": "Preview",
    "textedit": "TextEdit",
    "text edit": "TextEdit",
    "vscode": "Visual Studio Code",
    "vs code": "Visual Studio Code",
    "visual studio code": "Visual Studio Code",
    "code": "Visual Studio Code",
    "cursor": "Cursor",
    "slack": "Slack",
    "discord": "Discord",
    "zoom": "zoom.us",
    "whatsapp": "WhatsApp",
}

APP_NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 .+'()-]{0,79}$")


def normalize_app_name(name: str) -> str:
    cleaned = " ".join(name.strip().split())
    if not cleaned or not APP_NAME_PATTERN.fullmatch(cleaned):
        raise ValueError(
            "Use a plain application name such as Safari or Notes."
        )
    return APP_ALIASES.get(cleaned.casefold(), cleaned)


def run_command(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        check=False,
    )


def list_visible_processes() -> list[str]:
    completed = run_command(
        [
            "osascript",
            "-e",
            (
                'tell application "System Events" to get name of '
                "(processes whose background only is false)"
            ),
        ]
    )

    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        raise RuntimeError(detail or "Could not list running applications.")

    names = [
        name.strip()
        for name in completed.stdout.split(",")
        if name.strip()
    ]
    return names


def match_running_process(name: str, processes: list[str]) -> str | None:
    target = name.casefold()

    for process in processes:
        if process.casefold() == target:
            return process

    partial = [
        process
        for process in processes
        if target in process.casefold() or process.casefold() in target
    ]

    if len(partial) == 1:
        return partial[0]

    return None


def quit_process(process_name: str) -> str:
    if '"' in process_name or "\\" in process_name:
        return f"Refusing to close an unsafe process name: {process_name}"

    if process_name.casefold() in PROTECTED_PROCESSES:
        return f"{process_name} is a system process and was left running."

    bundle = run_command(
        [
            "osascript",
            "-e",
            (
                'tell application "System Events" to '
                f'bundle identifier of process "{process_name}"'
            ),
        ]
    )
    bundle_id = bundle.stdout.strip()

    if bundle.returncode == 0 and re.fullmatch(r"[A-Za-z0-9.-]+", bundle_id):
        quit_command = [
            "osascript",
            "-e",
            f'tell application id "{bundle_id}" to quit',
        ]
    else:
        quit_command = [
            "osascript",
            "-e",
            f'tell application "{process_name}" to quit',
        ]

    completed = run_command(quit_command)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout).strip()
        return f"Could not close {process_name}: {detail or 'quit failed'}"

    return f"Closed {process_name}."


@tool
def list_applications_tool() -> str:
    """List applications currently open on this Mac."""
    try:
        processes = list_visible_processes()
        if not processes:
            return "No visible applications are running."
        return "Running applications: " + ", ".join(processes)
    except Exception as exc:
        return f"Could not list applications: {exc}"


@tool
def open_application_tool(application_name: str) -> str:
    """Open a macOS application by its name, such as Safari or Notes."""
    try:
        name = normalize_app_name(application_name)
        completed = run_command(["open", "-a", name])

        if completed.returncode != 0:
            detail = (completed.stderr or completed.stdout).strip()
            return f"Could not open {name}: {detail or 'open failed'}"

        return f"Opened {name}."
    except Exception as exc:
        return f"Could not open the application: {exc}"


@tool
def close_application_tool(application_name: str) -> str:
    """Quit a running macOS application by its name.

    This sends a normal quit request. It does not force-kill
    the process.
    """
    try:
        name = normalize_app_name(application_name)
        processes = list_visible_processes()
        match = match_running_process(name, processes)

        if match is None:
            partial = [
                process
                for process in processes
                if name.casefold() in process.casefold()
            ]
            if len(partial) > 1:
                return (
                    f"Several applications match {name}: "
                    + ", ".join(partial)
                    + ". Ask which one to close."
                )
            return f"{name} is not running."

        return quit_process(match)
    except Exception as exc:
        return f"Could not close the application: {exc}"


SYSTEM_TOOLS = [
    list_applications_tool,
    open_application_tool,
    close_application_tool,
]
