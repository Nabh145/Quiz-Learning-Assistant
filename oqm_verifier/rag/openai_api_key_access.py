"""Load an OpenAI API key from macOS Keychain into the current Python process."""

import os
import subprocess
import sys


KEYCHAIN_ITEM = "Agentic_AI_Engineer_OpenAI"


def load_key_from_mac_keychain(item_name):
    try:
        result = subprocess.run(
            ["/usr/bin/security", "find-generic-password", "-s", item_name, "-w"],
            capture_output=True,  # Captures stdout and stderr so the key isn't printed.
            text=True,  # Decodes the captured bytes into Python strings.
            timeout=60,
        )
    except (OSError, subprocess.TimeoutExpired):
        print("Could not read Mac Keychain. Check for a permission dialog and retry.")
        return

    key = result.stdout.strip()
    if result.returncode != 0 or not key:
        print("Key unavailable. Check the item name in Keychain Access and approve access if asked.")
        return

    # A client created later in this Python process can read the environment variable.
    os.environ["OPENAI_API_KEY"] = key
    print("OpenAI key available: True")


def ensure_openai_api_key() -> bool:
    """Reuse an existing key or load it from Keychain on macOS."""
    if os.environ.get("OPENAI_API_KEY"):
        return True
    if sys.platform != "darwin":
        print("Set OPENAI_API_KEY before running this script.", file=sys.stderr)
        return False

    load_key_from_mac_keychain(KEYCHAIN_ITEM)
    return bool(os.environ.get("OPENAI_API_KEY"))


if __name__ == "__main__":
    if os.environ.get("OPENAI_API_KEY"):
        print("OpenAI key available: True")
    elif sys.platform != "darwin":
        print("This step requires macOS.")
    else:
        load_key_from_mac_keychain(KEYCHAIN_ITEM)
