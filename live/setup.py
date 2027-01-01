"""Make the lab's keys: one random file per job, kept out of Git. Run it once."""

import secrets
from pathlib import Path

FOLDER = Path(__file__).parent / "secrets"
KEYS = {
    "read": "look at real servers",
    "act": "change real servers (guard only)",
    "twin": "change spare servers",
    "propose": "propose fixes",
    "operator": "approve fixes",
}


def main() -> None:
    """Create every key that doesn't exist yet."""
    FOLDER.mkdir(mode=0o700, exist_ok=True)
    for name, job in KEYS.items():
        path = FOLDER / name
        if path.exists():
            print(f"{name}: already there")
            continue
        path.write_text(secrets.token_hex(32))
        # Containers run as another user and must be able to read it; the folder keeps others out.
        path.chmod(0o644)
        print(f"{name}: made, to {job}")


if __name__ == "__main__":
    main()
