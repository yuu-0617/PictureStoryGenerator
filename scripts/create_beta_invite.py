"""Create a private-beta invitation code for one or more households."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.services.account_service import AccountService  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Create a time-limited private-beta invitation."
    )
    parser.add_argument(
        "--label",
        required=True,
        help="Internal label, for example family-sato or cohort-01.",
    )
    parser.add_argument(
        "--max-uses",
        type=int,
        default=1,
        help="Maximum registrations allowed for this code (default: 1).",
    )
    parser.add_argument(
        "--expires-days",
        type=int,
        default=14,
        help="Days until the code expires (default: 14).",
    )
    parser.add_argument(
        "--database",
        type=Path,
        # サーバーと同じ場所を使う（Render では APP_DATA_DIR=/var/data）
        default=Path(os.getenv("APP_DATA_DIR", str(PROJECT_ROOT / "data"))) / "app.db",
        help="Path to the application SQLite database (default: $APP_DATA_DIR/app.db).",
    )
    args = parser.parse_args()

    service = AccountService(args.database)
    invite = service.create_invite(
        label=args.label,
        max_uses=args.max_uses,
        expires_days=args.expires_days,
    )
    print("Private beta invitation created")
    print(f"Label:      {invite['label']}")
    print(f"Code:       {invite['code']}")
    print(f"Max uses:   {invite['max_uses']}")
    print(f"Expires at: {invite['expires_at']}")
    print("Share the code only with the intended household.")


if __name__ == "__main__":
    main()
