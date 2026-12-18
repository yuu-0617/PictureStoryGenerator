import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_invite_script_uses_app_data_dir(tmp_path):
    env = {"APP_DATA_DIR": str(tmp_path), "PATH": "/usr/bin:/bin"}
    result = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "create_beta_invite.py"),
         "--label", "t", "--max-uses", "1", "--expires-days", "1"],
        env=env, capture_output=True, text=True, cwd=ROOT,
    )
    assert result.returncode == 0, result.stderr
    # サーバーと同じ場所に作られる（以前は /app/data に作られて、本番で使えなかった）
    assert (tmp_path / "app.db").exists()
