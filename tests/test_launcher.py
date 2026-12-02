"""Exercise launcher dotenv support without credentials or network requests."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


@pytest.mark.parametrize("with_env", [False, True])
def test_launcher_uses_project_env_from_any_cwd(tmp_path, with_env):
    project = tmp_path / "project with spaces"
    project.mkdir()
    launcher = project / "run"
    shutil.copy2(Path(__file__).resolve().parents[1] / "run", launcher)
    if with_env:
        (project / ".env").write_text("GEMINI_API_KEY=synthetic-file-key\n")
    binary = tmp_path / "bin"
    binary.mkdir()
    fake_uv = binary / "uv"
    fake_uv.write_text(f"#!{sys.executable}\nimport json, sys\nprint(json.dumps(sys.argv[1:]))\n")
    fake_uv.chmod(0o755)
    env = {**os.environ, "PATH": f"{binary}:{os.environ['PATH']}"}
    process = subprocess.run(
        [str(launcher), "inspect", "sentry-01-1"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    args = json.loads(process.stdout)
    assert args[-3:] == ["sentry", "inspect", "sentry-01-1"]
    assert args[args.index("--project") + 1] == str(project)
    if with_env:
        assert args[args.index("--env-file") + 1] == str(project / ".env")
    else:
        assert "--env-file" not in args


@pytest.mark.parametrize("exported", [False, True])
def test_uv_dotenv_environment_precedence(tmp_path, exported):
    uv = shutil.which("uv")
    if uv is None:
        pytest.skip("uv is required for launcher integration")
    dotenv = tmp_path / ".env"
    dotenv.write_text('GEMINI_API_KEY="synthetic-file-key"\n')
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in {"GEMINI_API_KEY", "UV_ENV_FILE", "UV_NO_ENV_FILE", "VIRTUAL_ENV"}
    }
    env["UV_CACHE_DIR"] = str(tmp_path / "cache")
    if exported:
        env["GEMINI_API_KEY"] = "synthetic-shell-key"
    expected = "synthetic-shell-key" if exported else "synthetic-file-key"
    subprocess.run(
        [
            uv,
            "run",
            "--no-project",
            "--offline",
            "--no-python-downloads",
            "--python",
            sys.executable,
            "--env-file",
            str(dotenv),
            "python",
            "-c",
            f'import os; assert os.environ["GEMINI_API_KEY"] == {expected!r}',
        ],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
