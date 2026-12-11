import os
import shutil
import subprocess
import sys
import tempfile
import certifi
import ssl
from pathlib import Path

os.environ["SSL_CERT_FILE"] = certifi.where()
os.environ["REQUESTS_CA_BUNDLE"] = certifi.where()

BASE_DIR = Path(__file__).resolve().parent
USERNAME = "maggotwww"
REPO_NAME = "Cooling-Fan-Anomaly-Detection"
REMOTE_URL = f"https://{USERNAME}@github.com/{USERNAME}/{REPO_NAME}.git"
COMMIT_MESSAGE = "feat: initial commit, release v1.0"

GITIGNORE_PATTERNS = [
    "__pycache__/",
    ".venv/",
    "实际数据/",
    "*.log",
    "cooling-fan-main/",
    "*.zip",
]


def run(command, env=None, check=True):
    print("$ " + " ".join(command))
    result = subprocess.run(
        command,
        cwd=BASE_DIR,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if result.stdout:
        print(result.stdout.rstrip())
    if result.returncode != 0:
        if result.stderr:
            print(result.stderr.rstrip(), file=sys.stderr)
        if check:
            raise SystemExit(f"命令失败，退出码 {result.returncode}：{command[0]}")
    elif result.stderr:
        print(result.stderr.rstrip(), file=sys.stderr)
    return result


def ensure_gitignore():
    path = BASE_DIR / ".gitignore"
    lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
    missing = [pattern for pattern in GITIGNORE_PATTERNS if pattern not in lines]
    if missing:
        content = lines + ([""] if lines else []) + missing
        path.write_text("\n".join(content).rstrip() + "\n", encoding="utf-8")
        print(f".gitignore 已写入，新增规则：{', '.join(missing)}")
    else:
        print(".gitignore 已包含全部安全过滤规则")


def find_git():
    for candidate in (r"C:\Program Files\Git\cmd\git.exe", r"C:\Program Files\Git\bin\git.exe"):
        if os.path.isfile(candidate):
            os.environ["PATH"] = os.path.dirname(candidate) + os.pathsep + os.environ.get("PATH", "")
            return candidate
    return shutil.which("git")


def ensure_git():
    git = find_git()
    if git:
        return git
    print("未检测到 Git，正在通过 winget 安装...")
    run([
        "winget", "install", "--id", "Git.Git", "-e", "--source", "winget",
        "--accept-package-agreements", "--accept-source-agreements", "--silent",
    ], check=False)
    git = find_git()
    if git:
        return git
    raise SystemExit("Git 安装后仍不可用，请重启终端后重试")


def make_askpass():
    folder = Path(tempfile.mkdtemp(prefix="fan_git_askpass_"))
    helper = folder / "askpass.py"
    helper.write_text(
        "import os\n"
        "import sys\n"
        "prompt = sys.argv[1] if len(sys.argv) > 1 else ''\n"
        "if 'username' in prompt.lower():\n"
        "    print('maggotwww')\n"
        "else:\n"
        "    print(os.environ['GITHUB_TOKEN'])\n",
        encoding="utf-8",
    )
    launcher = folder / "askpass.cmd"
    launcher.write_text(
        "@echo off\r\n"
        f'"{sys.executable}" "{helper}" "%~1"\r\n',
        encoding="ascii",
    )
    return folder, launcher


def push(git, token):
    folder, launcher = make_askpass()
    env = os.environ.copy()
    env["GITHUB_TOKEN"] = token
    env["GIT_ASKPASS"] = str(launcher)
    env["GIT_TERMINAL_PROMPT"] = "0"
    try:
        run([git, "-c", "http.schannelCheckRevoke=false", "push", "-u", "origin", "main"], env=env)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def main():
    token = os.environ.get("GITHUB_TOKEN")
    if not token:
        raise SystemExit("请先设置环境变量 GITHUB_TOKEN；Token 不能写入脚本或仓库。")

    git = ensure_git()
    ensure_gitignore()

    run([git, "init"])
    run([git, "add", "."])
    status = run([git, "status", "--porcelain"])
    if status.stdout.strip():
        run([
            git, "-c", "user.name=maggotwww",
            "-c", "user.email=maggotwww@users.noreply.github.com",
            "commit", "-m", COMMIT_MESSAGE,
        ])
    else:
        print("工作区无待提交改动，跳过 commit")
    run([git, "branch", "-M", "main"])

    remotes = subprocess.run(
        [git, "remote"], cwd=BASE_DIR, text=True,
        encoding="utf-8", errors="replace",
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    ).stdout.split()
    if "origin" in remotes:
        run([git, "remote", "set-url", "origin", REMOTE_URL])
    else:
        run([git, "remote", "add", "origin", REMOTE_URL])

    push(git, token)
    print(f"推送完成：https://github.com/{USERNAME}/{REPO_NAME}")


if __name__ == "__main__":
    main()
