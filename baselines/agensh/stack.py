"""Agensh's single-node Compose stack as plain processes on one node, without Docker.

Services keep their Compose roles, ports and environment; only the plumbing changes:
  - MySQL 8.4, Gitea 1.22.6 and Mattermost 10.6 are the official arm64 builds, run as host processes;
    board-service, secret-service, the egress proxy and bootstrap are Agensh's own code, unchanged.
  - Each worker runs in the task's cleanroom image (the arm64 rebuild of task_cleanroom_v6, which upstream's
    worker image is built on), laid out like the worker image: /opt/omcgitea, /opt/data, /work, the agent
    runtime (node, Copilot CLI, the MCP servers) bound in from the host, the image's own toolchain and
    /opt/pbench/executable. Upstream's worker layer adds ca-certificates curl git jq gettext-base
    openssh-client sudo procps; the image has all but gettext-base, whose envsubst (jammy arm64,
    0.21-4ubuntu4) is bound in. Each worker has its own network namespace in which only gitea, mattermost,
    board-service and egress-proxy are reachable (netns_relay.py), so workers are offline as in the pack's
    network=offline mode, and its own PID namespace, so the ACP bridge's sweep of its user's processes at
    shutdown stays inside the worker.
  - Each mini-router is a bwrap sandbox on the host network that only adds its Compose mount
    (/opt/data/home/group-messages).
Everything lives under RUN (node-local disk): unix sockets need short local paths and MySQL/Gitea stay off NFS.
"""
import json
import os
import secrets
import shutil
import signal
import socket
import string
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
AGENSH = Path(os.environ.get("AGENSH_ROOT_DIR", HERE.parent / "upstream" / "agensh"))
TOOLS = Path(os.environ.get("EXT_TOOLS", HERE.parent / "tools"))
# Copilot's provider API: "responses" as in Agensh's own runs, or "completions" (Copilot's default for BYOK models),
# which gives Copilot the plain chat history to count and compact.
WIRE_API = os.environ.get("COPILOT_WIRE_API", "responses")
PYENV = Path(os.environ.get("EXT_PYENV", sys.prefix))
BWRAP = os.environ.get("BWRAP", "bwrap")
APPTAINER = os.environ.get("APPTAINER") or shutil.which("apptainer") or "apptainer"
ENVSUBST = TOOLS / "jammy-gettext" / "envsubst"
NODE_DIR = TOOLS / "node-v22.14.0-linux-arm64"
PY = str(PYENV / "bin" / "python")

ORG = "pbench"
PORTS = dict(mysql=3306, gitea=3000, mattermost=8065, board=8660, secret=8650, egress=4180)
ROUTER_PORT_BASE = 8700
SANDBOX_SERVICES = dict(gitea=PORTS["gitea"], mattermost=PORTS["mattermost"], **{"board-service": PORTS["board"]},
                        **{"egress-proxy": PORTS["egress"]})


def password(n):
    return "".join(secrets.choice(string.ascii_letters + string.digits) for _ in range(n))


def wait_for(check, what, timeout=300, proc=None):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{what}: process exited with {proc.returncode}")
        try:
            if check():
                return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError(f"{what}: not ready after {timeout}s")


def http_ok(url):
    with urllib.request.urlopen(url, timeout=5) as response:
        return response.status < 400


def port_open(port):
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def write_profile(path, run_dir, workers, harness_config):
    """The .env.<profile> file team_run reads, with Compose's keys and the stack's real ports."""
    values = dict(
        ORG_NAME=ORG, PROFILE=path.name.removeprefix(".env."), EDGE_HTTP_PORT=PORTS["gitea"],
        EDGE_MM_PORT=PORTS["mattermost"], EDGE_DOMAIN="localhost",
        MATTERMOST_SITE_URL=f"http://mattermost:{PORTS['mattermost']}", DATA_ROOT=f"{run_dir}/data",
        GITEA_ADMIN_USER="chairman", GITEA_ADMIN_PASSWORD=password(22), MYSQL_ROOT_PASSWORD=password(40),
        MYSQL_PASSWORD=password(40), SECRET_SERVICE_INTERNAL_AUTH=password(48), MATTERMOST_ADMIN_USER="mmadmin",
        MATTERMOST_ADMIN_PASSWORD=password(23), ANTHROPIC_BASE_URL=f"http://egress-proxy:{PORTS['egress']}",
        AGENT_HARNESS="copilot", HARNESS_CONFIG=str(harness_config), AGENSH_WORKERS=workers, REPOS="main",
        MINI_ROUTER_STUCK_MS=1200000, AGENT_IMAGE="local-bwrap", AGENSH_ORCHESTRATOR="compose")
    config = json.loads(Path(harness_config).read_text())
    values.update(HARNESS_VERSION=config["version"], LLM_MODEL=config["model"],
                  REASONING_EFFORT=config["reasoning_effort"], PROMPT_TOKENS=config["prompt_tokens"],
                  OUTPUT_TOKENS=config["output_tokens"] or "", TOOL_OUTPUT_BYTES=config["tool_output_bytes"],
                  COMPACT_FRACTION=config["compact_fraction"] or "", ANTHROPIC_MODEL=config["model"],
                  COPILOT_CLI_VERSION=config["version"], COPILOT_PROVIDER_WIRE_API=WIRE_API,
                  COPILOT_PROVIDER_TYPE="openai")
    path.write_text("".join(f"{k}={v}\n" for k, v in values.items()))
    path.chmod(0o600)
    return {k: str(v) for k, v in values.items()}


class Stack:
    def __init__(self, values, run_dir, logs, image, upstream):
        self.v = values
        self.run_dir = Path(run_dir)
        self.data = Path(values["DATA_ROOT"]) / values["PROFILE"]
        self.logs = Path(logs)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.image = image
        self.upstream = upstream  # our Qwen proxy, behind Agensh's egress proxy
        self.procs = {}
        self.workers = int(values["AGENSH_WORKERS"])
        self.agents = [f"{ORG}-worker{i}" for i in range(1, self.workers + 1)]

    # ------------------------------------------------------------ processes
    def spawn(self, name, argv, env=None, cwd=None):
        log = open(self.logs / f"{name}.log", "ab")
        merged = dict(os.environ, **(env or {}))
        proc = subprocess.Popen([str(a) for a in argv], env=merged, cwd=cwd, stdout=log, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        self.procs[name] = proc
        return proc

    def stop(self, names, grace=30, sig=signal.SIGTERM):
        live = [(n, self.procs[n]) for n in names if n in self.procs and self.procs[n].poll() is None]
        for _, proc in live:
            try:
                os.killpg(proc.pid, sig)
            except ProcessLookupError:
                pass
        deadline = time.time() + grace
        for name, proc in live:
            try:
                proc.wait(timeout=max(0.1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()

    def mysql_cli(self, sql, database=None, user="root"):
        password = self.v["MYSQL_ROOT_PASSWORD"] if user == "root" else self.v["MYSQL_PASSWORD"]
        argv = [TOOLS / "mysql/bin/mysql", "-N", "-B", f"--socket={self.run_dir}/mysql.sock", f"-u{user}",
                f"-p{password}"] + (["-D", database] if database else []) + ["-e", sql]
        result = subprocess.run([str(a) for a in argv], capture_output=True, text=True)
        return result.returncode, result.stdout

    # ------------------------------------------------------------ infrastructure
    def start_mysql(self):
        datadir = self.data / "mysql"
        base = TOOLS / "mysql"
        common = [f"--basedir={base}", f"--datadir={datadir}"]
        if not datadir.exists():
            datadir.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run([str(base / "bin/mysqld"), "--no-defaults", *common, "--initialize-insecure"],
                           check=True, capture_output=True)
            fresh = True
        else:
            fresh = False
        proc = self.spawn("mysql", [base / "bin/mysqld", "--no-defaults", *common,
                                    f"--socket={self.run_dir}/mysql.sock", f"--port={PORTS['mysql']}",
                                    "--bind-address=127.0.0.1", "--mysqlx=OFF", "--innodb-use-native-aio=0",
                                    "--max-connections=1000", "--innodb-buffer-pool-size=134217728",
                                    f"--pid-file={self.run_dir}/mysql.pid", f"--log-error={self.logs}/mysql-error.log"])
        wait_for(lambda: Path(f"{self.run_dir}/mysql.sock").exists() and port_open(PORTS["mysql"]), "mysql", proc=proc)
        if fresh:
            # What the official image's entrypoint does with MYSQL_DATABASE/USER/PASSWORD and initdb.d.
            argv = [str(base / "bin/mysql"), f"--socket={self.run_dir}/mysql.sock", "-uroot"]
            setup = (f"CREATE DATABASE omcgitea; CREATE USER 'omcgitea'@'%' IDENTIFIED BY '{self.v['MYSQL_PASSWORD']}';"
                     "GRANT ALL ON omcgitea.* TO 'omcgitea'@'%';"
                     f"ALTER USER 'root'@'localhost' IDENTIFIED BY '{self.v['MYSQL_ROOT_PASSWORD']}'; FLUSH PRIVILEGES;")
            subprocess.run(argv + ["-e", setup], check=True)
            for script in sorted((AGENSH / "mini-router/sql").glob("*.sql")):
                code, out = self.mysql_cli(script.read_text(), database="omcgitea")
                if code != 0:
                    raise RuntimeError(f"mysql init {script.name} failed: {out}")

    def start_gitea(self):
        root = self.data / "gitea"
        conf = root / "conf/app.ini"
        conf.parent.mkdir(parents=True, exist_ok=True)
        if not conf.exists():
            secret = subprocess.run([str(TOOLS / "gitea"), "generate", "secret", "INTERNAL_TOKEN"],
                                    capture_output=True, text=True, check=True).stdout.strip()
            conf.write_text(f"""APP_NAME = Gitea
RUN_USER = {os.environ.get('USER', 'nobody')}
WORK_PATH = {root}
[server]
PROTOCOL = http
HTTP_ADDR = 127.0.0.1
HTTP_PORT = {PORTS['gitea']}
DOMAIN = gitea
ROOT_URL = http://gitea:{PORTS['gitea']}/
DISABLE_SSH = true
APP_DATA_PATH = {root}/data
LFS_START_SERVER = false
[database]
DB_TYPE = sqlite3
PATH = {root}/data/gitea.db
SQLITE_JOURNAL_MODE = WAL
MAX_OPEN_CONNS = 100
MAX_IDLE_CONNS = 20
CONN_MAX_LIFETIME = 3600s
[repository]
ROOT = {root}/git/repositories
[security]
INSTALL_LOCK = true
INTERNAL_TOKEN = {secret}
SECRET_KEY = {password(48)}
[service]
DISABLE_REGISTRATION = true
REQUIRE_SIGNIN_VIEW = false
AUTO_WATCH_ON_CHANGES = false
AUTO_WATCH_NEW_REPOS = false
[actions]
ENABLED = true
DEFAULT_ACTIONS_URL = github
[log]
LEVEL = Info
ROOT_PATH = {root}/log
[oauth2]
JWT_SECRET = {password(43)}
""")
        env = dict(GITEA_WORK_DIR=str(root), GITEA_CUSTOM=str(root / "custom"), HOME=str(root))
        subprocess.run([str(TOOLS / "gitea"), "--config", str(conf), "migrate"], env=dict(os.environ, **env),
                       check=True, capture_output=True)
        proc = self.spawn("gitea", [TOOLS / "gitea", "--config", conf, "web"], env=env)
        wait_for(lambda: http_ok(f"http://127.0.0.1:{PORTS['gitea']}/api/v1/version"), "gitea", proc=proc)
        user = self.v["GITEA_ADMIN_USER"]
        listed = subprocess.run([str(TOOLS / "gitea"), "--config", str(conf), "admin", "user", "list"],
                                env=dict(os.environ, **env), capture_output=True, text=True).stdout
        if user not in listed.split():
            subprocess.run([str(TOOLS / "gitea"), "--config", str(conf), "admin", "user", "create", "--username", user,
                            "--password", self.v["GITEA_ADMIN_PASSWORD"], "--email", f"chairman@{ORG}.local",
                            "--admin", "--must-change-password=false"],
                           env=dict(os.environ, **env), check=True, capture_output=True)

    def start_mattermost(self):
        home = self.run_dir / "mattermost"
        if not home.exists():
            shutil.copytree(TOOLS / "mattermost", home, symlinks=True)
        state = self.data / "mattermost"
        for sub in ("data", "logs", "config", "plugins", "client-plugins"):
            (state / sub).mkdir(parents=True, exist_ok=True)
        env = dict(
            MM_CONFIG=str(state / "config/config.json"),
            MM_SQLSETTINGS_DRIVERNAME="mysql",
            MM_SQLSETTINGS_DATASOURCE=(f"omcgitea:{self.v['MYSQL_PASSWORD']}@tcp(127.0.0.1:{PORTS['mysql']})/mattermost"
                                       "?charset=utf8mb4,utf8&readTimeout=30s&writeTimeout=30s"),
            MM_SERVICESETTINGS_SITEURL=self.v["MATTERMOST_SITE_URL"],
            MM_SERVICESETTINGS_LISTENADDRESS=f"127.0.0.1:{PORTS['mattermost']}",
            MM_SERVICESETTINGS_ENABLELOCALMODE="true",
            MM_SERVICESETTINGS_LOCALMODESOCKETLOCATION=str(self.run_dir / "mm_local.socket"),
            MM_SERVICESETTINGS_ENABLEUSERACCESSTOKENS="true",
            MM_TEAMSETTINGS_ENABLEOPENSERVER="true", MM_TEAMSETTINGS_MAXUSERSPERTEAM="200",
            MM_SQLSETTINGS_MAXOPENCONNS="300", MM_SQLSETTINGS_MAXIDLECONNS="20",
            MM_FILESETTINGS_DIRECTORY=str(state / "data") + "/",
            MM_LOGSETTINGS_FILELOCATION=str(state / "logs"),
            MM_PLUGINSETTINGS_DIRECTORY=str(state / "plugins"),
            MM_PLUGINSETTINGS_CLIENTDIRECTORY=str(state / "client-plugins"),
            MM_PLUGINSETTINGS_ENABLE="false", MM_LOGSETTINGS_ENABLEDIAGNOSTICS="false",
            MM_SERVICESETTINGS_ENABLESECURITYFIXALERT="false", MM_ANNOUNCEMENTSETTINGS_ADMINNOTICESENABLED="false",
            MM_ANNOUNCEMENTSETTINGS_USERNOTICESENABLED="false")
        proc = self.spawn("mattermost", [home / "bin/mattermost"], env=env, cwd=home)
        wait_for(lambda: http_ok(f"http://127.0.0.1:{PORTS['mattermost']}/api/v4/system/ping"), "mattermost",
                 timeout=600, proc=proc)

    def bootstrap(self, extra=None):
        env = dict(GITEA_HOST=f"http://127.0.0.1:{PORTS['gitea']}", GITEA_ADMIN_USER=self.v["GITEA_ADMIN_USER"],
                   GITEA_ADMIN_PASSWORD=self.v["GITEA_ADMIN_PASSWORD"], GITEA_ORG=ORG, AGENTS=",".join(self.agents),
                   REPOS=self.v["REPOS"], BOOTSTRAP_DATA_DIR=str(self.data),
                   MATTERMOST_HOST=f"http://127.0.0.1:{PORTS['mattermost']}",
                   MATTERMOST_ADMIN_USER=self.v["MATTERMOST_ADMIN_USER"],
                   MATTERMOST_ADMIN_PASSWORD=self.v["MATTERMOST_ADMIN_PASSWORD"],
                   MATTERMOST_ADMIN_EMAIL=f"mmadmin@{ORG}.local", MATTERMOST_TEAM_NAME=ORG,
                   MATTERMOST_TEAM_DISPLAY=ORG, **(extra or {}))
        with open(self.logs / "bootstrap.log", "ab") as log:
            result = subprocess.run(["bash", str(AGENSH / "docker/bootstrap/bootstrap.sh")],
                                    env=dict(os.environ, **env), stdout=log, stderr=subprocess.STDOUT)
        if result.returncode != 0:
            raise RuntimeError("bootstrap failed; see bootstrap.log")

    def start_services(self):
        secret = self.spawn("secret-service", [PY, AGENSH / "secret-service/main.py"], env=dict(
            SECRET_SERVICE_INTERNAL_AUTH=self.v["SECRET_SERVICE_INTERNAL_AUTH"],
            SECRET_SERVICE_TOKENS_DIR=str(self.data / "tokens"), SECRET_SERVICE_PORT=str(PORTS["secret"])))
        members = json.dumps({"pbench-top": self.agents})
        (self.data / "board-lifecycle").mkdir(parents=True, exist_ok=True)
        board = self.spawn("board-service", [PY, AGENSH / "board-service/main.py"], cwd=AGENSH / "board-service", env=dict(
            MYSQL_DSN=f"mysql://omcgitea:{self.v['MYSQL_PASSWORD']}@127.0.0.1:{PORTS['mysql']}/omcgitea",
            BOARD_LISTEN_PORT=str(PORTS["board"]), BOARD_LIFECYCLE_DIR=str(self.data / "board-lifecycle"),
            BOARD_MEMBERS_JSON=members, PYTHONUNBUFFERED="1", PYTHONDONTWRITEBYTECODE="1"))
        (self.data / "usage").mkdir(parents=True, exist_ok=True)
        egress = self.spawn("egress-proxy", [PY, AGENSH / "scripts/strip_metadata_proxy.py"], env=dict(
            UPSTREAM=self.upstream, LISTEN_PORT=str(PORTS["egress"]), LISTEN_HOST="127.0.0.1",
            UPSTREAM_DISABLED_TOOLS=("functions.request_user_input,functions.request_user_input_async,"
                                     "request_user_input,request_user_input_async"),
            UPSTREAM_CODE_MODE_OUTPUT_TOKENS=self.v["TOOL_OUTPUT_BYTES"],
            UPSTREAM_MAX_OUTPUT_TOKENS=self.v["OUTPUT_TOKENS"] or "0",
            UPSTREAM_TOOL_OUTPUT_BYTES=self.v["TOOL_OUTPUT_BYTES"], UPSTREAM_AGENT_HARNESS="copilot",
            UPSTREAM_ANTHROPIC_MODEL=self.v["LLM_MODEL"], UPSTREAM_ANTHROPIC_EFFORT=self.v["REASONING_EFFORT"],
            UPSTREAM_RESPONSE_VERBOSITY="low", UPSTREAM_STRIP_REASONING="0",
            # Compose: 600 s. A local 27B can take longer on a 32k-token reply than an API model, and a timeout
            # would only resend the same request, so the deadline is raised.
            UPSTREAM_REQUEST_TIMEOUT_SECONDS=os.environ.get("EGRESS_TIMEOUT_S", "1800"),
            UPSTREAM_AUTH_TOKEN="", UPSTREAM_AUTH_STYLE="bearer", UPSTREAM_RETRY_ATTEMPTS="4",
            UPSTREAM_USAGE_LOG=str(self.data / "usage/usage.jsonl"), UPSTREAM_MAX_MODEL_TOKENS="0",
            UPSTREAM_AGENT_MODELS="", UPSTREAM_FINAL_OPEN_FILE=str(self.data / "usage/final-evaluation.open"),
            PYTHONUNBUFFERED="1"))
        socks = self.run_dir / "socks"
        socks.mkdir(exist_ok=True)
        relay = self.spawn("relay-host", [PY, HERE / "netns_relay.py", "host", socks,
                                          *(f"{name}={port}" for name, port in SANDBOX_SERVICES.items())])
        wait_for(lambda: http_ok(f"http://127.0.0.1:{PORTS['secret']}/healthz"), "secret-service", proc=secret)
        wait_for(lambda: http_ok(f"http://127.0.0.1:{PORTS['board']}/healthz"), "board-service", proc=board)
        wait_for(lambda: http_ok(f"http://127.0.0.1:{PORTS['egress']}/healthz"), "egress-proxy", proc=egress)
        wait_for(lambda: all((socks / f"{n}.sock").exists() for n in SANDBOX_SERVICES), "relay", proc=relay)

    def infra(self, bootstrap_extra=None):
        self.start_mysql()
        self.start_gitea()
        self.start_mattermost()
        self.bootstrap(bootstrap_extra)
        self.start_services()
        self.write_sandbox_files()

    # ------------------------------------------------------------ workers and routers
    def write_sandbox_files(self):
        """Wrapper binaries for the sandbox's /usr/local/bin and its /etc/hosts."""
        bin_dir = self.run_dir / "sandbox-bin"
        bin_dir.mkdir(exist_ok=True)
        wrappers = {
            "copilot-wrapped": "exec /opt/agentrt/bin/node /opt/copilot-cli/node_modules/@github/copilot/npm-loader.js \"$@\"",
            "mcp-server-mattermost": f"exec {TOOLS}/mm-mcp/bin/mcp-server-mattermost \"$@\"",
        }
        for name, body in wrappers.items():
            (bin_dir / name).write_text("#!/bin/sh\n" + body + "\n")
            (bin_dir / name).chmod(0o755)
        (self.run_dir / "hosts").write_text("127.0.0.1 localhost " + " ".join(SANDBOX_SERVICES) + "\n::1 localhost\n")
        release = self.run_dir / "copilot-release.json"
        shutil.copy(TOOLS / "copilot-cli/node_modules/@github/copilot/package.json", release)

    def worker_argv(self, index):
        name = self.agents[index - 1]
        agent_dir = self.data / "agents" / name
        acp_dir = self.data / "acp" / name
        work = self.data / "work" / name
        tokens = self.data / "tokens"
        overlay, home = self.run_dir / "overlay" / name, agent_dir / "root"
        for d in (agent_dir / "home" / "group-messages", acp_dir, work, overlay, home):
            d.mkdir(parents=True, exist_ok=True)
        ro = lambda src, dst: ["--bind", f"{src}:{dst}:ro"]
        argv = [APPTAINER, "-q", "exec", "--containall", "--cleanenv", "--net", "--network", "none",
                "--hostname", f"agent-worker{index}", "--overlay", str(overlay), "--home", f"{home}:/root",
                *ro(self.run_dir / "hosts", "/etc/hosts"), *ro(ENVSUBST, "/usr/local/bin/envsubst"),
                 *ro(TOOLS / "gitea-mcp/gitea-mcp", "/usr/local/bin/gitea-mcp"),
                 *ro(self.run_dir / "sandbox-bin/mcp-server-mattermost", "/usr/local/bin/mcp-server-mattermost"),
                 *ro(self.run_dir / "sandbox-bin/copilot-wrapped", "/usr/local/bin/copilot-wrapped"),
                 # The Mattermost MCP server's venv (its python links into PYENV).
                 *ro(TOOLS / "mm-mcp", TOOLS / "mm-mcp"), *ro(PYENV, PYENV),
                 *ro(AGENSH / "agent/config", "/opt/omcgitea/config"),
                 *ro(AGENSH / "prompts/agents.txt", "/opt/omcgitea/prompts/agents.md"),
                 *ro(AGENSH / "tasks/programbench/prompts", "/opt/omcgitea/task-prompts"),
                 *[x for f in ("entrypoint.sh", "render_agents.sh", "acp_bridge.py", "archive.py", "harness_config.py",
                               "check_harness.py") for x in ro(AGENSH / "agent" / f, f"/opt/omcgitea/{f}")],
                 # Agensh's config.sh with the wire API taken from the environment instead of fixed to "responses".
                 *ro(HERE / "copilot_config.sh", "/opt/omcgitea/copilot/config.sh"),
                 *ro(self.run_dir / "copilot-release.json", "/opt/omcgitea/copilot/release.json"),
                 *ro(AGENSH / "board-service/mcp.cjs", "/opt/mcp-board.cjs"),
                 *ro(AGENSH / "mini-router/mcp_notice_shim.cjs", "/opt/mcp_notice_shim.cjs"),
                 *ro(NODE_DIR / "bin/node", "/opt/agentrt/bin/node"),
                 *ro(TOOLS / "copilot-cli", "/opt/copilot-cli"),
                 *ro(HERE / "netns_relay.py", "/opt/relay/netns_relay.py"),
                 "--bind", f"{self.run_dir / 'socks'}:/opt/relay/socks",
                 "--bind", f"{agent_dir}:/opt/data",
                 "--bind", f"{acp_dir}:/var/run/acp",
                 "--bind", f"{work}:/work",
                 *ro(tokens / f"agent-{name}.token", f"/run/omcgitea/tokens/agent-{name}.token"),
                 *ro(tokens / f"agent-{name}-mm.token", f"/run/omcgitea/tokens/agent-{name}-mm.token"),
                 "--pwd", "/work"]
        for key, value in self.worker_env(index).items():
            if key != "HOME":  # Apptainer sets HOME (--home) and refuses to take it from --env
                argv += ["--env", f"{key}={value}"]
        relay = " ".join(f"{port}={name}" for name, port in SANDBOX_SERVICES.items())
        script = (f"python3 /opt/relay/netns_relay.py inner /opt/relay/socks {relay} &\n"
                  "/opt/omcgitea/entrypoint.sh team &\nB=$!\n"
                  # Compose stops a worker with SIGTERM to the bridge; here the driver drops a file.
                  "while kill -0 $B 2>/dev/null; do\n"
                  "  if [ -e /var/run/acp/.stop ]; then kill -TERM $B; wait $B; break; fi\n  sleep 1\ndone\n")
        return argv + [str(self.image), "/bin/bash", "-c", script]

    def worker_env(self, index):
        name = self.agents[index - 1]
        v = self.v
        env = dict(
            PATH="/usr/local/go/bin:/usr/local/cargo/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
            LANG="C.UTF-8", HOME="/root",
            AGENT_HOME="/opt/data", AGENT_NODE="/opt/agentrt/bin/node", AGENT_HARNESS="copilot",
            COPILOT_CLI_VERSION=v["COPILOT_CLI_VERSION"], COPILOT_BIN="/usr/local/bin/copilot-wrapped",
            COPILOT_AUTO_UPDATE="false", GITEA_HOST=f"http://gitea:{PORTS['gitea']}",
            ANTHROPIC_BASE_URL=v["ANTHROPIC_BASE_URL"], ANTHROPIC_MODEL=v["ANTHROPIC_MODEL"],
            ANTHROPIC_API_KEY=f"local-proxy-{name}", JOBS="8", COPILOT_PROVIDER_WIRE_API=v["COPILOT_PROVIDER_WIRE_API"],
            HARNESS_VERSION=v["HARNESS_VERSION"], LLM_MODEL=v["LLM_MODEL"], REASONING_EFFORT=v["REASONING_EFFORT"],
            PROMPT_TOKENS=v["PROMPT_TOKENS"], OUTPUT_TOKENS=v["OUTPUT_TOKENS"],
            TOOL_OUTPUT_BYTES=v["TOOL_OUTPUT_BYTES"], COMPACT_FRACTION=v["COMPACT_FRACTION"],
            COPILOT_PROVIDER_TYPE="openai", GITEA_ORG=ORG, MATTERMOST_HOST=f"http://mattermost:{PORTS['mattermost']}",
            ACP_CHILD_UID="10000", ACP_CHILD_GID="10000", AGENSH_WORKERS=str(self.workers),
            BOARD_SERVICE_URL=f"http://board-service:{PORTS['board']}", BOARD_IDS="pbench-top",
            TASK_CHANNEL="pbench-task", AGENT_NAME=name,
            GITEA_TOKEN_FILE=f"/run/omcgitea/tokens/agent-{name}.token")
        return env

    def router_argv(self, index):
        name = self.agents[index - 1]
        group = self.data / "agents" / name / "home" / "group-messages"
        group.mkdir(parents=True, exist_ok=True)
        return [BWRAP, "--die-with-parent", "--dev-bind", "/", "/", "--tmpfs", "/opt",
                "--bind", str(group), "/opt/data/home/group-messages",
                str(NODE_DIR / "bin/node"), str(TOOLS / "mini-router/dist/main.js")]

    def router_env(self, index):
        name = self.agents[index - 1]
        v = self.v
        return dict(
            NODE_ENV="production", AGENT_HARNESS="copilot", GITEA_HOST=f"http://127.0.0.1:{PORTS['gitea']}",
            MYSQL_DSN=f"mysql://omcgitea:{v['MYSQL_PASSWORD']}@127.0.0.1:{PORTS['mysql']}/omcgitea",
            SECRET_SERVICE_URL=f"http://127.0.0.1:{PORTS['secret']}",
            SECRET_SERVICE_INTERNAL_AUTH=v["SECRET_SERVICE_INTERNAL_AUTH"],
            ACP_SOCKET_PATH=str(self.data / "acp" / name / "agent.sock"),
            MINI_ROUTER_PORT=str(ROUTER_PORT_BASE + index), MATTERMOST_HOST=f"http://127.0.0.1:{PORTS['mattermost']}",
            MINI_ROUTER_STUCK_MS=v["MINI_ROUTER_STUCK_MS"], AGENSH_RUN_START_MS=os.environ.get("AGENSH_RUN_START_MS", ""),
            BOARD_SERVICE_URL=f"http://127.0.0.1:{PORTS['board']}", BOARD_IDS="pbench-top", AGENT_NAME=name,
            GITEA_PASSWORD_FILE=str(self.data / "tokens" / f"agent-{name}.password"))

    def start_agent(self, index):
        name = self.agents[index - 1]
        (self.data / "acp" / name / ".stop").unlink(missing_ok=True)
        self.spawn(f"agent-worker{index}", self.worker_argv(index), env={})
        wait_for(lambda: (self.data / "acp" / name / "agent.sock").exists(), f"worker{index} ACP socket",
                 timeout=120, proc=self.procs[f"agent-worker{index}"])
        self.spawn(f"mini-router-worker{index}", self.router_argv(index), env=self.router_env(index))

    def running(self, kind):
        return [n for n, p in self.procs.items() if n.startswith(kind) and p.poll() is None]

    def stop_routers(self):
        self.stop(self.running("mini-router"), grace=10)

    def stop_workers(self, grace=600):
        """Compose's `docker stop -t 600`: the bridge cancels prompts and archives HOME and /work."""
        names = self.running("agent-worker")
        for name in names:
            index = int(name.removeprefix("agent-worker"))
            (self.data / "acp" / self.agents[index - 1] / ".stop").touch()
        deadline = time.time() + grace
        for name in names:
            try:
                self.procs[name].wait(timeout=max(1, deadline - time.time()))
            except subprocess.TimeoutExpired:
                pass
        self.stop(self.running("agent-worker"), grace=5)

    def down(self):
        self.stop_routers()
        self.stop_workers(grace=60)
        order = ["relay-host", "egress-proxy", "board-service", "secret-service", "mattermost", "gitea"]
        self.stop([n for n in order if n in self.procs], grace=30)
        if "mysql" in self.procs:
            self.stop(["mysql"], grace=60)
