"""
Personal persistent agent — Day 1 skeleton.

Model:    NVIDIA Nemotron 3 (via OpenRouter or build.nvidia.com, OpenAI-compatible)
Channel:  Telegram (long polling — no server/webhook needed)
Memory:   SQLite message log + MEMORY.md fact file
Tools:    run_shell, read_file, write_file, fetch_url, save_memory

Setup:
  pip install openai python-telegram-bot
  export LLM_API_KEY=...            # OpenRouter or NVIDIA key
  export TELEGRAM_BOT_TOKEN=...     # from @BotFather
  export TELEGRAM_CHAT_ID=...      # your numeric chat id (message @userinfobot)
  python agent.py

Optional:
  export LLM_BASE_URL=https://integrate.api.nvidia.com/v1
  export LLM_MODEL=nvidia/nemotron-3-nano-30b-a3b   # or a local Ollama model
"""

import asyncio
import json
import os
import sqlite3
import subprocess
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from openai import OpenAI
from telegram import Update
from telegram.ext import Application, ContextTypes, MessageHandler, filters

# ---------------------------------------------------------------- config

BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
API_KEY = os.environ["LLM_API_KEY"]
MODEL = os.getenv("LLM_MODEL", "nvidia/nemotron-3-ultra-550b-a55b:free")
BOT_TOKEN = os.environ["TELEGRAM_BOT_TOKEN"]
ALLOWED_CHAT_ID = int(os.environ["TELEGRAM_CHAT_ID"])

WORKSPACE = Path(os.getenv("AGENT_WORKSPACE", "./workspace")).resolve()
WORKSPACE.mkdir(parents=True, exist_ok=True)
MEMORY_FILE = WORKSPACE / "MEMORY.md"
DB_PATH = WORKSPACE / "agent.db"

MAX_TOOL_ITERATIONS = 15
SHELL_TIMEOUT = 120
MAX_TOOL_OUTPUT = 8000  # chars fed back to the model per tool result

client = OpenAI(base_url=BASE_URL, api_key=API_KEY)

# ---------------------------------------------------------------- persistence

db = sqlite3.connect(DB_PATH, check_same_thread=False)
db.execute(
    "CREATE TABLE IF NOT EXISTS messages ("
    "  id INTEGER PRIMARY KEY, ts TEXT, role TEXT, content TEXT)"
)
db.commit()


def log_message(role: str, content: str) -> None:
    db.execute(
        "INSERT INTO messages (ts, role, content) VALUES (?, ?, ?)",
        (datetime.now(timezone.utc).isoformat(), role, content),
    )
    db.commit()


def load_recent_history(n: int = 30) -> list[dict]:
    rows = db.execute(
        "SELECT role, content FROM messages ORDER BY id DESC LIMIT ?", (n,)
    ).fetchall()
    return [{"role": r, "content": c} for r, c in reversed(rows)]


# ---------------------------------------------------------------- tools

def _safe_path(rel: str) -> Path:
    """Resolve a path and refuse anything that escapes the workspace."""
    p = (WORKSPACE / rel).resolve()
    if not p.is_relative_to(WORKSPACE):
        raise ValueError(f"path escapes workspace: {rel}")
    return p


def run_shell(command: str) -> str:
    # Day 1: subprocess with cwd pinned to the workspace.
    # Day 1 afternoon upgrade: swap this for `docker exec` into a sandbox container.
    proc = subprocess.run(
        command, shell=True, cwd=WORKSPACE, capture_output=True,
        text=True, timeout=SHELL_TIMEOUT,
    )
    out = (proc.stdout or "") + (("\n[stderr]\n" + proc.stderr) if proc.stderr else "")
    return f"[exit {proc.returncode}]\n{out.strip() or '(no output)'}"


def read_file(path: str) -> str:
    return _safe_path(path).read_text()


def write_file(path: str, content: str) -> str:
    p = _safe_path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(content)
    return f"wrote {len(content)} chars to {p.relative_to(WORKSPACE)}"


def fetch_url(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "personal-agent/0.1"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.read(200_000).decode("utf-8", errors="replace")


def save_memory(fact: str) -> str:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    with MEMORY_FILE.open("a") as f:
        f.write(f"- [{stamp}] {fact}\n")
    return "remembered"


TOOL_IMPLS = {
    "run_shell": run_shell,
    "read_file": read_file,
    "write_file": write_file,
    "fetch_url": fetch_url,
    "save_memory": save_memory,
}

TOOL_SPECS = [
    {"type": "function", "function": {
        "name": "run_shell",
        "description": "Run a shell command in the agent workspace. Returns exit code and output.",
        "parameters": {"type": "object", "properties": {
            "command": {"type": "string"}}, "required": ["command"]}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file from the workspace (relative path).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "write_file",
        "description": "Write a text file in the workspace (relative path).",
        "parameters": {"type": "object", "properties": {
            "path": {"type": "string"}, "content": {"type": "string"}},
            "required": ["path", "content"]}}},
    {"type": "function", "function": {
        "name": "fetch_url",
        "description": "Fetch the raw contents of a URL (HTML/text/JSON).",
        "parameters": {"type": "object", "properties": {
            "url": {"type": "string"}}, "required": ["url"]}}},
    {"type": "function", "function": {
        "name": "save_memory",
        "description": "Persist a durable fact about the user or environment to long-term memory. Use whenever you learn a preference, a config detail, or anything worth remembering across sessions.",
        "parameters": {"type": "object", "properties": {
            "fact": {"type": "string"}}, "required": ["fact"]}}},
]


def execute_tool_calls(tool_calls, impls: dict, label: str = "") -> list[dict]:
    """Run every tool call from one model turn concurrently (threads — these
    are I/O-bound: network calls or, for spawn_subagent, a whole nested LLM
    loop). Returns tool-result messages in the same order as tool_calls."""
    prefix = f"  [{label}] " if label else "  "

    def run_one(call):
        name = call.function.name
        try:
            args = json.loads(call.function.arguments or "{}")
            result = impls[name](**args)
        except Exception as exc:
            result = f"[tool error] {type(exc).__name__}: {exc}"
        print(f"{prefix}tool {name}({call.function.arguments[:120]}) -> {result[:120]!r}")
        return {"role": "tool", "tool_call_id": call.id, "content": result[:MAX_TOOL_OUTPUT]}

    with ThreadPoolExecutor(max_workers=len(tool_calls)) as pool:
        return list(pool.map(run_one, tool_calls))


# ---------------------------------------------------------------- subagent

# Snapshot the tool set *before* spawn_subagent is registered below, so
# subagents get run_shell/read_file/etc. but can't recursively spawn more
# subagents — delegation is one level deep, orchestrator -> subagent only.
SUBAGENT_TOOL_SPECS = list(TOOL_SPECS)
SUBAGENT_TOOL_IMPLS = dict(TOOL_IMPLS)


def spawn_subagent(task: str, role: str) -> str:
    """Run a task in an isolated context, framed by a persona; return only the final answer."""
    label = f"subagent:{role[:30]}"
    print(f"  [{label}] task: {task[:120]}")
    messages = [
        {"role": "system", "content": f"You are {role}. "
         "Complete the task and reply with a concise result only."},
        {"role": "user", "content": task},
    ]
    for _ in range(MAX_TOOL_ITERATIONS):
        completion = client.chat.completions.create(
            model=MODEL, messages=messages, tools=SUBAGENT_TOOL_SPECS, temperature=0.6)
        msg = completion.choices[0].message
        if not msg.tool_calls:
            reply = msg.content or "(empty)"
            print(f"  [{label}] done -> {reply[:120]!r}")
            return reply
        messages.append(msg)
        messages += execute_tool_calls(msg.tool_calls, SUBAGENT_TOOL_IMPLS, label=label)
    print(f"  [{label}] hit iteration limit")
    return "(subagent hit iteration limit)"


TOOL_IMPLS["spawn_subagent"] = spawn_subagent
TOOL_SPECS.append({"type": "function", "function": {
    "name": "spawn_subagent",
    "description": "Delegate a self-contained sub-task to a fresh subagent that "
        "has its own context and the same tools (it cannot spawn further "
        "subagents). Returns only the subagent's final answer — use this to keep "
        "your own context clean for research, multi-step lookups, or any task "
        "whose intermediate tool output you don't need to see.",
    "parameters": {"type": "object", "properties": {
        "task": {"type": "string", "description": "A complete, self-contained "
            "description of the task. The subagent starts with no memory of this "
            "conversation, so include everything it needs to know."},
        "role": {"type": "string", "description": "A short persona tailored to "
            "this specific task, e.g. 'a meticulous financial analyst who "
            "verifies arithmetic with run_shell' or 'a web researcher who cites "
            "sources'. Shapes how the subagent approaches the work — pick one "
            "that fits the task rather than reusing the same persona every time."}},
        "required": ["task", "role"]}}})


# ---------------------------------------------------------------- agent loop

def build_system_prompt() -> str:
    memory = MEMORY_FILE.read_text() if MEMORY_FILE.exists() else "(empty)"
    now = datetime.now().strftime("%A, %B %d %Y, %H:%M %Z")
    return (
        "You are a personal always-on assistant running as a daemon on the "
        "user's machine, reached via Telegram. Be concise — replies render "
        "in a chat app. Use tools when action is needed; don't narrate "
        "obvious steps. When you learn something durable about the user or "
        "this machine, call save_memory.\n\n"
        f"Current time: {now}\n\n"
        f"## Long-term memory\n{memory}"
    )


def respond(user_text: str) -> str:
    """One full agent turn: model -> tools -> model -> ... -> final text."""
    log_message("user", user_text)
    messages = [{"role": "system", "content": build_system_prompt()}]
    messages += load_recent_history(30)

    for _ in range(MAX_TOOL_ITERATIONS):
        completion = client.chat.completions.create(
            model=MODEL, messages=messages, tools=TOOL_SPECS,
            temperature=0.6, max_tokens=4096,
        )
        msg = completion.choices[0].message

        if not msg.tool_calls:
            reply = msg.content or "(no response)"
            log_message("assistant", reply)
            return reply

        messages.append(msg)
        messages += execute_tool_calls(msg.tool_calls, TOOL_IMPLS)

    log_message("assistant", "(hit tool iteration limit)")
    return "I hit my tool-call limit on that one — try breaking it into smaller steps."


# ---------------------------------------------------------------- telegram gateway

async def handle_message(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    if update.effective_chat.id != ALLOWED_CHAT_ID:
        return  # silently ignore strangers — this is the whole auth system
    text = update.message.text or ""
    print(f"[{datetime.now():%H:%M:%S}] user: {text[:80]}")
    await update.message.chat.send_action("typing")
    reply = await asyncio.to_thread(respond, text)  # keep the event loop free
    for i in range(0, len(reply), 4000):  # telegram's message size limit
        await update.message.reply_text(reply[i:i + 4000])


def main() -> None:
    print(f"agent up | model={MODEL} | workspace={WORKSPACE}")
    app = Application.builder().token(BOT_TOKEN).build()
    app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_message))
    app.run_polling()


if __name__ == "__main__":
    main()