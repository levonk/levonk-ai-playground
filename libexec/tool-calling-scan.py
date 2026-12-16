#!/usr/bin/env python3
"""
Early tool-calling capability scanner for Hugging Face model repos.

The scanner uses only small metadata endpoints/files. It does not download
model weights. For GGUF repos it uses the HF API's extracted `gguf` metadata,
which includes the embedded chat template for most current GGUF uploads.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

USER_AGENT = "levonk-ai-playground-tool-scan/1.0"
SYSTEM_LABELS = {"nvidia", "apple-silicon", "vulkan", "cpu"}
NON_CHAT_SCRIPTS = {"model-tts.sh", "model-stt.sh", "model-system-one.sh", "model-music.sh"}


def dotenv_token() -> str:
    token_keys = ("HUGGING_FACE_HUB_TOKEN", "HF_TOKEN")
    for key in token_keys:
        if os.environ.get(key):
            return os.environ[key]

    script_root = Path(__file__).resolve().parent.parent
    for path in (Path.cwd() / ".env", script_root / ".env"):
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError:
            continue
        for line in lines:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            if line.startswith("export "):
                line = line[len("export ") :].lstrip()
            key, separator, value = line.partition("=")
            if separator and key.strip() in token_keys:
                value = value.strip()
                if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
                    value = value[1:-1]
                if value:
                    return value
    return ""


def auth_headers() -> dict[str, str]:
    headers = {"User-Agent": USER_AGENT}
    token = dotenv_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def fetch_json(url: str, timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(url, headers=auth_headers())
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


def fetch_text(url: str, timeout: float) -> str:
    req = urllib.request.Request(url, headers=auth_headers())
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return response.read().decode("utf-8", "replace")


def normalize_template(value: Any) -> str:
    if isinstance(value, str):
        return value
    if isinstance(value, dict):
        for key in ("tool_use", "default", "chat_template"):
            if isinstance(value.get(key), str):
                return value[key]
        return json.dumps(value, sort_keys=True)
    return ""


def extract_template(info: dict[str, Any], repo: str, timeout: float) -> tuple[str, str]:
    config = info.get("config") or {}
    tokenizer_config = config.get("tokenizer_config") or {}
    gguf = info.get("gguf") or {}

    candidates = [
        (normalize_template(config.get("chat_template_jinja")), "config.chat_template_jinja"),
        (normalize_template(tokenizer_config.get("chat_template")), "config.tokenizer_config.chat_template"),
        (normalize_template(gguf.get("chat_template")), "gguf.chat_template"),
    ]
    for template, source in candidates:
        if template:
            return template, source

    siblings = {item.get("rfilename", "") for item in info.get("siblings", [])}
    if "chat_template.jinja" in siblings:
        try:
            template = fetch_text(f"https://huggingface.co/{repo}/resolve/main/chat_template.jinja", timeout)
            if template:
                return template, "chat_template.jinja"
        except Exception:
            pass

    if "tokenizer_config.json" in siblings:
        try:
            tokenizer_data = fetch_json(f"https://huggingface.co/{repo}/resolve/main/tokenizer_config.json", timeout)
            template = normalize_template(tokenizer_data.get("chat_template"))
            if template:
                return template, "tokenizer_config.json"
        except Exception:
            pass

    return "", ""


def analyze_template(template: str, response_template: Any = None) -> dict[str, Any]:
    lower = template.lower()
    uses_tools = bool(re.search(r"(?<![\w.])tools(?![\w])", template))
    mentions_tool_calls = any(
        marker in lower
        for marker in ("tool_calls", "tool_call", "toolcall", "[tool_calls]", "minimax:tool_call")
    )

    wire_format = "unknown"
    if response_template:
        wire_format = "hf_response_template"
    elif "minimax:tool_call" in lower:
        wire_format = "minimax_xml"
    elif "<|tool_call>" in lower and "<tool_call|>" in lower:
        wire_format = "gemma4"
    elif "<function=" in lower and "<parameter=" in lower:
        wire_format = "qwen3_xml"
    elif "[tool_calls]" in lower:
        wire_format = "mistral"
    elif "<tool_call" in lower or "<|tool_call" in lower:
        if "{\"name\"" in lower or "json object" in lower or "tojson" in lower:
            wire_format = "hermes_json"
        else:
            wire_format = "xml_tool_call"
    elif "<|python_tag|>" in lower or "<function=" in lower:
        wire_format = "llama"

    has_output_instructions = wire_format != "unknown" or mentions_tool_calls
    if uses_tools and mentions_tool_calls and has_output_instructions:
        support = "yes"
    elif uses_tools or (response_template and "tool" in json.dumps(response_template).lower()):
        support = "partial"
    else:
        support = "no"

    evidence = []
    if uses_tools:
        evidence.append("accepts tools")
    if mentions_tool_calls:
        evidence.append("renders prior tool calls")
    if wire_format != "unknown":
        evidence.append(f"wire format {wire_format}")

    return {
        "support": support,
        "format": wire_format,
        "uses_tools": uses_tools,
        "mentions_tool_calls": mentions_tool_calls,
        "evidence": evidence,
    }


def parser_suggestions(wire_format: str, repo: str, model_type: str) -> dict[str, str]:
    repo_lower = repo.lower()
    qwen_family = "qwen" in repo_lower or model_type.startswith("qwen")

    parsers = {
        "vllm": "",
        "sglang": "",
        "mlx": "",
        "freetoken": "auto",
        "strata": "embedded-template",
    }

    if wire_format == "qwen3_xml":
        parsers.update({"vllm": "qwen3_coder", "sglang": "qwen3_coder", "mlx": "qwen3_xml"})
    elif wire_format == "hermes_json":
        parsers["vllm"] = "hermes"
        parsers["sglang"] = "hermes"
        parsers["mlx"] = "hermes"
        if qwen_family:
            parsers["sglang"] = "qwen"
    elif wire_format == "minimax_xml":
        parsers.update({"vllm": "minimax_m2", "sglang": "minimax-m2", "mlx": "minimax"})
    elif wire_format == "gemma4":
        parsers.update({"vllm": "gemma4", "sglang": "gemma4", "mlx": "gemma4"})
    elif wire_format == "mistral":
        parsers.update({"vllm": "mistral", "sglang": "mistral", "mlx": "mistral"})
    elif wire_format == "llama":
        parsers.update({"vllm": "llama3_json", "sglang": "llama3", "mlx": "llama"})
    elif wire_format == "hf_response_template":
        parsers["vllm"] = "hf"

    return parsers


def scan_repo(repo: str, timeout: float = 15.0) -> dict[str, Any]:
    result: dict[str, Any] = {
        "repo": repo,
        "support": "unknown",
        "format": "unknown",
        "template_source": "",
        "model_type": "",
        "gated": None,
        "error": "",
        "evidence": [],
        "parsers": parser_suggestions("unknown", repo, ""),
    }

    try:
        info = fetch_json(f"https://huggingface.co/api/models/{repo}", timeout)
    except urllib.error.HTTPError as exc:
        result["error"] = f"HTTP {exc.code}"
        if exc.code in (401, 403):
            result["error"] += " (gated, private, missing, or token required)"
        elif exc.code == 404:
            result["error"] += " (not found or token required)"
        return result
    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        return result

    config = info.get("config") or {}
    tokenizer_config = config.get("tokenizer_config") or {}
    response_template = tokenizer_config.get("response_template")
    template, source = extract_template(info, repo, timeout)
    analysis = analyze_template(template, response_template)

    model_type = str(config.get("model_type") or (info.get("gguf") or {}).get("architecture") or "")
    result.update(
        {
            "support": analysis["support"],
            "format": analysis["format"],
            "template_source": source,
            "model_type": model_type,
            "gated": info.get("gated"),
            "evidence": analysis["evidence"],
            "parsers": parser_suggestions(analysis["format"], repo, model_type),
        }
    )
    if not template and not response_template:
        result["error"] = "no chat template found in HF metadata"
    return result


def parse_shell_assignment(value: str) -> str:
    value = value.strip().rstrip(";")
    if "#" in value:
        value = value.split("#", 1)[0].strip()
    match = re.match(r"^\"?\$\{[A-Za-z_][A-Za-z0-9_]*:-([^}]+)\}\"?$", value)
    if match:
        return match.group(1).strip().strip('"').strip("'")
    if value.startswith("$"):
        return ""
    return value.strip().strip('"').strip("'")


def extract_script_choices(scripts_dir: Path) -> list[dict[str, str]]:
    rows_by_key: dict[tuple[str, str], dict[str, str]] = {}

    for path in sorted(scripts_dir.glob("model-*.sh")):
        if path.name in NON_CHAT_SCRIPTS:
            continue
        text = path.read_text(encoding="utf-8", errors="replace")
        current_system = "legacy"
        saw_configure_case = False

        for line in text.splitlines():
            label_match = re.match(r"^\s*([A-Za-z0-9_|-]+)\)\s*(?:#.*)?$", line)
            if label_match:
                labels = label_match.group(1).split("|")
                if any(label in SYSTEM_LABELS for label in labels):
                    current_system = next(label for label in labels if label in SYSTEM_LABELS)
                    saw_configure_case = True
                elif label_match.group(1) == "*":
                    current_system = "other"
                continue

            assign_match = re.match(r"^\s*([A-Z][A-Z0-9_]*)=(.*)$", line)
            if not assign_match:
                continue
            key, raw_value = assign_match.groups()
            if key not in {"ACCT", "MODEL", "RUNTIME", "HOST_PORT", "STRATA_FAMILY", "STRATA_PACK", "TOOL_CALLING_SCAN_REPO"}:
                continue
            value = parse_shell_assignment(raw_value)
            if not value:
                continue

            system = current_system if saw_configure_case else "legacy"
            row_key = (path.name, system)
            row = rows_by_key.setdefault(
                row_key,
                {
                    "script": path.name,
                    "system": system,
                    "acct": "",
                    "model": "",
                    "runtime": "vllm" if system == "legacy" else "",
                    "host_port": "",
                    "strata_family": "",
                    "configured_parser": "yes" if "--tool-call-parser" in text else "",
                },
            )
            row[key.lower()] = value

    rows = []
    for row in rows_by_key.values():
        if row.get("acct") and row.get("model"):
            row["model_repo"] = f"{row['acct']}/{row['model']}"
            row["repo"] = row.get("tool_calling_scan_repo") or row["model_repo"]
            rows.append(row)
    return rows


def shell_quote_value(value: Any) -> str:
    text = "" if value is None else str(value)
    return re.sub(r"[^A-Za-z0-9_./:+-]+", "_", text).strip("_")


def print_shell(result: dict[str, Any]) -> None:
    parsers = result.get("parsers") or {}
    fields = {
        "TOOL_SCAN_STATUS": result.get("support", "unknown"),
        "TOOL_SCAN_FORMAT": result.get("format", "unknown"),
        "TOOL_SCAN_TEMPLATE_SOURCE": result.get("template_source", ""),
        "TOOL_SCAN_MODEL_TYPE": result.get("model_type", ""),
        "TOOL_SCAN_ERROR": result.get("error", ""),
        "TOOL_CALL_PARSER_VLLM": parsers.get("vllm", ""),
        "TOOL_CALL_PARSER_SGLANG": parsers.get("sglang", ""),
        "TOOL_CALL_PARSER_MLX": parsers.get("mlx", ""),
        "TOOL_CALL_PARSER_FREETOKEN": parsers.get("freetoken", ""),
        "TOOL_CALL_PARSER_STRATA": parsers.get("strata", ""),
    }
    for key, value in fields.items():
        print(f"{key}={shell_quote_value(value)}")


def scan_rows(rows: list[dict[str, str]], timeout: float) -> list[dict[str, Any]]:
    repos = sorted({row["repo"] for row in rows})
    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, max(1, len(repos)))) as executor:
        scans = dict(zip(repos, executor.map(lambda repo: scan_repo(repo, timeout), repos)))

    output = []
    for row in rows:
        scan = scans[row["repo"]]
        output.append({**row, **scan, "script_runtime": row.get("runtime", "")})
    return output


def truncate(text: str, width: int) -> str:
    if len(text) <= width:
        return text.ljust(width)
    return text[: max(0, width - 1)] + "…"


def print_table(rows: list[dict[str, Any]]) -> None:
    headers = ("SCRIPT", "SYSTEM", "RUNTIME", "SUPPORT", "FORMAT", "PARSER", "REPO", "NOTE")
    widths = (24, 13, 8, 8, 18, 22, 66, 34)
    print(" ".join(truncate(head, width) for head, width in zip(headers, widths)).rstrip())
    print(" ".join("-" * width for width in widths).rstrip())
    for row in rows:
        parsers = row.get("parsers") or {}
        runtime = row.get("script_runtime") or row.get("runtime", "")
        if runtime == "manual":
            parser_text = "runtime-dependent"
        elif runtime in {"strata", "freetoken"}:
            parser_text = parsers.get(runtime) or "embedded/none"
        else:
            parser_text = f"{runtime}:{parsers[runtime]}" if parsers.get(runtime) else "embedded/none"
        note = row.get("error") or "; ".join(row.get("evidence") or [])
        if not note and row.get("support") in {"no", "partial"}:
            note = "no tool-aware chat-template evidence"
        values = (
            row.get("script", ""),
            row.get("system", ""),
            runtime,
            row.get("support", ""),
            row.get("format", ""),
            parser_text,
            row.get("repo", ""),
            note,
        )
        print(" ".join(truncate(str(value), width) for value, width in zip(values, widths)).rstrip())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("repos", nargs="*", help="HF repo ids to scan; omitted means scan scripts/model-*.sh defaults")
    parser.add_argument("--scripts-dir", default=str(Path(__file__).resolve().parent.parent / "scripts"))
    parser.add_argument("--json", action="store_true", help="emit JSON")
    parser.add_argument("--shell", action="store_true", help="emit shell-compatible KEY=VALUE for one repo")
    parser.add_argument("--strict", action="store_true", help="exit non-zero unless every scanned choice is support=yes")
    parser.add_argument("--timeout", type=float, default=float(os.environ.get("TOOL_SCAN_TIMEOUT", "15")))
    args = parser.parse_args()

    if args.shell and len(args.repos) != 1:
        print("--shell requires exactly one repo", file=sys.stderr)
        return 2

    if args.repos:
        rows = [
            {
                "script": "manual",
                "system": "manual",
                "runtime": "manual",
                "repo": repo,
                **scan_repo(repo, args.timeout),
            }
            for repo in args.repos
        ]
    else:
        rows = scan_rows(extract_script_choices(Path(args.scripts_dir)), args.timeout)

    if args.shell:
        print_shell(rows[0])
    elif args.json:
        print(json.dumps(rows, indent=2, sort_keys=True))
    else:
        print_table(rows)

    if args.strict and any(row.get("support") != "yes" for row in rows):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
