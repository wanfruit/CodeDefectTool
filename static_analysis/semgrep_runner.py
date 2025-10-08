import json
import os
import subprocess
import sys
from typing import Dict, Any
from static_analysis.fallback_rules import fallback_scan

RULES_DIR = os.path.join(os.path.dirname(__file__), "rules")

LANG_RULEMAP = {
    "python": os.path.join(RULES_DIR, "python.yml"),
    "javascript": os.path.join(RULES_DIR, "javascript.yml"),
    "js": os.path.join(RULES_DIR, "javascript.yml"),
    "java": os.path.join(RULES_DIR, "java.yml"),
    "c": os.path.join(RULES_DIR, "c.yml"),
    "cpp": os.path.join(RULES_DIR, "cpp.yml"),
    "c++": os.path.join(RULES_DIR, "cpp.yml"),
}


def analyze_with_semgrep(language: str, file_path: str) -> Dict[str, Any]:
    """
    Run Semgrep on the given file using language-specific local ruleset.
    Returns a structured dict with availability info and findings (JSON).
    """
    lang = (language or "").lower()
    rule_file = LANG_RULEMAP.get(lang)

    if not rule_file:
        return {
            "available": False,
            "reason": f"不支持的语言: {language}",
        }

    if not os.path.exists(rule_file):
        # fallback to lightweight local regex rules
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                code_text = f.read()
        except Exception:
            code_text = ""
        return fallback_scan(language, code_text, file_path)

    try:
        # semgrep --json -f <rules> <target>
        # Ensure parser matches our logical language even if temp file extension is non-standard
        semgrep_lang = {
            "python": "python",
            "javascript": "javascript",
            "js": "javascript",
            "java": "java",
            "c": "c",
            "cpp": "cpp",
            "c++": "cpp",
        }.get(lang, lang)

        # 1) Try 'semgrep' from PATH
        proc = subprocess.run(
            ["semgrep", "-q", "-f", rule_file, "--lang", semgrep_lang, "--json", file_path],
            capture_output=True,
            text=True
        )
        stdout = proc.stdout.strip()
        stderr = proc.stderr.strip()

        # 2) Fallback: python -m semgrep （在虚拟环境里通常可用）
        if proc.returncode != 0 and ("not recognized" in stderr.lower() or "no such file" in stderr.lower() or "command not found" in stderr.lower()):
            proc = subprocess.run(
                [sys.executable, "-m", "semgrep", "-q", "-f", rule_file, "--lang", semgrep_lang, "--json", file_path],
                capture_output=True,
                text=True
            )
            stdout = proc.stdout.strip()
            stderr = proc.stderr.strip()

        findings: Dict[str, Any]
        try:
            findings = json.loads(stdout or "{}")
        except json.JSONDecodeError:
            findings = {
                "parse_error": True,
                "stdout_head": stdout[:1000],
                "stderr_head": stderr[:1000]
            }

        return {
            "available": True,
            "returncode": proc.returncode,
            "findings": findings,
            "stderr": stderr[:2000] if stderr else ""
        }

    except FileNotFoundError:
        # fallback when semgrep is not available
        try:
            with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
                code_text = f.read()
        except Exception:
            code_text = ""
        return fallback_scan(language, code_text, file_path)
    except Exception as e:
        return {
            "available": True,
            "error": str(e)
        }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Run semgrep with local rules")
    ap.add_argument("--lang", required=True, help="语言: python | javascript | java | c | cpp")
    ap.add_argument("file", help="待分析文件路径")
    args = ap.parse_args()

    res = analyze_with_semgrep(args.lang, args.file)
    print(json.dumps(res, ensure_ascii=False, indent=2))
