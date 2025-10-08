import math
import re
from typing import Dict, Any, Tuple


def _sigmoid(x: float) -> float:
    try:
        return 1.0 / (1.0 + math.exp(-x))
    except OverflowError:
        return 0.0 if x < 0 else 1.0


DANGEROUS_PATTERNS = {
    "python": [
        r"\beval\s*\(",
        r"\bexec\s*\(",
        r"\bos\.system\s*\(",
        r"\bsubprocess\.(run|Popen|call)\s*\([^)]*shell\s*=\s*True",
        r"\bpickle\.loads?\s*\(",
        r"\byaml\.load\s*\(",
    ],
    "javascript": [
        r"\beval\s*\(",
        r"\bnew\s+Function\s*\(",
        r"\b(child_process|require\(['\"]child_process['\"]\))\.(exec|execSync)\s*\(",
        r"\bchild_process\.(spawn|spawnSync)\s*\([^)]*shell\s*:\s*true",
        r"\.innerHTML\s*=",
        r"\bdocument\.write\s*\(",
    ],
    "java": [
        r"\bRuntime\.getRuntime\(\)\.exec\s*\(",
        r"\bnew\s+ProcessBuilder\s*\(",
        r"\bCipher\.getInstance\(['\"](DES|RC4|AES/ECB/PKCS5Padding)['\"]",
        r"\bMessageDigest\.getInstance\(['\"](MD5|SHA1)['\"]",
        r"\bObjectInputStream\s*\(\s*",
    ],
    "c": [
        r"\bstrcpy\s*\(",
        r"\bstrcat\s*\(",
        r"\bgets\s*\(",
        r"\bsprintf\s*\(",
        r"\bvsprintf\s*\(",
        r"\bsystem\s*\(",
        r"\bpopen\s*\(",
    ],
    "cpp": [
        r"\bstrcpy\s*\(",
        r"\bstrcat\s*\(",
        r"\bgets\s*\(",
        r"\bsprintf\s*\(",
        r"\bvsprintf\s*\(",
        r"\b(std::)?system\s*\(",
        r"\bpopen\s*\(",
        r"\bdelete\s+\w+\s*;\s*.*\bdelete\s+\w+\s*;",
    ],
}


def _count_dangerous_apis(code: str, language: str) -> int:
    lang = (language or "").lower()
    pats = DANGEROUS_PATTERNS.get(lang, [])
    cnt = 0
    for p in pats:
        try:
            if re.search(p, code):
                cnt += 1
        except re.error:
            continue
    return cnt


def _is_hello_world(code: str, language: str, dyn_out: Dict[str, Any]) -> bool:
    lang = (language or "").lower()
    text = (code or "").lower()
    stdouts = ""
    try:
        if dyn_out and dyn_out.get("run"):
            stdouts = (dyn_out["run"].get("stdout") or "").lower()
    except Exception:
        pass

    # Generic "hello world" in stdout
    hello_out = ("hello world" in stdouts)

    if lang in ("c", "cpp"):
        return ("#include" in text and "cout" in text or "printf" in text) and hello_out
    if lang == "java":
        return ("public class" in text and "system.out.println" in text) and hello_out
    if lang == "javascript":
        return ("console.log" in text) and hello_out
    if lang == "python":
        return ("print(" in text) and hello_out
    return hello_out


def extract_signal_features(static_results: Dict[str, Any], dynamic_results: Dict[str, Any], code: str, language: str) -> Dict[str, float]:
    # Semgrep counts
    sem = (static_results or {}).get("semgrep") or {}
    sem_findings = 0
    sev_hi = 0
    try:
        res = (sem.get("findings") or {}).get("results") or []
        sem_findings = len(res)
        for item in res:
            sev = ((item.get("extra") or {}).get("severity") or "").upper()
            if sev in ("ERROR", "HIGH", "CRITICAL"):
                sev_hi += 1
    except Exception:
        pass

    # Linters signals (Python only)
    lin = (static_results or {}).get("linters") or {}
    pylint_rc = None
    bandit_rc = None
    try:
        if lin.get("pylint") and lin["pylint"].get("available") is not False:
            pylint_rc = int(lin["pylint"].get("returncode"))
    except Exception:
        pylint_rc = None
    try:
        if lin.get("bandit") and lin["bandit"].get("available") is not False:
            bandit_rc = int(lin["bandit"].get("returncode"))
    except Exception:
        bandit_rc = None

    # Dynamic signals
    dyn = dynamic_results or {}
    comp_rc = None
    run_rc = None
    stderr_len = 0
    try:
        if dyn.get("compile"):
            comp_rc = int(dyn["compile"].get("returncode"))
        if dyn.get("run"):
            run_rc = int(dyn["run"].get("returncode"))
            stderr_len = len((dyn["run"].get("stderr") or ""))
    except Exception:
        pass

    # Dangerous API heuristics
    dang = _count_dangerous_apis(code or "", language or "")

    return {
        "semgrep_findings": float(sem_findings),
        "semgrep_severity_high": float(sev_hi),
        "pylint_bad": 1.0 if (pylint_rc is not None and pylint_rc != 0) else 0.0,
        "bandit_bad": 1.0 if (bandit_rc is not None and bandit_rc != 0) else 0.0,
        "compile_failed": 1.0 if (comp_rc is not None and comp_rc != 0) else 0.0,
        "runtime_failed": 1.0 if (run_rc is not None and run_rc != 0) else 0.0,
        "stderr_flag": 1.0 if stderr_len > 0 else 0.0,
        "dangerous_api_cnt": float(dang),
        "code_len_k": max(1.0, len(code or "") / 1000.0),
        "hello_world": 1.0 if _is_hello_world(code, language, dynamic_results) else 0.0,
    }


def calibrate_risk(tfidf_prob: float, feats: Dict[str, float]) -> Tuple[float, Dict[str, float]]:
    """
    依据静/动/启发式信号对轻量模型概率做后验校准，降低 Hello World 等干净样本的误报：
    - 无 semgrep 命中且编译/运行成功且无 stderr → 强降权
    - 发现高危命中/危险 API/运行失败 → 提升权重
    - 长代码适当放大 semgrep 权重，短样本抑制波动
    返回 calibrated_prob, detail_weights
    """
    p = float(tfidf_prob)

    semgrep = feats.get("semgrep_findings", 0.0)
    sem_hi = feats.get("semgrep_severity_high", 0.0)
    pyl_bad = feats.get("pylint_bad", 0.0)
    ban_bad = feats.get("bandit_bad", 0.0)
    comp_fail = feats.get("compile_failed", 0.0)
    run_fail = feats.get("runtime_failed", 0.0)
    stderr_flag = feats.get("stderr_flag", 0.0)
    dang = feats.get("dangerous_api_cnt", 0.0)
    code_len_k = feats.get("code_len_k", 1.0)

    # 动态调权（可后续学习）
    w0 = -1.25  # 偏置：默认更保守
    w_tfidf = 2.2
    w_sem = 0.6 * min(2.0, code_len_k)      # 长代码 semgrep 更可信
    w_sem_hi = 0.9 * min(2.0, code_len_k)
    w_lin = 0.5
    w_dyn_fail = 0.8
    w_stderr = 0.4
    w_dang = 0.9
    w_clean_bonus = -1.2  # 干净信号的强惩罚
    w_hello = -1.5        # Hello world 额外惩罚（演示/样例代码）

    z = (
        w0
        + w_tfidf * p
        + w_sem * math.log1p(semgrep)
        + w_sem_hi * sem_hi
        + w_lin * (pyl_bad + ban_bad)
        + w_dyn_fail * (comp_fail + run_fail)
        + w_stderr * stderr_flag
        + w_dang * math.log1p(dang)
    )

    # 干净加成：无命中、无 stderr、编译/运行成功时强降权
    if semgrep == 0.0 and sem_hi == 0.0 and stderr_flag == 0.0 and comp_fail == 0.0 and run_fail == 0.0 and dang == 0.0:
        z += w_clean_bonus
    # Hello world 进一步降权
    if feats.get("hello_world", 0.0) > 0.0:
        z += w_hello

    prob = _sigmoid(z)
    details = {
        "z": z,
        "tfidf_prob": p,
        "semgrep_findings": semgrep,
        "semgrep_severity_high": sem_hi,
        "pylint_bad": pyl_bad,
        "bandit_bad": ban_bad,
        "compile_failed": comp_fail,
        "runtime_failed": run_fail,
        "stderr_flag": stderr_flag,
        "dangerous_api_cnt": dang,
        "code_len_k": code_len_k,
        "weights": {
            "w0": w0, "w_tfidf": w_tfidf, "w_sem": w_sem, "w_sem_hi": w_sem_hi,
            "w_lin": w_lin, "w_dyn_fail": w_dyn_fail, "w_stderr": w_stderr,
            "w_dang": w_dang, "w_clean_bonus": w_clean_bonus, "w_hello": w_hello
        }
    }
    return prob, details
