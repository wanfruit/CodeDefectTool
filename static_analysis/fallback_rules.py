import re
from typing import List, Dict, Any, Tuple


# 轻量本地规则（正则），用于 semgrep 不可用时的后备静态扫描
# 每条规则: (id, severity, message, compiled_regex_list)
FALLBACK_RULES: Dict[str, List[Tuple[str, str, str, List[re.Pattern]]]] = {
    "python": [
        ("py.eval.exec", "ERROR", "使用 eval/exec 存在代码执行风险", [re.compile(r"\beval\s*\("), re.compile(r"\bexec\s*\(")]),
        ("py.os.system", "WARNING", "os.system 可能导致命令注入", [re.compile(r"\bos\.system\s*\(")]),
        ("py.subprocess.shell_true", "ERROR", "subprocess.* shell=True 可能导致命令注入",
         [re.compile(r"\bsubprocess\.(run|Popen|call)\s*\([^)]*shell\s*=\s*True", re.I)]),
        ("py.pickle.loads", "ERROR", "不安全反序列化（pickle）", [re.compile(r"\bpickle\.loads?\s*\(")]),
        ("py.yaml.load", "ERROR", "yaml.load 请改用 yaml.safe_load", [re.compile(r"\byaml\.load\s*\(")]),
        ("py.weak.hash", "WARNING", "弱哈希算法（MD5/SHA1）", [re.compile(r"\bhashlib\.(md5|sha1)\s*\(")]),
        ("py.insecure.random", "WARNING", "random.* 不适合安全用途", [re.compile(r"\brandom\.(random|randint|randrange|choice)\s*\(")])
    ],
    "javascript": [
        ("js.eval", "ERROR", "使用 eval 存在代码执行风险", [re.compile(r"\beval\s*\(")]),
        ("js.new.function", "ERROR", "使用 new Function 存在代码执行风险", [re.compile(r"\bnew\s+Function\s*\(")]),
        ("js.cp.exec", "ERROR", "child_process.exec/execSync 可能导致命令注入",
         [re.compile(r"\b(child_process|require\(['\"]child_process['\"]\))\.(exec|execSync)\s*\(")]),
        ("js.cp.spawn.shell", "ERROR", "child_process.spawn/sync shell:true 注入风险",
         [re.compile(r"\bchild_process\.(spawn|spawnSync)\s*\([^)]*shell\s*:\s*true", re.I)]),
        ("js.innerHTML", "ERROR", "直接赋值 innerHTML 可能导致 XSS", [re.compile(r"\.innerHTML\s*=")]),
        ("js.document.write", "WARNING", "document.write 可能导致 XSS", [re.compile(r"\bdocument\.write\s*\(")]),
        ("js.weak.hash", "WARNING", "弱哈希算法（MD5/SHA1）", [re.compile(r"crypto\.createHash\(['\"](md5|sha1)['\"]\)")] )
    ],
    "java": [
        ("java.runtime.exec", "ERROR", "Runtime.exec 外部命令执行风险", [re.compile(r"\bRuntime\.getRuntime\(\)\.exec\s*\(")]),
        ("java.processbuilder", "ERROR", "ProcessBuilder 外部命令执行风险", [re.compile(r"\bnew\s+ProcessBuilder\s*\(")]),
        ("java.weak.hash", "WARNING", "弱哈希算法（MD5/SHA1）", [re.compile(r"MessageDigest\.getInstance\(['\"](MD5|SHA1)['\"]\)")]),
        ("java.insecure.cipher", "ERROR", "不安全加密算法/模式", [re.compile(r"Cipher\.getInstance\(['\"](DES|RC4|AES/ECB/PKCS5Padding)['\"]")]),
        ("java.unsafe.deserialize", "ERROR", "ObjectInputStream 反序列化风险", [re.compile(r"\bObjectInputStream\b")])
    ],
    "c": [
        ("c.strcpy", "ERROR", "strcpy 可能导致缓冲区溢出", [re.compile(r"\bstrcpy\s*\(")]),
        ("c.strcat", "ERROR", "strcat 可能导致缓冲区溢出", [re.compile(r"\bstrcat\s*\(")]),
        ("c.gets", "ERROR", "gets 不安全，可能溢出", [re.compile(r"\bgets\s*\(")]),
        ("c.sprintf", "ERROR", "sprintf 未限制长度，可能溢出", [re.compile(r"\bsprintf\s*\(")]),
        ("c.vsprintf", "ERROR", "vsprintf 未限制长度，可能溢出", [re.compile(r"\bvsprintf\s*\(")]),
        ("c.system", "WARNING", "system 外部命令执行风险", [re.compile(r"\bsystem\s*\(")]),
        ("c.popen", "WARNING", "popen 外部命令执行风险", [re.compile(r"\bpopen\s*\(")])
    ],
    "cpp": [
        ("cpp.strcpy", "ERROR", "strcpy 可能导致缓冲区溢出", [re.compile(r"\bstrcpy\s*\(")]),
        ("cpp.strcat", "ERROR", "strcat 可能导致缓冲区溢出", [re.compile(r"\bstrcat\s*\(")]),
        ("cpp.gets", "ERROR", "gets 不安全，可能溢出", [re.compile(r"\bgets\s*\(")]),
        ("cpp.sprintf", "ERROR", "sprintf 未限制长度，可能溢出", [re.compile(r"\bsprintf\s*\(")]),
        ("cpp.vsprintf", "ERROR", "vsprintf 未限制长度，可能溢出", [re.compile(r"\bvsprintf\s*\(")]),
        ("cpp.system", "WARNING", "system 外部命令执行风险", [re.compile(r"\b(std::)?system\s*\(")]),
        ("cpp.popen", "WARNING", "popen 外部命令执行风险", [re.compile(r"\bpopen\s*\(")])
    ]
}


def fallback_scan(language: str, code: str, file_path: str = "code") -> Dict[str, Any]:
    lang = (language or "").lower()
    rules = FALLBACK_RULES.get(lang, [])
    results = []
    for rid, sev, msg, patterns in rules:
        for pat in patterns:
            m = pat.search(code)
            if m:
                # 估算行号
                start_idx = m.start()
                line = code.count("\n", 0, start_idx) + 1
                results.append({
                    "check_id": f"fallback.{rid}",
                    "path": file_path,
                    "start": {"line": line, "col": 1},
                    "extra": {"message": msg, "severity": sev}
                })
                break  # 命中其一即可
    return {
        "available": True,
        "returncode": 0,
        "findings": {"results": results},
        "stderr": ""
    }
