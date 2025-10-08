import os
import shutil
import subprocess
import tempfile
import time
from typing import Dict, Any, Optional

try:
    import psutil  # Resource monitoring
except Exception:
    psutil = None


def _monitor_process(proc: subprocess.Popen) -> Dict[str, Any]:
    """
    Monitor CPU and memory while process is running.
    """
    start = time.time()
    cpu_usage = []
    mem_usage = []

    p = None
    if psutil:
        try:
            p = psutil.Process(proc.pid)
        except Exception:
            p = None

    while proc.poll() is None:
        if p:
            try:
                cpu_usage.append(p.cpu_percent(interval=0.1))
                mem_usage.append(p.memory_info().rss / 1024 / 1024)  # MB
            except psutil.NoSuchProcess:
                break
        else:
            # Fallback sleep to avoid busy loop
            time.sleep(0.1)

    end = time.time()
    stdout, stderr = proc.communicate()

    return {
        "stdout": (stdout.decode(errors="replace") if isinstance(stdout, (bytes, bytearray)) else str(stdout)),
        "stderr": (stderr.decode(errors="replace") if isinstance(stderr, (bytes, bytearray)) else str(stderr)),
        "execution_time": end - start,
        "avg_cpu_usage": (sum(cpu_usage) / len(cpu_usage)) if cpu_usage else 0.0,
        "max_cpu_usage": max(cpu_usage) if cpu_usage else 0.0,
        "avg_mem_usage_mb": (sum(mem_usage) / len(mem_usage)) if mem_usage else 0.0,
        "max_mem_usage_mb": max(mem_usage) if mem_usage else 0.0,
        "psutil_available": psutil is not None,
    }


def _which(cmd: str) -> Optional[str]:
    """
    Cross-platform which.
    """
    try:
        return shutil.which(cmd)
    except Exception:
        return None


def analyze_dynamically(language: str, file_path: str) -> Dict[str, Any]:
    """
    Dynamic analysis for multiple languages:
      - python: run with python
      - javascript: run with node
      - java: compile with javac then run with java (expects class Main if file named Main.java)
      - c: compile with gcc to temp exe then run
      - cpp: compile with g++ to temp exe then run

    Returns dict containing compile and run outputs, resource usage, and tool availability.
    """
    lang = (language or "").lower()
    result: Dict[str, Any] = {"language": lang, "compile": None, "run": None}

    # Python
    if lang == "python":
        python_cmd = _which("python") or _which("python3")
        if not python_cmd:
            return {
                "language": lang,
                "available": False,
                "reason": "未找到 Python 可执行文件（请在虚拟环境内确保 python 可用）",
            }
        try:
            proc = subprocess.Popen([python_cmd, file_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            run_stats = _monitor_process(proc)
            result["run"] = {
                "returncode": proc.returncode,
                **run_stats,
            }
            result["available"] = True
            return result
        except FileNotFoundError:
            return {
                "language": lang,
                "available": False,
                "reason": "python 不可用或路径错误",
            }
        except Exception as e:
            return {
                "language": lang,
                "available": True,
                "error": str(e),
            }

    # JavaScript (Node)
    if lang in ("javascript", "js"):
        node_cmd = _which("node")
        if not node_cmd:
            return {
                "language": lang,
                "available": False,
                "reason": "未找到 Node.js（node），请安装或加入 PATH",
            }
        try:
            proc = subprocess.Popen([node_cmd, file_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            run_stats = _monitor_process(proc)
            result["run"] = {
                "returncode": proc.returncode,
                **run_stats,
            }
            result["available"] = True
            return result
        except FileNotFoundError:
            return {
                "language": lang,
                "available": False,
                "reason": "node 不可用或路径错误",
            }
        except Exception as e:
            return {
                "language": lang,
                "available": True,
                "error": str(e),
            }

    # Java
    if lang == "java":
        javac = _which("javac")
        java = _which("java")
        if not javac or not java:
            return {
                "language": lang,
                "available": False,
                "reason": "未找到 javac/java，请安装 JDK 并加入 PATH",
                "tools": {"javac": bool(javac), "java": bool(java)},
            }
        tmpdir = tempfile.mkdtemp(prefix="dyn_java_")
        try:
            # Compile
            compile_proc = subprocess.Popen([javac, file_path], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            compile_out = compile_proc.communicate()
            compile_info = {
                "returncode": compile_proc.returncode,
                "stdout": compile_out[0].decode(errors="replace"),
                "stderr": compile_out[1].decode(errors="replace"),
            }
            result["compile"] = compile_info

            if compile_proc.returncode != 0:
                result["available"] = True
                result["run"] = None
                return result

            # Assume file is Main.java; if not, try to infer class name from filename
            base = os.path.basename(file_path)
            cls_name, ext = os.path.splitext(base)
            # Run
            proc = subprocess.Popen([java, "-cp", os.path.dirname(file_path), cls_name],
                                    stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            run_stats = _monitor_process(proc)
            result["run"] = {
                "returncode": proc.returncode,
                **run_stats,
            }
            result["available"] = True
            return result
        finally:
            try:
                shutil.rmtree(tmpdir)
            except Exception:
                pass

    # C
    if lang == "c":
        gcc = _which("gcc")
        if not gcc:
            return {
                "language": lang,
                "available": False,
                "reason": "未找到 gcc，请安装并加入 PATH（Windows 可安装 MinGW 或 MSYS2）",
            }
        out_exe = os.path.join(tempfile.gettempdir(), "dyn_c_run.exe" if os.name == "nt" else "dyn_c_run.out")
        compile_proc = subprocess.Popen([gcc, file_path, "-o", out_exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        compile_out = compile_proc.communicate()
        compile_info = {
            "returncode": compile_proc.returncode,
            "stdout": compile_out[0].decode(errors="replace"),
            "stderr": compile_out[1].decode(errors="replace"),
        }
        result["compile"] = compile_info

        if compile_proc.returncode != 0:
            result["available"] = True
            result["run"] = None
            return result

        try:
            proc = subprocess.Popen([out_exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            run_stats = _monitor_process(proc)
            result["run"] = {
                "returncode": proc.returncode,
                **run_stats,
            }
            result["available"] = True
            return result
        finally:
            try:
                os.remove(out_exe)
            except Exception:
                pass

    # C++
    if lang in ("cpp", "c++"):
        gpp = _which("g++")
        if not gpp:
            return {
                "language": lang,
                "available": False,
                "reason": "未找到 g++，请安装并加入 PATH（Windows 可安装 MinGW 或 MSYS2）",
            }
        out_exe = os.path.join(tempfile.gettempdir(), "dyn_cpp_run.exe" if os.name == "nt" else "dyn_cpp_run.out")
        compile_proc = subprocess.Popen([gpp, file_path, "-o", out_exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        compile_out = compile_proc.communicate()
        compile_info = {
            "returncode": compile_proc.returncode,
            "stdout": compile_out[0].decode(errors="replace"),
            "stderr": compile_out[1].decode(errors="replace"),
        }
        result["compile"] = compile_info

        if compile_proc.returncode != 0:
            result["available"] = True
            result["run"] = None
            return result

        try:
            proc = subprocess.Popen([out_exe], stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            run_stats = _monitor_process(proc)
            result["run"] = {
                "returncode": proc.returncode,
                **run_stats,
            }
            result["available"] = True
            return result
        finally:
            try:
                os.remove(out_exe)
            except Exception:
                pass

    # Unsupported language
    return {
        "language": lang,
        "available": False,
        "reason": f"暂未支持该语言的动态检测: {language}",
    }
