import subprocess
import json

def analyze_python_code(file_path):
    """
    Analyzes Python code using pylint and bandit.
    Gracefully handles missing tools and JSON parse errors.
    """
    results = {}

    # Run pylint
    try:
        pylint_output = subprocess.run(
            ['pylint', file_path],
            capture_output=True, text=True
        )
        results["pylint"] = {
            "available": True,
            "returncode": pylint_output.returncode,
            "stdout": pylint_output.stdout,
            "stderr": pylint_output.stderr
        }
    except FileNotFoundError:
        results["pylint"] = {
            "available": False,
            "reason": "pylint 未安装（可在虚拟环境内 pip install pylint）"
        }
    except Exception as e:
        results["pylint"] = {
            "available": True,
            "error": str(e)
        }

    # Run bandit
    try:
        bandit_output = subprocess.run(
            ['bandit', '-r', file_path, '-f', 'json'],
            capture_output=True, text=True
        )
        try:
            bandit_results = json.loads(bandit_output.stdout or "{}")
        except json.JSONDecodeError:
            bandit_results = {
                "parse_error": True,
                "stdout_head": bandit_output.stdout[:1000],
                "stderr_head": bandit_output.stderr[:1000]
            }
        results["bandit"] = {
            "available": True,
            "returncode": bandit_output.returncode,
            "results": bandit_results
        }
    except FileNotFoundError:
        results["bandit"] = {
            "available": False,
            "reason": "bandit 未安装（可在虚拟环境内 pip install bandit）"
        }
    except Exception as e:
        results["bandit"] = {
            "available": True,
            "error": str(e)
        }

    return results

if __name__ == '__main__':
    # Create a dummy python file to test
    with open('test.py', 'w') as f:
        f.write("import os\n\nos.system('ls')\n")
    
    results = analyze_python_code('test.py')
    print(json.dumps(results, indent=4))
