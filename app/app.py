from flask import Flask, request, render_template, jsonify
import os
import sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from static_analysis.static_analyzer import analyze_python_code
from dynamic_analysis.lang_runner import analyze_dynamically
from static_analysis.semgrep_runner import analyze_with_semgrep
from models.ensemble import ensemble_predict, predict_codebert, predict_custom
from models.codebert_model import train_codebert
from models.custom_model import train_custom_model
from transformers import RobertaTokenizer, RobertaForSequenceClassification
from models.custom_model import MLP
from models.fast_tfidf_model import FastTFIDFModel
from models.calibrators import extract_signal_features, calibrate_risk
from models.codebert_multilabel import predict_multilabel, train_multilabel, MultiLabelConfig
import torch
import tempfile
import subprocess
from report_utils import generate_report_html

app = Flask(__name__)

# Load models and tokenizers once at startup
codebert_model_path = './models/codebert_fine_tuned'
custom_model_path = './models/custom_model.pth'

# Try to load models if present; do not auto-train on startup
codebert_available = os.path.exists(codebert_model_path)
custom_available = os.path.exists(custom_model_path)

if codebert_available:
    codebert_model = RobertaForSequenceClassification.from_pretrained(codebert_model_path)
    try:
        tokenizer = RobertaTokenizer.from_pretrained(codebert_model_path)
    except Exception:
        # Fallback to base tokenizer if local tokenizer is missing
        tokenizer = RobertaTokenizer.from_pretrained('microsoft/codebert-base')
else:
    codebert_model = None
    tokenizer = None

input_size = 512
hidden_size1 = 256
hidden_size2 = 128
num_classes = 2
if custom_available:
    custom_model = MLP(input_size, hidden_size1, hidden_size2, num_classes)
    custom_model.load_state_dict(torch.load(custom_model_path))
else:
    custom_model = None

# Lightweight self-designed AI model (TF-IDF + Linear)
fast_tfidf_model = FastTFIDFModel()
fast_tfidf_available = fast_tfidf_model.available()
if fast_tfidf_available:
    try:
        fast_tfidf_model.load()
    except Exception:
        fast_tfidf_available = False

# Multilabel CodeBERT (optional, requires local finetuned dir)
multilabel_dir = "./models/codebert_multilabel_finetuned"
multilabel_available = os.path.exists(multilabel_dir)


@app.route('/')
def index():
    return render_template('index.html')

def _detect_language(code: str, preferred: str) -> str:
    # 简单启发式：根据代码结构推断语言，优先尊重前端选择
    pref = (preferred or "").lower()
    text = (code or "")[:5000]

    # C/C++ 检测
    if "#include" in text or "using namespace std" in text or "int main" in text:
        # 粗略区分：出现 << >> 或 :: 常见于 C++，否则可能是 C
        if "<<" in text or "::" in text or "std::" in text:
            return "cpp"
        return "c"

    # Java 检测
    if "public class" in text or "System.out.println" in text or "static void main" in text:
        return "java"

    # JavaScript 检测
    if "console.log" in text or "function(" in text or "=> {" in text or "require(" in text:
        return "javascript"

    # Python 检测
    if "def " in text or "import " in text or "print(" in text:
        return "python"

    # 回退为前端选择
    return pref or "python"


@app.route('/analyze', methods=['POST'])
def analyze():
    data = request.get_json()
    code = data.get('code', '')
    language = data.get('language', 'python')
    # 自动语言识别（减少默认 Python 导致的误判）
    language = _detect_language(code, language)
    
    # Save the code to a temporary file with proper extension per language
    ext_map = {
        'python': 'py',
        'javascript': 'js',
        'js': 'js',
        'java': 'java',
        'c': 'c',
        'cpp': 'cpp',
        'c++': 'cpp',
    }
    ext = ext_map.get(language.lower(), language)
    # Write code into OS temp directory to avoid Flask watchdog reloads on project files
    tmp = tempfile.NamedTemporaryFile(delete=False, suffix=f".{ext}")
    try:
        tmp.write(code.encode("utf-8", errors="ignore"))
        tmp.flush()
    finally:
        tmp.close()
    file_path = tmp.name

    # Static Analysis
    static_results = {"linters": None, "semgrep": None}
    if language == 'python':
        static_results["linters"] = analyze_python_code(file_path)
    # Use Semgrep for all supported languages (Python/JavaScript/Java/C/C++)
    static_results["semgrep"] = analyze_with_semgrep(language, file_path)

    # Dynamic Analysis (multi-language)
    dynamic_results = analyze_dynamically(language, file_path)

    # AI Model Prediction (self-designed + optional ensemble)
    ai_prediction = {
        "fast_tfidf": None,
        "multilabel": None,
        "ensemble": None
    }

    # Fast TF-IDF self model
    try:
        if fast_tfidf_available:
            prob, label = fast_tfidf_model.predict_proba(code)
            top = fast_tfidf_model.explain_top_features(code, top_k=8)
            ai_prediction["fast_tfidf"] = {
                "available": True,
                "prob": float(prob),
                "label": int(label),
                "top_features": top
            }
        else:
            ai_prediction["fast_tfidf"] = {
                "available": False,
                "reason": "FastTFIDF 未训练，请先点击前端“训练”或调用 /train_fast_tfidf"
            }
    except Exception as e:
        ai_prediction["fast_tfidf"] = {"available": False, "reason": str(e)}

    # Multilabel CodeBERT (optional)
    try:
        if multilabel_available:
            ml_probs = predict_multilabel(multilabel_dir, code)
            ai_prediction["multilabel"] = {"available": True, "probs": ml_probs}
        else:
            ai_prediction["multilabel"] = {"available": False, "reason": "多标签模型未就绪（请先训练或放置已训练目录）"}
    except Exception as e:
        ai_prediction["multilabel"] = {"available": False, "reason": str(e)}

    # Optional deep ensemble if local deep models exist
    try:
        if codebert_model and custom_model and tokenizer:
            ens = ensemble_predict(codebert_model, custom_model, tokenizer, code)
            ai_prediction["ensemble"] = {
                "available": True,
                "prediction": ens.tolist(),
                "predicted_class": int(torch.argmax(ens).item())
            }
        else:
            ai_prediction["ensemble"] = {
                "available": False,
                "reason": "深度模型未就绪（未在本地训练或网络下载受限）"
            }
    except Exception as e:
        ai_prediction["ensemble"] = {"available": False, "reason": str(e)}

    # Calibrated risk (post-hoc) using static/dynamic signals to reduce false positives
    try:
        feats = extract_signal_features(static_results, dynamic_results, code, language)
        base_prob = 0.1
        if ai_prediction.get("fast_tfidf") and ai_prediction["fast_tfidf"].get("available"):
            base_prob = float(ai_prediction["fast_tfidf"]["prob"])
        cal_prob, cal_detail = calibrate_risk(base_prob, feats)
        ai_prediction["calibrated"] = {
            "available": True,
            "prob": float(cal_prob),
            "base_prob": float(base_prob),
            "features": feats,
            "detail": cal_detail
        }
    except Exception as e:
        ai_prediction["calibrated"] = {"available": False, "reason": str(e)}

    # Clean up the temporary file
    os.remove(file_path)

    response = {
        "static_analysis": static_results,
        "dynamic_analysis": dynamic_results,
        "ai_prediction": ai_prediction,
        "language_used": language,
    }

    # Build downloadable HTML report
    response["report_html"] = generate_report_html(response)
    return jsonify(response)

@app.route('/train_fast_tfidf', methods=['POST'])
def train_fast_tfidf():
    """
    训练轻量自研模型（TF-IDF + 线性）。允许传入 sample_size 以控制训练速度。
    """
    data = request.get_json(silent=True) or {}
    sample_size = data.get('sample_size', 3000)
    try:
        meta = fast_tfidf_model.train(
            train_csv="data_processing/processed_data/codexglue_train.csv",
            sample_size=int(sample_size)
        )
        # 训练后立即标记可用
        global fast_tfidf_available
        fast_tfidf_available = True
        return jsonify({"ok": True, "meta": meta})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route('/train_codebert_multilabel', methods=['POST'])
def train_codebert_multilabel():
    """
    训练 CodeBERT 多标签模型（在子进程中执行，避免 Flask 热重载干扰）。
    支持参数：train_csv（可选），其余超参采用脚本默认值。
    """
    data = request.get_json(silent=True) or {}
    train_csv = data.get('train_csv', 'data_processing/processed_data/benchmark_java_multilabel.csv')
    # 在子进程调用，避免在主进程中导入/训练导致的 watchdog 重载
    py = sys.executable
    code = (
        "from models.codebert_multilabel import train_multilabel, MultiLabelConfig;"
        "cfg=MultiLabelConfig();"
        f"train_multilabel(r'{train_csv}', None, './models/codebert_multilabel_finetuned', cfg=cfg);"
        "print('OK')"
    )
    # prepare env with PRETRAINED_CODEBERT_DIR for subprocess
    pre_dir = os.environ.get('PRETRAINED_CODEBERT_DIR') or os.path.join(os.getcwd(), 'models', 'pretrained', 'codebert-base')
    if not os.path.isdir(pre_dir):
        # try user cache snapshot as fallback
        try:
            home = os.path.expanduser('~')
            cache = os.path.join(home, '.cache', 'huggingface', 'hub', 'models--microsoft--codebert-base', 'snapshots')
            if os.path.isdir(cache):
                snaps = sorted([os.path.join(cache, d) for d in os.listdir(cache)], key=os.path.getmtime, reverse=True)
                if snaps:
                    pre_dir = snaps[0]
        except Exception:
            pass
    env_map = dict(os.environ)
    env_map['PRETRAINED_CODEBERT_DIR'] = pre_dir
    try:
        proc = subprocess.run([py, "-c", code], capture_output=True, text=True, env=env_map)
        if proc.returncode != 0:
            return jsonify({"ok": False, "error": proc.stderr.strip() or "训练失败"}), 500
        # 标记可用
        global multilabel_available
        multilabel_available = True
        return jsonify({"ok": True, "msg": "多标签 CodeBERT 训练完成并可用"})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route('/train_codebert_binary', methods=['POST'])
def train_codebert_binary():
    """
    训练 CodeBERT 二分类模型（缺陷/正常）。在子进程中训练，完成后热加载到内存。
    """
    py = sys.executable
    code = "from models.codebert_model import train_codebert; train_codebert(); print('OK')"
    # ensure subprocess sees PRETRAINED_CODEBERT_DIR
    pre_dir = os.environ.get('PRETRAINED_CODEBERT_DIR') or os.path.join(os.getcwd(), 'models', 'pretrained', 'codebert-base')
    if not os.path.isdir(pre_dir):
        try:
            home = os.path.expanduser('~')
            cache = os.path.join(home, '.cache', 'huggingface', 'hub', 'models--microsoft--codebert-base', 'snapshots')
            if os.path.isdir(cache):
                snaps = sorted([os.path.join(cache, d) for d in os.listdir(cache)], key=os.path.getmtime, reverse=True)
                if snaps:
                    pre_dir = snaps[0]
        except Exception:
            pass
    env_map = dict(os.environ)
    env_map['PRETRAINED_CODEBERT_DIR'] = pre_dir
    try:
        proc = subprocess.run([py, "-c", code], capture_output=True, text=True, env=env_map)
        if proc.returncode != 0:
            return jsonify({"ok": False, "error": proc.stderr.strip() or "训练失败"}), 500
        # 训练完成后热加载
        global codebert_model, tokenizer, codebert_available
        codebert_model = RobertaForSequenceClassification.from_pretrained(codebert_model_path)
        try:
            tokenizer = RobertaTokenizer.from_pretrained(codebert_model_path)
        except Exception:
            tokenizer = RobertaTokenizer.from_pretrained('microsoft/codebert-base')
        codebert_available = True
        return jsonify({"ok": True, "msg": "CodeBERT 二分类模型已训练并加载"})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500

@app.route('/train_custom_mlp', methods=['POST'])
def train_custom_mlp():
    """
    训练自建 MLP 模型（融合分支）。在子进程中训练，完成后热加载到内存。
    """
    py = sys.executable
    code = "from models.custom_model import train_custom_model; train_custom_model(); print('OK')"
    try:
        proc = subprocess.run([py, "-c", code], capture_output=True, text=True)
        if proc.returncode != 0:
            return jsonify({"ok": False, "error": proc.stderr.strip() or "训练失败"}), 500
        # 训练完成后热加载
        global custom_model, custom_available
        input_size = 512
        hidden_size1 = 256
        hidden_size2 = 128
        num_classes = 2
        mdl = MLP(input_size, hidden_size1, hidden_size2, num_classes)
        mdl.load_state_dict(torch.load(custom_model_path))
        custom_model = mdl
        custom_available = True
        return jsonify({"ok": True, "msg": "自建 MLP 模型已训练并加载"})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e)}), 500


# 错误类型说明页面
def _error_type_docs():
    cfg = MultiLabelConfig()
    # 说明字典（可根据需要扩展）
    docs = {
        "memory_leak": {
            "name": "内存泄漏",
            "desc": "程序未正确释放分配的内存，导致内存占用持续增长。常见于 C/C++ 中 new/malloc 后未 delete/free。",
            "examples": ["int* p=new int(1); /* 未 delete */", "char* p=(char*)malloc(100); /* 未 free */"],
            "mitigation": "严格遵循资源所有权，使用智能指针（C++）或 RAII；在异常路径也释放资源。"
        },
        "null_pointer": {
            "name": "空指针解引用",
            "desc": "对为空的指针或引用进行访问，导致崩溃或未定义行为。",
            "examples": ["int* p=NULL; int x=*p;"],
            "mitigation": "使用空值检查、Optional 包装或断言；初始化变量后再使用。"
        },
        "buffer_overflow": {
            "name": "缓冲区溢出",
            "desc": "写入数据超过目标缓冲区大小，导致越界覆盖。",
            "examples": ["char buf[4]; strcpy(buf, \"overflow\");"],
            "mitigation": "使用安全 API（snprintf/strlcpy），检查长度并限制输入。"
        },
        "double_free": {
            "name": "二次释放",
            "desc": "同一指针被重复释放，可能导致内存管理结构破坏。",
            "examples": ["char* p=malloc(10); free(p); free(p);"],
            "mitigation": "释放后置空指针；避免多重所有权不清导致重复释放。"
        },
        "uninitialized_var": {
            "name": "未初始化变量",
            "desc": "变量在未赋值情况下被读取，导致非确定性行为。",
            "examples": ["int x; if(x){ return 1; }"],
            "mitigation": "所有变量声明后立刻初始化；启用编译器告警。"
        },
        "format_string": {
            "name": "格式化字符串漏洞",
            "desc": "将用户输入直接作为格式化字符串，可能造成信息泄露或崩溃。",
            "examples": ["printf(user_input);"],
            "mitigation": "使用固定格式字符串并将用户输入作为参数。"
        },
        "command_injection": {
            "name": "命令注入",
            "desc": "未处理的输入拼接到系统命令中执行，攻击者可执行任意命令。",
            "examples": ["os.system(user_input)", "Runtime.getRuntime().exec(userInput)"],
            "mitigation": "避免拼接命令；使用安全库或白名单；对输入进行严格校验。"
        },
        "path_traversal": {
            "name": "路径穿越",
            "desc": "使用未校验的路径读写文件，攻击者可越界访问敏感文件。",
            "examples": ["open('../../etc/passwd')"],
            "mitigation": "规范化路径并限定根目录，拒绝包含 .. 等穿越片段的输入。"
        },
        "sql_injection": {
            "name": "SQL 注入",
            "desc": "未使用参数化查询，将输入拼接到 SQL 中，攻击者可操控数据库。",
            "examples": ["query='select * from users where name='+user"],
            "mitigation": "使用预编译语句/ORM 参数绑定；对输入进行类型和长度校验。"
        },
        "xss": {
            "name": "跨站脚本（XSS）",
            "desc": "将未转义的用户输入插入到页面，导致脚本被执行。",
            "examples": ["element.innerHTML = user_input"],
            "mitigation": "对 HTML/JS 上下文进行转义；使用安全模板引擎；开启 CSP。"
        },
        "weak_hash": {
            "name": "弱哈希算法",
            "desc": "使用 MD5/SHA1 等弱哈希用于安全目的，易被碰撞或逆向。",
            "examples": ["MessageDigest.getInstance(\"MD5\")"],
            "mitigation": "使用 SHA-256 以上或更安全算法；结合盐与拉伸。"
        },
        "weak_crypto": {
            "name": "弱加密算法/模式",
            "desc": "使用不安全的加密模式（如 AES-ECB）或过时算法。",
            "examples": ["Cipher.getInstance(\"AES/ECB/PKCS5Padding\")"],
            "mitigation": "使用 CBC/GCM 等安全模式并正确管理 IV/密钥。"
        },
        "insecure_random": {
            "name": "不安全随机数",
            "desc": "使用不适合安全场景的随机数生成器（如 Math.random/random）。",
            "examples": ["random.random()", "Math.random()"],
            "mitigation": "使用加密安全随机数（如 java.security.SecureRandom、secrets）。"
        },
        "insecure_deserialization": {
            "name": "不安全反序列化",
            "desc": "反序列化未信任数据，可能执行恶意代码或破坏对象图。",
            "examples": ["pickle.loads(data)"],
            "mitigation": "避免反序列化不可信数据；使用安全替代（JSON 严格模式）。"
        },
        "rce": {
            "name": "远程代码执行（RCE）",
            "desc": "通过未校验输入或不安全 API 导致任意代码执行。",
            "examples": ["eval(user_input)", "exec(...)"],
            "mitigation": "禁用 eval/exec；输入白名单；最小权限原则。"
        },
    }
    types = []
    for k in cfg.defect_types:
        info = docs.get(k, {"name": k, "desc": "暂无说明", "examples": [], "mitigation": ""})
        types.append({"key": k, **info})
    return types


@app.route('/types')
def types_page():
    return render_template('types.html', types=_error_type_docs())

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
