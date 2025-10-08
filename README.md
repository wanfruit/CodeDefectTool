# 代码缺陷检测系统（多语言 | 静/动态分析 | 深度融合）

本项目集成：
- 多语言静态分析（Semgrep + 规则集，Python 可选 Pylint/Bandit）
- 多语言动态分析（Python/JavaScript/Java/C/C++ 运行与资源监控）
- 机器学习检测：
  - 轻量 Fast TF‑IDF 模型（快速可用）
  - CodeBERT 二分类（本地微调）
  - 自建 MLP 融合（与 CodeBERT 融合）
  - 多标签 CodeBERT（15 类缺陷概率，可选）

已适配离线优先，支持本地预训练权重目录，避免联网下载失败。

---

## 一、在新电脑上部署运行（Windows 10/11 + VSCode）

以下命令默认在 PowerShell 终端执行（VSCode 内置终端可直接使用）。

1) 解压并打开工程目录  
- 用 VSCode 打开“项目根目录”（包含 README.md 的文件夹）
- 需要自行下载并解压BenchmarkJava-master、CodeXGLUE-main、MSR_20_Code_vulnerability_CSV_Dataset-master、ReVeal-master等开源代码数据集

2) 创建项目专用虚拟环境（不影响外界）
```
python -m venv coco_env
.\coco_env\Scripts\Activate.ps1
```
激活成功后，终端前缀会出现 `(coco_env)`。

3) 安装依赖
```
python -m pip install --upgrade pip
pip install -r requirements.txt
```
如网络受限导致安装缓慢，可换源：
```
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
pip install -r requirements.txt
```

4) 准备本地 CodeBERT 预训练目录（离线优先）
- 目标目录：`models/pretrained/codebert-base`
- 如果你是从原电脑打包带来且该目录已经存在，可跳过本步骤
- 若新电脑此前已在本机 HuggingFace 缓存中下载过 CodeBERT，可一键复制：
```
python scripts/copy_cached_codebert.py
```
执行成功后，`models/pretrained/codebert-base` 目录应包含：
- tokenizer.json / merges.txt / vocab.json / special_tokens_map.json / tokenizer_config.json
- model.safetensors（或 pytorch_model.bin）
- config.json

如果你需要完全离线迁移：可直接从老电脑拷贝整个 `models/pretrained/codebert-base` 目录到新电脑相同位置（保持路径一致）。  
若允许联网下载（不推荐离线场景），可用以下命令直接拉取并保存到项目内（可能较慢）：
```
python -c "from transformers import AutoTokenizer, AutoModel; import os; p='models/pretrained/codebert-base'; os.makedirs(p, exist_ok=True); AutoTokenizer.from_pretrained('microsoft/codebert-base').save_pretrained(p); AutoModel.from_pretrained('microsoft/codebert-base').save_pretrained(p)"
```

5) 设置本地预训练目录环境变量（当前会话 + 永久）
- 当前 PowerShell 会话设置：
```
$proj = (Get-Location).Path
$pre  = Join-Path $proj "models\pretrained\codebert-base"
$env:PRETRAINED_CODEBERT_DIR = $pre
```
- 永久写入（下次打开终端仍然生效）：
```
setx PRETRAINED_CODEBERT_DIR "$pre"
```
注意：`setx` 后需新开一个终端才会读取新环境变量；当前会话已用 `$env:` 设置可立即生效。

6) 生成最小演示训练数据（可选，已提供一键脚本）
```
python scripts/prepare_tiny_datasets.py
```
执行后，会在 `data_processing/processed_data/` 下生成：
- `codexglue_train.csv` / `codexglue_valid.csv`（二分类）
- `benchmark_java_multilabel.csv`（多标签）

你也可以替换为更大更真实的数据集（保持相同列名）。

7) 启动后端服务（Flask）
```
python app/app.py
```
- 服务地址：http://127.0.0.1:5000  
- 已关闭自动重载对训练的干扰（use_reloader=False），稳定训练。

8) 打开浏览器访问前端  
- 在页面选择语言、粘贴代码或上传文件，点击“开始检测”。  
- 也可先训练模型再检测（推荐顺序见下一节）。

---

## 二、训练与启用模型（命令行方式）

你也可以直接使用页面上的“训练”按钮。以下为等价的命令行调用方式（PowerShell，使用 `curl.exe`）：

- 训练轻量 Fast TF‑IDF 模型（可调样本数，默认 3000；也可先用 tiny 集合演示）
```
curl.exe -s -X POST http://127.0.0.1:5000/train_fast_tfidf -H "Content-Type: application/json" -d "{\"sample_size\": 3000}"
```

- 训练 CodeBERT 二分类（使用本地预训练目录 + 本地 CSV）
```
curl.exe -s -X POST http://127.0.0.1:5000/train_codebert_binary -H "Content-Type: application/json" -d "{}"
```
成功后会将模型保存到 `./models/codebert_fine_tuned`，并热加载到内存。

- 训练自建 MLP（融合分支，使用本地数据）
```
curl.exe -s -X POST http://127.0.0.1:5000/train_custom_mlp -H "Content-Type: application/json" -d "{}"
```
成功后会保存到 `./models/custom_model.pth`，并热加载到内存。

- 训练多标签 CodeBERT（可选；使用 `benchmark_java_multilabel.csv`）
```
curl.exe -s -X POST http://127.0.0.1:5000/train_codebert_multilabel -H "Content-Type: application/json" -d "{}"
```
成功后会保存到 `./models/codebert_multilabel_finetuned`，页面将显示 15 类缺陷概率表。

训练完成后，回到页面点击“开始检测”，右侧“AI Prediction”卡中将显示：
- Calibrated Risk（后验校准）
- Fast TF‑IDF（轻量模型）
- 深度融合（CodeBERT + MLP）：预测向量与类别
- 多标签概率（若已训练）

---

## 三、动态分析与静态分析依赖（可选增强）

- JavaScript 动态分析（运行 Node.js）  
  安装 Node.js（任选其一）：
  ```
  winget install OpenJS.NodeJS
  ```
- Java 动态分析（编译/运行）  
  安装 JDK（任选其一）：
  ```
  winget install Oracle.JDK
  ```
- C/C++ 动态分析（编译/运行）  
  Windows 推荐 MSYS2 或 MinGW（示例为 MSYS2）：
  ```
  winget install MSYS2.MSYS2
  # 打开 MSYS2 shell 后安装编译器（示例，具体以 MSYS2 实际包名为准）：
  # pacman -S --needed mingw-w64-ucrt-x86_64-gcc
  ```
- Python 静态分析（可选，用于 linters 小节）：
  ```
  pip install pylint bandit
  ```
- Semgrep（跨语言静态规则引擎）：
  ```
  pip install semgrep
  ```
  未安装对应工具时，页面会显示“不可用”提示，不影响其他语言/模块使用。

---

## 四、常见问题与排查

- 浏览器上仍显示“深度模型未就绪”
  - 先用命令行完成训练：
    ```
    curl.exe -s -X POST http://127.0.0.1:5000/train_codebert_binary -H "Content-Type: application/json" -d "{}"
    curl.exe -s -X POST http://127.0.0.1:5000/train_custom_mlp -H "Content-Type: application/json" -d "{}"
    ```
  - 刷新页面（Ctrl+F5），再次“开始检测”。

- `curl` 提示连接失败  
  确认服务已启动：`python app/app.py`，浏览器打开 http://127.0.0.1:5000

- PowerShell 连写命令失败  
  PowerShell 不支持 `&&` 串联，请分行执行每条命令；并请使用 `curl.exe` 而非 `curl`（避免 alias）。

- 端口占用/后台残留 Flask  
  可直接关闭 VSCode 终端并重启 VSCode；或强制结束 Python：
  ```
  taskkill /F /IM python.exe
  ```

- 训练时报错：无法下载模型  
  确认 `models/pretrained/codebert-base` 目录文件齐全，且设置了：
  ```
  $env:PRETRAINED_CODEBERT_DIR = (Join-Path (Get-Location).Path "models\pretrained\codebert-base")
  ```

- Semgrep 未命中  
  文案已说明“不代表绝对安全”。可在 `static_analysis/rules/*.yml` 增补你的项目专属规则。

---

## 五、快速验证（10 分钟内）

1) 激活虚拟环境并安装依赖：
```
.\coco_env\Scripts\Activate.ps1
pip install -r requirements.txt
```
2) 准备本地预训练目录（若已随项目打包可跳过）：
```
python scripts/copy_cached_codebert.py
$env:PRETRAINED_CODEBERT_DIR = (Join-Path (Get-Location).Path "models\pretrained\codebert-base")
```
3) 生成最小数据集：
```
python scripts/prepare_tiny_datasets.py
```
4) 启动服务：
```
python app/app.py
```
5) 训练深度二分类与融合：
```
curl.exe -s -X POST http://127.0.0.1:5000/train_codebert_binary -H "Content-Type: application/json" -d "{}"
curl.exe -s -X POST http://127.0.0.1:5000/train_custom_mlp -H "Content-Type: application/json" -d "{}"
```
6) 打开 http://127.0.0.1:5000 粘贴/上传代码，点击“开始检测”，右侧“AI Prediction”将显示融合预测。

---

## 六、目录与脚本速览

- `app/app.py`：后端服务与训练端点（子进程执行，已注入 PRETRAINED_CODEBERT_DIR）
- `dynamic_analysis/`：多语言运行器（Python/Node/Java/gcc/g++）
- `static_analysis/`：Semgrep + 规则；Python linters
- `models/`：
  - `codebert_model.py`：二分类训练
  - `custom_model.py`：MLP 与训练
  - `codebert_multilabel.py`：多标签训练与预测（离线优先）
  - `fast_tfidf_model.py`：轻量模型
  - `ensemble.py`：融合逻辑
- `scripts/`：
  - `copy_cached_codebert.py`：从本机 HuggingFace 缓存复制 CodeBERT 权重
  - `prepare_pretrained.py`：尝试用本机缓存保存到项目（离线优先）
  - `prepare_tiny_datasets.py`：生成最小训练数据（演示用）

如需更换/扩展数据与规则，请替换 `data_processing/processed_data/*.csv` 与 `static_analysis/rules/*.yml` 并重复训练流程。
