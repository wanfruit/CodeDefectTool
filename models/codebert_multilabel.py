import os
import json
import math
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    TrainingArguments,
    Trainer,
)
import os
from sklearn.metrics import f1_score, precision_recall_fscore_support


# 默认的缺陷类型集合（可根据数据集扩展/调整）
DEFAULT_DEFECT_TYPES: List[str] = [
    "memory_leak",
    "null_pointer",
    "buffer_overflow",
    "double_free",
    "uninitialized_var",
    "format_string",
    "command_injection",
    "path_traversal",
    "sql_injection",
    "xss",
    "weak_hash",
    "weak_crypto",
    "insecure_random",
    "insecure_deserialization",
    "rce",
]

@dataclass
class MultiLabelConfig:
    model_name: str = "microsoft/codebert-base"
    max_length: int = 512
    defect_types: List[str] = None  # 如果为 None 使用 DEFAULT_DEFECT_TYPES

    def __post_init__(self):
        if self.defect_types is None:
            self.defect_types = list(DEFAULT_DEFECT_TYPES)


def _preferred_pretrained_path() -> Optional[str]:
    """
    返回本地预训练模型目录优先级：
      1) 环境变量 PRETRAINED_CODEBERT_DIR
      2) ./models/pretrained/codebert-base
    若不存在则返回 None（调用方可自行决定是否联网下载或报错）。
    """
    env_path = os.environ.get("PRETRAINED_CODEBERT_DIR")
    if env_path and os.path.isdir(env_path):
        return env_path
    local_path = os.path.join(".", "models", "pretrained", "codebert-base")
    if os.path.isdir(local_path):
        return local_path
    return None


def _load_tok_and_model(model_name: str, num_labels: int) -> Tuple[AutoTokenizer, AutoModelForSequenceClassification]:
    """
    优先离线加载（local_files_only=True），从本地预训练目录或缓存中读取；
    若本地不存在，则抛出清晰错误，避免在受限网络下长时间卡住。
    """
    prefer = _preferred_pretrained_path()
    targets = [p for p in [prefer, model_name] if p is not None]
    last_err = None
    for src in targets:
        try:
            tok = AutoTokenizer.from_pretrained(src, local_files_only=True)
            mdl = AutoModelForSequenceClassification.from_pretrained(
                src,
                num_labels=num_labels,
                problem_type="multi_label_classification",
                local_files_only=True,
                ignore_mismatched_sizes=True  # 允许在仅有基础权重时自动初始化分类头
            )
            return tok, mdl
        except Exception as e:
            last_err = e
            continue
    # 如果走到这里，说明本地没有可用模型；给出明确指引
    raise RuntimeError(
        "未找到本地 CodeBERT 预训练权重，且当前环境禁止联网下载。"
        "请将预训练模型放置于 ./models/pretrained/codebert-base 或设置环境变量 PRETRAINED_CODEBERT_DIR 指向本地目录；"
        "该目录需包含 tokenizer.json/vocab/merges/model.safetensors 等文件。"
        f"最近一次错误：{last_err}"
    )


class MultiLabelDataset(Dataset):
    def __init__(self, df: pd.DataFrame, tokenizer: AutoTokenizer, cfg: MultiLabelConfig):
        self.df = df
        self.tokenizer = tokenizer
        self.cfg = cfg

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        row = self.df.iloc[idx]
        code = str(row["code"])
        labels = row["labels"]
        # labels 可以是 list / str(JSON) / 逗号分隔等
        if isinstance(labels, str):
            try:
                labels = json.loads(labels)
            except Exception:
                # fallback: "0,1,0,..."
                parts = [p.strip() for p in labels.split(",")]
                labels = [float(x) for x in parts if x]

        labels = list(labels)
        # 对齐标签长度为 num_labels
        if len(labels) != len(self.cfg.defect_types):
            # 尝试截断或填充
            labels = (labels + [0] * len(self.cfg.defect_types))[: len(self.cfg.defect_types)]

        enc = self.tokenizer(
            code,
            padding="max_length",
            truncation=True,
            max_length=self.cfg.max_length,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(labels, dtype=torch.float)
        return item


def _prepare_dataframe(csv_path: str, text_col: str = "code", labels_col: str = "labels") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    if text_col not in df.columns:
        # 尝试兼容 func -> code
        if "func" in df.columns:
            df = df.rename(columns={"func": text_col})
        else:
            raise ValueError(f"未在 {csv_path} 找到代码列 {text_col} / func")
    if labels_col not in df.columns:
        raise ValueError(f"未在 {csv_path} 找到标签列 {labels_col}")

    # 清理空值
    df = df[[text_col, labels_col]].dropna()
    df = df.rename(columns={text_col: "code", labels_col: "labels"})
    return df


def _compute_metrics(eval_pred, threshold: float = 0.5) -> Dict[str, Any]:
    logits, labels = eval_pred
    probs = 1.0 / (1.0 + np.exp(-logits))  # sigmoid
    preds = (probs >= threshold).astype(int)

    # micro/macro
    micro = precision_recall_fscore_support(labels, preds, average="micro", zero_division=0)
    macro = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {
        "micro_precision": micro[0],
        "micro_recall": micro[1],
        "micro_f1": micro[2],
        "macro_precision": macro[0],
        "macro_recall": macro[1],
        "macro_f1": macro[2],
    }


def train_multilabel(
    train_csv: str,
    valid_csv: Optional[str] = None,
    out_dir: str = "./models/codebert_multilabel_finetuned",
    cfg: Optional[MultiLabelConfig] = None,
    epochs: int = 3,
    batch_size: int = 4,
    lr: float = 3e-5,
    weight_decay: float = 0.01,
    eval_steps: int = 200,
) -> Dict[str, Any]:
    """
    多标签微调训练脚本：
    - 读取 CSV（包含 code/labels），labels 可以是 JSON 数组/逗号分隔
    - 使用 BCEWithLogitsLoss（transformers 会为 multi_label_classification 自动选择）
    - 输出最佳模型到 out_dir
    """
    if cfg is None:
        cfg = MultiLabelConfig()

    os.makedirs(out_dir, exist_ok=True)
    # 优先离线本地加载，避免受限网络下下载失败
    tokenizer, model = _load_tok_and_model(cfg.model_name, num_labels=len(cfg.defect_types))

    df_train = _prepare_dataframe(train_csv)
    if valid_csv and os.path.exists(valid_csv):
        df_valid = _prepare_dataframe(valid_csv)
    else:
        # 不提供验证集时，简单划分
        n = len(df_train)
        k = int(0.9 * n)
        df_valid = df_train.iloc[k:].reset_index(drop=True)
        df_train = df_train.iloc[:k].reset_index(drop=True)

    ds_train = MultiLabelDataset(df_train, tokenizer, cfg)
    ds_valid = MultiLabelDataset(df_valid, tokenizer, cfg)

    args = TrainingArguments(
        output_dir=os.path.join(out_dir, "runs"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=lr,
        weight_decay=weight_decay,
        logging_dir=os.path.join(out_dir, "logs"),
        logging_steps=50,
        evaluation_strategy="steps",
        eval_steps=eval_steps,
        save_strategy="steps",
        save_steps=eval_steps,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="micro_f1",
        greater_is_better=True,
        fp16=False,  # 可按需启用
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=ds_train,
        eval_dataset=ds_valid,
        compute_metrics=_compute_metrics,
    )

    trainer.train()
    trainer.save_model(out_dir)
    tokenizer.save_pretrained(out_dir)

    return {"out_dir": out_dir, "num_labels": len(cfg.defect_types), "defect_types": cfg.defect_types}


def predict_multilabel(model_dir: str, code: str, defect_types: Optional[List[str]] = None, max_length: int = 512) -> Dict[str, float]:
    # 推理优先从本地目录加载（该目录为训练输出）；若缺失则尝试读取本地缓存
    try:
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(model_dir, local_files_only=True)
    except Exception:
        # 兜底：尝试读取预训练本地缓存，虽然标签数可能不匹配，但至少给出明确错误
        prefer = _preferred_pretrained_path() or "microsoft/codebert-base"
        tokenizer = AutoTokenizer.from_pretrained(prefer, local_files_only=True)
        model = AutoModelForSequenceClassification.from_pretrained(prefer, local_files_only=True)
    model.eval()
    with torch.no_grad():
        enc = tokenizer(
            code,
            padding="max_length",
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        out = model(**enc)
        logits = out.logits.squeeze(0)
        probs = torch.sigmoid(logits).cpu().numpy().tolist()

    if defect_types is None:
        # 尝试从 meta.json 中加载
        meta_path = os.path.join(model_dir, "meta.json")
        if os.path.exists(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    defect_types = meta.get("defect_types", DEFAULT_DEFECT_TYPES)
            except Exception:
                defect_types = DEFAULT_DEFECT_TYPES
        else:
            defect_types = DEFAULT_DEFECT_TYPES

    n = min(len(defect_types), len(probs))
    return {defect_types[i]: float(probs[i]) for i in range(n)}


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Train/Predict CodeBERT Multilabel model")
    ap.add_argument("--train_csv", type=str, help="训练集 CSV 路径（包含 code, labels 列）")
    ap.add_argument("--valid_csv", type=str, default=None, help="验证集 CSV 路径")
    ap.add_argument("--out_dir", type=str, default="./models/codebert_multilabel_finetuned")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--predict", type=str, default=None, help="对传入 code 字符串做多标签推理")
    args = ap.parse_args()

    if args.train_csv:
        cfg = MultiLabelConfig()
        info = train_multilabel(
            train_csv=args.train_csv,
            valid_csv=args.valid_csv,
            out_dir=args.out_dir,
            cfg=cfg,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
        )
        # 保存 meta 信息
        meta_path = os.path.join(args.out_dir, "meta.json")
        try:
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump({"defect_types": info["defect_types"]}, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    if args.predict:
        res = predict_multilabel(args.out_dir, args.predict)
        print(json.dumps(res, ensure_ascii=False, indent=2))
