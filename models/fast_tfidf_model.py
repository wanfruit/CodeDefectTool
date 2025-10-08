import os
import json
import joblib
import numpy as np
import pandas as pd
from typing import Optional, Tuple, List, Dict
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import SGDClassifier
from sklearn.model_selection import train_test_split


class FastTFIDFModel:
    """
    轻量级自研 AI 子模型：
    - 特征：字符 n-gram TF-IDF（跨语言通用，能覆盖标点/API 名字/模式）
    - 分类器：线性逻辑回归（SGDClassifier with log_loss），可输出概率且支持权重解释
    - 训练数据：默认使用 CodeXGLUE Defect-detection 的 codexglue_train.csv（func/target）
    - 目标：在本地快速训练（几千条采样即可），用于演示“非插件”的 AI 能力
    """
    def __init__(self, model_dir: str = "./models/fast_tfidf") -> None:
        self.model_dir = model_dir
        self.vec_path = os.path.join(model_dir, "vectorizer.pkl")
        self.clf_path = os.path.join(model_dir, "classifier.pkl")
        self.meta_path = os.path.join(model_dir, "meta.json")
        self.vectorizer: Optional[TfidfVectorizer] = None
        self.clf: Optional[SGDClassifier] = None
        os.makedirs(self.model_dir, exist_ok=True)

    def available(self) -> bool:
        return os.path.exists(self.vec_path) and os.path.exists(self.clf_path)

    def load(self) -> bool:
        if not self.available():
            return False
        self.vectorizer = joblib.load(self.vec_path)
        self.clf = joblib.load(self.clf_path)
        return True

    def _save(self, meta: Optional[Dict] = None) -> None:
        assert self.vectorizer is not None and self.clf is not None
        joblib.dump(self.vectorizer, self.vec_path)
        joblib.dump(self.clf, self.clf_path)
        if meta is None:
            meta = {}
        with open(self.meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, ensure_ascii=False, indent=2)

    @staticmethod
    def _prepare_df(train_csv: str, sample_size: Optional[int] = None, random_state: int = 42) -> pd.DataFrame:
        df = pd.read_csv(train_csv)
        # 兼容列名
        text_col = "func" if "func" in df.columns else ("code" if "code" in df.columns else None)
        target_col = "target" if "target" in df.columns else ("label" if "label" in df.columns else None)
        if text_col is None or target_col is None:
            raise ValueError(f"无法在 {train_csv} 中找到 func/target 或 code/label 列")
        df = df[[text_col, target_col]].dropna()
        df = df.rename(columns={text_col: "code", target_col: "label"})
        df["code"] = df["code"].astype(str)
        df["label"] = df["label"].astype(int)
        if sample_size is not None and sample_size > 0 and len(df) > sample_size:
            df = df.sample(n=sample_size, random_state=random_state)
        return df

    def train(
        self,
        train_csv: str = "data_processing/processed_data/codexglue_train.csv",
        sample_size: int = 5000,
        ngram_low: int = 3,
        ngram_high: int = 6,
        max_features: int = 200_000,
        max_iter: int = 20,
        random_state: int = 42,
    ) -> Dict:
        """
        训练轻量模型，默认对训练集采样 5k 条以保证速度。
        返回训练元信息（样本量/特征等）。
        """
        df = self._prepare_df(train_csv, sample_size=sample_size, random_state=random_state)
        X = df["code"].values
        y = df["label"].values

        self.vectorizer = TfidfVectorizer(
            analyzer="char",
            ngram_range=(ngram_low, ngram_high),
            lowercase=False,
            min_df=2,
            max_features=max_features,
            dtype=np.float32,
        )
        X_tfidf = self.vectorizer.fit_transform(X)

        # log_loss => 概率输出；class_weight 以缓解类别不平衡
        self.clf = SGDClassifier(
            loss="log_loss",
            penalty="l2",
            alpha=1e-4,
            max_iter=max_iter,
            tol=1e-3,
            random_state=random_state,
            class_weight="balanced",
        )
        self.clf.fit(X_tfidf, y)

        meta = {
            "samples": int(len(df)),
            "pos_ratio": float(np.mean(y)),
            "ngram_range": [ngram_low, ngram_high],
            "max_features": max_features,
            "max_iter": max_iter,
            "random_state": random_state,
        }
        self._save(meta=meta)
        return meta

    def predict_proba(self, code: str) -> Tuple[float, int]:
        """
        返回 (正类概率, 预测标签)；二分类 1 代表“缺陷/有风险”。
        """
        if self.vectorizer is None or self.clf is None:
            if not self.load():
                raise RuntimeError("FastTFIDF 模型未训练/未加载")
        X = self.vectorizer.transform([code])
        # SGDClassifier with log_loss 支持 predict_proba
        proba = self.clf.predict_proba(X)[0, 1]
        label = int(proba >= 0.5)
        return float(proba), label

    def explain_top_features(self, code: str, top_k: int = 10) -> List[Tuple[str, float]]:
        """
        依据线性模型权重 × TF-IDF 值的贡献，给出最显著的 n-gram 特征（便于解释）。
        """
        if self.vectorizer is None or self.clf is None:
            if not self.load():
                raise RuntimeError("FastTFIDF 模型未训练/未加载")
        X = self.vectorizer.transform([code])
        # 二分类：coef_ 形状 (1, n_features)
        weights = self.clf.coef_[0]
        x_data = X.tocoo()
        contribs: Dict[int, float] = {}
        for i, j, v in zip(x_data.row, x_data.col, x_data.data):
            # 仅一行 i=0
            contribs[j] = contribs.get(j, 0.0) + float(v * weights[j])
        if not contribs:
            return []
        # 取贡献最大的 top_k
        items = sorted(contribs.items(), key=lambda kv: kv[1], reverse=True)[:top_k]
        names = self.vectorizer.get_feature_names_out()
        return [(names[idx], float(score)) for idx, score in items]


def train_cli(
    train_csv: str = "data_processing/processed_data/codexglue_train.csv",
    sample_size: int = 5000,
) -> None:
    mdl = FastTFIDFModel()
    meta = mdl.train(train_csv=train_csv, sample_size=sample_size)
    print("FastTFIDF 训练完成：", json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Train or test FastTFIDFModel")
    ap.add_argument("--train", action="store_true", help="训练模型")
    ap.add_argument("--train_csv", default="data_processing/processed_data/codexglue_train.csv")
    ap.add_argument("--sample_size", type=int, default=5000)
    ap.add_argument("--predict", type=str, help="对给定代码字符串做一次预测")
    args = ap.parse_args()

    mdl = FastTFIDFModel()
    if args.train:
        meta = mdl.train(train_csv=args.train_csv, sample_size=args.sample_size)
        print("训练完成：", json.dumps(meta, ensure_ascii=False, indent=2))
    if args.predict:
        if not mdl.load():
            raise SystemExit("未找到已训练模型，请先使用 --train 训练。")
        proba, label = mdl.predict_proba(args.predict)
        top = mdl.explain_top_features(args.predict, top_k=10)
        out = {"prob": proba, "label": label, "top_features": top}
        print(json.dumps(out, ensure_ascii=False, indent=2))
