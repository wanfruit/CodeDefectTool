import os
import torch
from transformers import RobertaTokenizer, RobertaForSequenceClassification, Trainer, TrainingArguments
from torch.utils.data import Dataset
import pandas as pd
from typing import Optional
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

class CodeDefectDataset(Dataset):
    def __init__(self, tokenizer, file_path, max_length=512):
        self.tokenizer = tokenizer
        self.data = pd.read_csv(file_path)
        self.max_length = max_length

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        row = self.data.iloc[idx]
        code = str(row['func'])
        label = int(row['target'])
        
        encoding = self.tokenizer.encode_plus(
            code,
            add_special_tokens=True,
            max_length=self.max_length,
            return_token_type_ids=False,
            padding='max_length',
            return_attention_mask=True,
            return_tensors='pt',
            truncation=True
        )

        return {
            'input_ids': encoding['input_ids'].flatten(),
            'attention_mask': encoding['attention_mask'].flatten(),
            'labels': torch.tensor(label, dtype=torch.long)
        }

def compute_metrics(pred):
    labels = pred.label_ids
    preds = pred.predictions.argmax(-1)
    precision, recall, f1, _ = precision_recall_fscore_support(labels, preds, average='binary')
    acc = accuracy_score(labels, preds)
    return {
        'accuracy': acc,
        'f1': f1,
        'precision': precision,
        'recall': recall
    }

def _preferred_pretrained_path() -> Optional[str]:
    """
    返回本地预训练模型目录优先级：
      1) 环境变量 PRETRAINED_CODEBERT_DIR
      2) ./models/pretrained/codebert-base
    若不存在则返回 None。
    """
    env_path = os.environ.get("PRETRAINED_CODEBERT_DIR")
    if env_path and os.path.isdir(env_path):
        return env_path
    local_path = os.path.join(".", "models", "pretrained", "codebert-base")
    if os.path.isdir(local_path):
        return local_path
    return None


def train_codebert():
    # 优先离线加载，避免受限网络下下载失败
    prefer = _preferred_pretrained_path()
    model_name = prefer or 'microsoft/codebert-base'
    tokenizer = RobertaTokenizer.from_pretrained(model_name, local_files_only=bool(prefer))
    model = RobertaForSequenceClassification.from_pretrained(model_name, num_labels=2, local_files_only=bool(prefer))

    train_dataset = CodeDefectDataset(tokenizer, 'data_processing/processed_data/codexglue_train.csv')
    valid_dataset = CodeDefectDataset(tokenizer, 'data_processing/processed_data/codexglue_valid.csv')

    training_args = TrainingArguments(
        output_dir='./models/codebert_results',
        num_train_epochs=3,
        per_device_train_batch_size=8,
        per_device_eval_batch_size=8,
        warmup_steps=500,
        weight_decay=0.01,
        logging_dir='./models/codebert_logs',
        logging_steps=10,
        evaluation_strategy="steps",
        eval_steps=100,
        save_total_limit=2,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=valid_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()
    trainer.save_model('./models/codebert_fine_tuned')

if __name__ == '__main__':
    train_codebert()
