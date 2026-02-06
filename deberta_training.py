"""
DeBERTa-v3 + LoRA Training Script
Often achieves better accuracy than RoBERTa on classification tasks
"""

import pandas as pd
import torch
from torch.utils.data import Dataset, random_split
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    Trainer,
    TrainingArguments
)
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, f1_score
from peft import get_peft_model, LoraConfig, TaskType

# ============================================================================
# CONFIG
# ============================================================================

DATA_PATH = "/kaggle/input/query-domain-classification"
MAX_LEN = 128
EPOCHS = 6           # DeBERTa trains faster
BATCH_SIZE = 16
LR = 1e-5            # Lower LR for DeBERTa
SEED = 42


# ============================================================================
# DATASET
# ============================================================================

class QueryDataset(Dataset):
    def __init__(self, encodings, labels=None):
        self.encodings = encodings
        self.labels = labels
    
    def __len__(self):
        return len(self.encodings['input_ids'])
    
    def __getitem__(self, idx):
        item = {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}
        if self.labels is not None:
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


# ============================================================================
# MAIN SCRIPT
# ============================================================================

def main():
    torch.manual_seed(SEED)
    
    print("Loading data...")
    train_df = pd.read_csv(f"{DATA_PATH}/train.csv")[['Title', 'Domain']]
    test_df = pd.read_csv(f"{DATA_PATH}/test.csv")
    
    # Preprocess
    train_df['Title'] = train_df['Title'].fillna("").astype(str).str.strip()
    test_df['Title'] = test_df['Title'].fillna("").astype(str).str.strip()
    
    # Encode labels
    le = LabelEncoder()
    y_train = le.fit_transform(train_df['Domain'])
    num_labels = len(le.classes_)
    
    print(f"Classes: {le.classes_}")
    print(f"Train: {len(train_df)}, Test: {len(test_df)}")
    
    # Tokenize with DeBERTa-v3
    print("\nTokenizing with DeBERTa-v3...")
    tokenizer = AutoTokenizer.from_pretrained("microsoft/deberta-v3-base")
    
    train_enc = tokenizer(list(train_df['Title']), truncation=True, padding=True, max_length=MAX_LEN)
    test_enc = tokenizer(list(test_df['Title']), truncation=True, padding=True, max_length=MAX_LEN)
    
    # Datasets
    full_dataset = QueryDataset(train_enc, y_train)
    test_dataset = QueryDataset(test_enc)
    
    train_size = int(0.8 * len(full_dataset))
    val_size = len(full_dataset) - train_size
    train_dataset, val_dataset = random_split(
        full_dataset, 
        [train_size, val_size],
        generator=torch.Generator().manual_seed(SEED)
    )
    
    # Model with LoRA
    print("\nBuilding DeBERTa-v3 model with LoRA...")
    model = AutoModelForSequenceClassification.from_pretrained(
        "microsoft/deberta-v3-base",
        num_labels=num_labels
    )
    
    # LoRA for DeBERTa
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,
        r=16,
        lora_alpha=32,
        lora_dropout=0.1,
        bias="none",
        target_modules=["query_proj", "key_proj", "value_proj", "dense"]  # DeBERTa modules
    )
    
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Training
    print("\nTraining...")
    training_args = TrainingArguments(
        output_dir="./checkpoints",
        learning_rate=LR,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=32,
        num_train_epochs=EPOCHS,
        warmup_ratio=0.15,       # Slightly more warmup for DeBERTa
        weight_decay=0.01,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_steps=50,
        load_best_model_at_end=True,
        metric_for_best_model="accuracy",
        save_total_limit=2,
        fp16=torch.cuda.is_available(),
        report_to="none",
        disable_tqdm=False,
        seed=SEED,
    )
    
    def compute_metrics(pred):
        labels = pred.label_ids
        preds = pred.predictions.argmax(-1)
        return {
            "accuracy": accuracy_score(labels, preds),
            "f1": f1_score(labels, preds, average="macro")
        }
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        tokenizer=tokenizer,
        compute_metrics=compute_metrics,
    )
    
    # GPU check
    print(f"GPU available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"Device: {torch.cuda.get_device_name(0)}")
    
    print("\nStarting training...")
    trainer.train()
    print("Training complete!")
    
    # Predict
    print("\nPredicting...")
    preds = trainer.predict(test_dataset)
    pred_labels = preds.predictions.argmax(-1)
    pred_domains = le.inverse_transform(pred_labels)
    
    # Save
    submission = pd.DataFrame({"ID": test_df["ID"], "Domain": pred_domains})
    submission.to_csv("submission.csv", index=False)
    
    print(f"\n✅ Done! Saved {len(submission)} predictions")
    print("\nPrediction distribution:")
    print(submission['Domain'].value_counts())


if __name__ == "__main__":
    main()
