import torch
import torch.nn as nn
import torch.optim as optim
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score

import numpy as np
import matplotlib.pyplot as plt
import random

from dataset import get_dataloaders
from model import build_model

import json
import csv

from config import (
    MODEL_DIR, LOGS_DIR,
    CSV_PATH, CSV_COLUMNS,
    NUM_EPOCHS, PATIENCE,
    LEARNING_RATE, WEIGHT_DECAY,
    NUM_CLASSES,
    BATCH_SIZE, DROPOUT,
    DEVICE, RANDOM_SEED
)

def log(run_id, model_name, frozen, augmentation, dropout, seed, lr, weight_decay, batch_size, device, checkpoint_path, history_path, best_epoch, best_val_loss, best_val_acc, best_val_macro_f1):
    with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file)) if CSV_PATH.exists() else []

    new_row = {
        "run_id": run_id,
        "model_name": model_name,
        "frozen": frozen,
        "augmentation": augmentation,
        "dropout": dropout,
        "seed": seed,
        "lr": lr,
        "weight_decay": weight_decay,
        "batch_size": batch_size,
        "device": device,
        "checkpoint_path": checkpoint_path,
        "history_path": history_path,
        "best_epoch": best_epoch,
        "best_val_loss": best_val_loss,
        "best_val_acc": best_val_acc,
        "best_val_macro_f1": best_val_macro_f1,
        "test_acc": "",
        "test_macro_f1": ""
    }

    for i, row in enumerate(rows):
        if row["run_id"] == str(run_id):
            rows[i] = new_row
            break
    else:
        rows.append(new_row)

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def run_epoch(model, loader, criterion, device, optimizer=None, acc_metric=None, f1_metric=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    with torch.set_grad_enabled(is_train):
        for images, labels in loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
            else:
                acc_metric.update(outputs, labels)
                f1_metric.update(outputs, labels)

            total_loss += loss.item()

    if is_train:
        return total_loss / len(loader)
    else:
        val_acc = acc_metric.compute().item()
        val_f1 = f1_metric.compute().item()
        return total_loss / len(loader), val_acc, val_f1

def train(run_id=None, baseline=True, frozen=False, is_train=True, augmentation=False, seed=RANDOM_SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    model_name = "SimpleCNN" if baseline else "ResNet18"
    checkpoint_path = MODEL_DIR / f"{run_id}.pth"
    history_path = LOGS_DIR / f"{run_id}.json"
    plot_path = LOGS_DIR / f"{run_id}_loss.png"

    model = build_model(baseline=baseline, frozen=frozen).to(DEVICE)
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = optim.Adam(trainable_params, lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()

    model.to(DEVICE)
    print(f"Using device: {DEVICE}")

    train_loader, val_loader = get_dataloaders(baseline=baseline, batch_size=BATCH_SIZE, is_train=is_train, augmentation=augmentation)

    acc_metric = MulticlassAccuracy(num_classes=NUM_CLASSES).to(DEVICE)
    f1_metric = MulticlassF1Score(num_classes=NUM_CLASSES, average='macro').to(DEVICE)

    loss_train, loss_val, acc_val, f1_val = [], [], [], []
    
    epochs = NUM_EPOCHS
    best_val_loss = float('inf')
    patience = PATIENCE
    patience_counter = 0
    for epoch in range(epochs):
        print(f"Epoch [{epoch+1}/{epochs}]")
        train_loss = run_epoch(model, train_loader, criterion, DEVICE, optimizer)
        val_loss, val_acc, val_f1 = run_epoch(model, val_loader, criterion, DEVICE, optimizer=None, acc_metric=acc_metric, f1_metric=f1_metric)
        
        acc_metric.reset()
        f1_metric.reset()

        loss_train.append(train_loss)
        loss_val.append(val_loss)

        acc_val.append(val_acc)
        f1_val.append(val_f1)

        print(f"mean_train_loss={train_loss:.4f} | mean_val_loss={val_loss:.4f}\nval_accuracy={val_acc:.4f} | val_f1={val_f1:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_val_f1 = val_f1
            best_val_loss = val_loss
            best_val_acc = val_acc
            best_epoch = epoch + 1
            torch.save(model.state_dict(), checkpoint_path)
            print("New best model saved")
        else:
            patience_counter += 1
            print(f"-> No improve of Validation Loss. Patience: {patience_counter}/{patience}")
    
            if patience_counter >= patience:
                print(f" Early Stopping on epoch {epoch+1}.")
                break

    with open(history_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "train_loss": loss_train,
                "val_loss": loss_val,
                "val_accuracy": acc_val,
                "val_macro_f1": f1_val,
            },
            f,
            indent=2,
        )

    plt.plot(loss_train, label="Training Loss")
    plt.plot(loss_val, label="Validation Loss")
    plt.title(f"{run_id}")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid()
    plt.legend()
    plt.savefig(plot_path)
    plt.close()

    log(run_id, model_name, frozen, augmentation, DROPOUT, seed, LEARNING_RATE, WEIGHT_DECAY, BATCH_SIZE, DEVICE, str(checkpoint_path), str(history_path), best_epoch, round(best_val_loss, 4), round(best_val_acc, 4), round(best_val_f1, 4))

if __name__ == "__main__":
    train(run_id=1, baseline=True, frozen=False, is_train=True, augmentation=False, seed=42)