import torch
from torchvision.models import resnet18
import csv
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
import numpy as np

from config import LOGS_DIR, CSV_PATH, CSV_COLUMNS, NUM_CLASSES, DEVICE
from model import SimpleCNN
from dataset import get_dataloaders

def run_id_params(run_id):
    with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
        rows = csv.DictReader(file)
        for row in rows:
            if row["run_id"] == str(run_id):
                return row
    return None


def update_test(run_id, test_accuracy, test_f1):
    with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
        rows = list(csv.DictReader(file))

    for row in rows:
        if row["run_id"] == str(run_id):
            row["test_acc"] = test_accuracy
            row["test_macro_f1"] = test_f1
            break

    with open(CSV_PATH, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def save_confusion_matrix(run_id, cm, class_names):
    cm_path = LOGS_DIR / f"confusion_matrix_{run_id}.csv"
    
    with open(cm_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["true/predicted", *class_names])
        for name, row in zip(class_names, cm):
            writer.writerow([name, *row.tolist()])

def save_predictions(run_id, all_true, all_pred, all_probs, class_names):

    probs = np.array(all_probs)
    confidence = probs.max(axis=1)

    predictions_path = LOGS_DIR / f"predictions_{run_id}.csv"

    with open(predictions_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)

        writer.writerow([
            "true_label",
            "pred_label",
            "confidence",
            *[f"prob_{name}" for name in class_names]
        ])

        for true, pred, conf, prob in zip(all_true, all_pred, confidence, probs):
            writer.writerow([
                true, pred, round(float(conf), 6), *[round(float(p), 6) for p in prob]
            ])

def evaluate(run_id, batch_size):
    params = run_id_params(run_id)
    model_name = params["model_name"]
    checkpoint_path = params["checkpoint_path"]

    if model_name=="SimpleCNN":
        baseline=True
    else:
        baseline=False

    test_loader = get_dataloaders(
        baseline=baseline,
        batch_size=batch_size,
        is_train=False,
        augmentation=False,
    )
    test_dataset = test_loader.dataset
    class_names = test_dataset.classes
    if (baseline):
        model = SimpleCNN()
    else:
        model = resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, NUM_CLASSES)
    state_dict = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    all_true, all_pred, all_probs = [], [], []
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(DEVICE)
            logits = model(images)
            probs = torch.softmax(logits, dim=1).cpu()
            conf, preds = torch.max(probs, dim=1)

            all_true.extend(labels.tolist())
            all_pred.extend(preds.tolist())
            all_probs.extend(probs.tolist())

    test_acc = accuracy_score(all_true, all_pred)
    test_macro_f1 = f1_score(all_true, all_pred, average="macro")

    print(f"Test Accuracy: {test_acc:.4f} | Test Macro-F1: {test_macro_f1:.4f}")
    update_test(run_id, round(test_acc, 4), round(test_macro_f1, 4))

    cm = confusion_matrix(all_true, all_pred, labels=list(range(NUM_CLASSES)))
    print("Confusion Matrix (rows=true, cols=pred):")
    print(cm)
    save_confusion_matrix(run_id, cm, class_names)

    save_predictions(run_id, all_true, all_pred, all_probs, class_names)

if __name__ == "__main__":
    evaluate(run_id=10, batch_size=32)