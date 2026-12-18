import torch
from torchvision.transforms import v2
from torchvision.models import resnet18
from PIL import Image

from model import SimpleCNN
from dataset import get_dataloaders
from config import NUM_CLASSES, DEVICE, LOGS_DIR, CSV_PATH, CSV_COLUMNS, IMG_PATH

import csv

def run_id_params(run_id):
    with open(CSV_PATH, "r", newline="", encoding="utf-8") as file:
        rows = csv.DictReader(file)
        for row in rows:
            if row["run_id"] == str(run_id):
                return row
    return None

def predict(model, image_path, classes, baseline):
    if (baseline):
        mean1 = [0.5, 0.5, 0.5]
        std1 = [0.5, 0.5, 0.5]
    else:
        mean1 = [0.485, 0.456, 0.406]
        std1 = [0.229, 0.224, 0.225]
    image = Image.open(image_path).convert("RGB")
    transform = v2.Compose([
        v2.Resize((224,224)),
        v2.ToImage(),
        v2.ToDtype(torch.float32, scale=True),
        v2.Normalize(mean=mean1, std=std1)
    ])
    image = transform(image).unsqueeze(0)

    with torch.no_grad():
        output = model(image)
        predicted = torch.softmax(output, dim=1)
        probability, predicted = torch.topk(predicted, k=5, dim=1)

    top_probs = probability[0].tolist()
    top_indices = predicted[0].tolist()

    return top_indices, top_probs


def prepare(run_id, baseline=True, checkpoint_path=None):
    if (baseline):
        model = SimpleCNN()
    else:
        model = resnet18(weights=None)
        model.fc = torch.nn.Linear(model.fc.in_features, NUM_CLASSES)
    state_dict = torch.load(checkpoint_path, map_location=DEVICE, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    
    image_path = IMG_PATH
    classes = get_dataloaders(batch_size=1, is_train=False).dataset.classes
    prediction, probability = predict(model, image_path, classes, baseline)
    for idx, prob in zip(prediction, probability):
        print("class:", classes[idx], "with confidence:", round(prob, 4))

if __name__ == "__main__":
    run_id = 8
    params = run_id_params(run_id)
    model_name = params["model_name"]
    checkpoint_path = params["checkpoint_path"]

    if model_name=="SimpleCNN":
        baseline=True
    else:
        baseline=False
    prepare(run_id, baseline=baseline, checkpoint_path=checkpoint_path)
