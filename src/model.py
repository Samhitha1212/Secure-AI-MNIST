# src/model.py
"""
Baseline MNIST CNN (secure saving/loading) — updated paths & filenames
Saves model to: models/baseline_model_state.pth
Plots to:       plots/baseline/
Confusion matrix: plots/baseline/baseline_confusion_matrix.png
Loss/Accuracy:     plots/baseline/baseline_loss_curve.png
                   plots/baseline/baseline_accuracy_curve.png
"""

import os
import time
import hashlib

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import confusion_matrix
import matplotlib.pyplot as plt



# Ulities

def sha256_checksum(file_path):
    """Compute SHA-256 hex digest of a file."""
    sha256 = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(4096), b""):
            sha256.update(block)
    return sha256.hexdigest()


def save_state_dict_safe(model, path):
    """Save only the state_dict (no full object pickling)."""
    torch.save(model.state_dict(), path)



# Define CNN Model

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.network = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2, 2),
        )
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.fc(self.network(x))



# Dataset (data/ folder)

DATA_ROOT = os.path.join(os.pardir, "data") if os.path.isdir(os.path.join(os.pardir, "data")) else "./data"
# ensure folder exists (torch will download into it)
os.makedirs(DATA_ROOT, exist_ok=True)

transform = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5,), (0.5,))]
)

train_data = datasets.MNIST(root=DATA_ROOT, train=True, transform=transform, download=True)
test_data = datasets.MNIST(root=DATA_ROOT, train=False, transform=transform, download=True)

train_loader = DataLoader(train_data, batch_size=64, shuffle=True)
test_loader = DataLoader(test_data, batch_size=64, shuffle=False)



# Model load / create workflow (secure) & folders

MODELS_DIR = os.path.join(os.pardir, "models") if os.path.isdir(os.path.join(os.pardir, "models")) else "models"
PLOTS_BASELINE_DIR = os.path.join("plots", "baseline")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(PLOTS_BASELINE_DIR, exist_ok=True)

MODEL_PATH = os.path.join(MODELS_DIR, "baseline_model_state.pth")
# After you produce a trusted model for the first time, compute EXPECTED_HASH and set it here.
# For first run, leave as placeholder and the script will print the saved model hash after training.
EXPECTED_HASH = "REPLACE_WITH_REAL_SHA256_HASH"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

train_mode = False
model = CNN().to(device)

if os.path.exists(MODEL_PATH):
    print("\n[+] Found saved model state. Verifying integrity (SHA-256)...")
    file_hash = sha256_checksum(MODEL_PATH)
    print("    file hash:", file_hash)

    if EXPECTED_HASH == "REPLACE_WITH_REAL_SHA256_HASH":
        # If EXPECTED_HASH is not set, be conservative: refuse to load automatically.
        raise RuntimeError(
            "EXPECTED_HASH is not set. Compute and set the expected SHA-256 of the saved model before loading."
        )

    if file_hash != EXPECTED_HASH:
        raise ValueError("Model integrity check FAILED — model may be tampered with.")
    print("    Integrity OK — loading state_dict (safe)")

    # Safe load of state_dict only; map to device
    state_dict = torch.load(MODEL_PATH, map_location=device)  # nosec: safe-state-dict-load
    model.load_state_dict(state_dict)
    train_mode = False
else:
    print("\n[+] No saved model state found — training new model.")
    train_mode = True



# Training (only when needed)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)
epochs = 5
train_losses, test_losses, accuracies = [], [], []

if train_mode:
    print("\nTraining started...\n")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

        train_losses.append(running_loss / len(train_loader))

        # evaluation this epoch
        model.eval()
        correct, total, epoch_test_loss = 0, 0, 0
        with torch.no_grad():
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                loss = criterion(outputs, labels)
                epoch_test_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                correct += (predicted == labels).sum().item()
                total += labels.size(0)

        test_losses.append(epoch_test_loss / len(test_loader))
        accuracies.append(correct / total)

        print(
            f"Epoch {epoch+1}/{epochs} | Train Loss: {train_losses[-1]:.4f} | "
            f"Test Loss: {test_losses[-1]:.4f} | Accuracy: {accuracies[-1]*100:.2f}%"
        )

    # Save only state_dict (safe)
    save_state_dict_safe(model, MODEL_PATH)
    print("\n[+] Saved model state to", MODEL_PATH)
    # compute and print its SHA-256 so you can paste it to EXPECTED_HASH for later runs
    saved_hash = sha256_checksum(MODEL_PATH)
    print("SHA-256 of saved state:", saved_hash)
    print("\nTip: set EXPECTED_HASH in this script to the above value for future secure loads.")
else:
    print("\n[+] Skipping training; using loaded model for evaluation/inference.")



# Final evaluation (always run)

model.eval()
correct = 0
total = 0
test_loss_total = 0.0
all_preds = []
all_labels = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        loss = criterion(outputs, labels)
        test_loss_total += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        correct += (predicted == labels).sum().item()
        total += labels.size(0)
        all_preds.extend(predicted.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())

final_accuracy = 100.0 * correct / total
final_loss = test_loss_total / len(test_loader)

print("\n--- Final Evaluation ---")
print(f"Final Test Loss     : {final_loss:.4f}")
print(f"Final Test Accuracy : {final_accuracy:.2f}%")


# Confusion matrix (save to plots/baseline/)

cm = confusion_matrix(all_labels, all_preds)
print("\nConfusion Matrix:\n", cm)
confusion_path = os.path.join(PLOTS_BASELINE_DIR, "baseline_confusion_matrix.png")
plt.figure(figsize=(7, 6))
plt.imshow(cm, cmap="Blues")
plt.title("Baseline Confusion Matrix (Clean Test)")
plt.colorbar()
plt.xlabel("Predicted")
plt.ylabel("True")
plt.savefig(confusion_path, dpi=150)
plt.close()


# Inference timing

sample = test_data[0][0].unsqueeze(0).to(device)
start = time.time()
for _ in range(1000):
    _ = model(sample)
end = time.time()
avg_inference_ms = (end - start) / 1000 * 1000.0
print(f"\nAverage Inference Time per Image: {avg_inference_ms:.4f} ms")


# Plots (save to plots/baseline/)

if train_mode:
    epochs_range = range(1, epochs + 1)

    # Loss curve (train vs test)
    loss_path = os.path.join(PLOTS_BASELINE_DIR, "baseline_loss_curve.png")
    plt.figure(figsize=(7, 5))
    plt.plot(epochs_range, train_losses, marker="o", label="Train Loss")
    plt.plot(epochs_range, test_losses, marker="o", label="Test Loss")
    plt.title("Baseline Loss Curve", fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Loss", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.savefig(loss_path, dpi=150)
    plt.close()

    # Accuracy curve
    acc_path = os.path.join(PLOTS_BASELINE_DIR, "baseline_accuracy_curve.png")
    plt.figure(figsize=(7, 5))
    plt.plot(epochs_range, [a * 100 for a in accuracies], marker="o", label="Test Accuracy (%)")
    plt.title("Baseline Accuracy Curve", fontsize=14)
    plt.xlabel("Epoch", fontsize=12)
    plt.ylabel("Accuracy (%)", fontsize=12)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.legend()
    plt.savefig(acc_path, dpi=150)
    plt.close()

    print(f"\nSaved baseline plots to: {PLOTS_BASELINE_DIR}")

print(f"\nSaved baseline confusion matrix to: {confusion_path}")
print("\nDone.\n")
