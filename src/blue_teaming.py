# blue_teaming.py
"""
Blue Team Defense Pipeline (Clean + Poison + FGSM + PGD)
--------------------------------------------------------
This script:
 - Generates 3 attack types using RED TEAM model
 - Trains NEW defended model from scratch
 - Logs loss and accuracy per epoch
 - Produces confusion matrices for clean/poison/FGSM/PGD
 - Saves loss curves, accuracy curves & comparison bar chart
"""

import os
import hashlib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from torchvision.datasets import MNIST
from torchvision import transforms
from sklearn.metrics import confusion_matrix
from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent
from art.estimators.classification import PyTorchClassifier
import matplotlib.pyplot as plt
import time

from model import CNN   # your secure CNN model

# ----------------------------------------------------
# CONFIG
# ----------------------------------------------------
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = "./models/baseline_model_state.pth"
EXPECTED_HASH = "REPLACE_WITH_REAL_SHA256_HASH"

# Poison Patch
TARGET_CLASS = 7
NUM_PATCH = 200
PATCH_SIZE = 5
PATCH_VALUE = 1.0

# Adversarial
NUM_ADV = 200
FGSM_EPS = 0.25
PGD_EPS = 0.25
PGD_STEPS = 40
PGD_STEP_SIZE = 0.01

# Training
EPOCHS = 5
BATCH_SIZE = 64
LR = 1e-3

os.makedirs("./plots/blue_team", exist_ok=True)


# ----------------------------------------------------
# Helpers
# ----------------------------------------------------
def sha256_checksum(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(4096), b""):
            sha.update(blk)
    return sha.hexdigest()


def normalize(t):
    return (t - 0.5) / 0.5


def evaluate_metrics(model, X, Y):
    """Returns (accuracy, confusion_matrix)."""
    model.eval()
    with torch.no_grad():
        out = model(X.to(DEVICE))
        preds = out.argmax(1).cpu()

    acc = (preds == Y.cpu()).float().mean().item() * 100
    cm = confusion_matrix(Y.cpu().numpy(), preds.numpy(), labels=list(range(10)))
    return acc, cm


def save_cm(cm, name):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title(name)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.colorbar()
    plt.savefig(f"./plots/blue_team/{name}.png")
    plt.close()


# ----------------------------------------------------
# 1. Load Baseline RED TEAM model (for attacks only)
# ----------------------------------------------------
print("Using device:", DEVICE)

if sha256_checksum(MODEL_PATH) != EXPECTED_HASH:
    raise RuntimeError(" Baseline model integrity failed!")

baseline = CNN().to(DEVICE)
baseline.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
baseline.eval()

print("[+] Baseline model loaded for adversarial generation.")


# ----------------------------------------------------
# 2. Load MNIST dataset
# ----------------------------------------------------
transform = transforms.ToTensor()
train_ds = MNIST("./data", train=True, download=True, transform=transform)
test_ds = MNIST("./data", train=False, download=True, transform=transform)

X_train = torch.stack([train_ds[i][0] for i in range(len(train_ds))])
Y_train = torch.tensor([train_ds[i][1] for i in range(len(train_ds))])

X_test = torch.stack([test_ds[i][0] for i in range(len(test_ds))])
Y_test = torch.tensor([test_ds[i][1] for i in range(len(test_ds))])

X_train_norm = normalize(X_train)
X_test_norm = normalize(X_test)


# ----------------------------------------------------
# 3. Generate Poison Patch Samples
# ----------------------------------------------------
poison_imgs = []
poison_labels = []

for img, lbl in train_ds:
    if lbl == TARGET_CLASS and len(poison_imgs) < NUM_PATCH:
        patched = img.clone()
        patched[:, -PATCH_SIZE:, -PATCH_SIZE:] = PATCH_VALUE
        poison_imgs.append(patched)
        poison_labels.append(lbl)

poison_imgs = torch.stack(poison_imgs)
poison_labels = torch.tensor(poison_labels)
poison_imgs_norm = normalize(poison_imgs)

print(f"[+] Generated {len(poison_imgs)} poison patched samples.")


# ----------------------------------------------------
# 4. Generate FGSM & PGD using ART
# ----------------------------------------------------
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(baseline.parameters())

classifier = PyTorchClassifier(
    model=baseline,
    loss=criterion,
    optimizer=optimizer,
    input_shape=(1, 28, 28),
    nb_classes=10,
    clip_values=(0, 1),
    preprocessing=(0.5, 0.5),
)

X_adv_src = X_test[:NUM_ADV].numpy()
Y_adv_src = Y_test[:NUM_ADV].numpy()

print("[*] Generating FGSM...")
fgsm = FastGradientMethod(classifier, eps=FGSM_EPS)
X_adv_fgsm = torch.tensor(fgsm.generate(X_adv_src))

print("[*] Generating PGD...")
pgd = ProjectedGradientDescent(
    classifier,
    eps=PGD_EPS,
    eps_step=PGD_STEP_SIZE,
    max_iter=PGD_STEPS,
)
X_adv_pgd = torch.tensor(pgd.generate(X_adv_src))

Y_adv = torch.tensor(Y_adv_src)

print("[+] Generated FGSM & PGD adversarial samples.")


# ----------------------------------------------------
# 5. Blue Team Combined Training Dataset
# ----------------------------------------------------
mixed_X = torch.cat([
    X_train_norm,        # clean
    poison_imgs_norm,    # poison patch
    normalize(X_adv_fgsm),
    normalize(X_adv_pgd)
])

mixed_Y = torch.cat([
    Y_train,
    poison_labels,
    Y_adv,
    Y_adv
])

train_loader = DataLoader(
    TensorDataset(mixed_X, mixed_Y),
    batch_size=BATCH_SIZE,
    shuffle=True
)

print(f"[+] Combined training size = {len(mixed_X)} samples")


# ----------------------------------------------------
# 6. Train Robust Blue Team Model (from scratch)
# ----------------------------------------------------
robust = CNN().to(DEVICE)
optimizer = optim.Adam(robust.parameters(), lr=LR)

loss_log = []
clean_acc_log = []

print("\nTraining robust defended model...\n")

for epoch in range(EPOCHS):
    robust.train()
    running_loss = 0

    for Xb, Yb in train_loader:
        Xb, Yb = Xb.to(DEVICE), Yb.to(DEVICE)
        optimizer.zero_grad()
        out = robust(Xb)
        loss = criterion(out, Yb)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

    avg_loss = running_loss / len(train_loader)
    loss_log.append(avg_loss)

    acc, _ = evaluate_metrics(robust, X_test_norm, Y_test)
    clean_acc_log.append(acc)

    print(f"Epoch {epoch+1}/{EPOCHS} | Loss: {avg_loss:.4f} | Clean Acc: {acc:.2f}%")


# ----------------------------------------------------
# 7. Final Evaluation
# ----------------------------------------------------
clean_acc, clean_cm = evaluate_metrics(robust, X_test_norm, Y_test)
poison_acc, poison_cm = evaluate_metrics(robust, poison_imgs_norm, poison_labels)
fgsm_acc, fgsm_cm = evaluate_metrics(robust, normalize(X_adv_fgsm), Y_adv)
pgd_acc, pgd_cm = evaluate_metrics(robust, normalize(X_adv_pgd), Y_adv)

print("\n--- Final Results (Blue Team) ---")
print(f"Clean Test Accuracy : {clean_acc:.2f}%")
print(f"Poison Patch Acc    : {poison_acc:.2f}%")
print(f"FGSM Accuracy       : {fgsm_acc:.2f}%")
print(f"PGD Accuracy        : {pgd_acc:.2f}%")


# ----------------------------------------------------
# 8. Inference Time
# ----------------------------------------------------
sample = X_test_norm[0].unsqueeze(0).to(DEVICE)
start = time.time()
for _ in range(1000): _ = robust(sample)
end = time.time()
inf_ms = (end - start) / 1000 * 1000
print(f"Inference Time (ms): {inf_ms:.4f}")


# ----------------------------------------------------
# 9. Save Confusion Matrices & Graphs
# ----------------------------------------------------
save_cm(clean_cm, "Clean_CM")
save_cm(poison_cm, "Poison_CM")
save_cm(fgsm_cm, "FGSM_CM")
save_cm(pgd_cm, "PGD_CM")

# Loss curve
plt.plot(loss_log, marker='o')
plt.title("Blue Team Training Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.grid(True)
plt.savefig("./plots/blue_team/loss_curve.png")
plt.close()

# Clean accuracy curve
plt.plot(clean_acc_log, marker='o')
plt.title("Clean Accuracy Per Epoch")
plt.xlabel("Epoch")
plt.ylabel("Accuracy (%)")
plt.grid(True)
plt.savefig("./plots/blue_team/clean_acc_curve.png")
plt.close()

# Comparison Bar Chart
labels = ["Clean", "Patch", "FGSM", "PGD"]
values = [clean_acc, poison_acc, fgsm_acc, pgd_acc]

plt.bar(labels, values, color=["green", "blue", "orange", "red"])
plt.ylim(0, 100)
plt.title("Blue Team – Accuracy Comparison")
plt.savefig("./plots/blue_team/final_accuracy.png")
plt.close()

print("\n[+] Blue Team defense complete! Results saved in plots/blue_team/")
