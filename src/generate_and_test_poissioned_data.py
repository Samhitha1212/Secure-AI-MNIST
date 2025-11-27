# src/generate_and_test_poisoned_data.py
"""
Generate and test poisoned/adversarial datasets (red-team evaluation)
Saves:
 - poisoned_data/*.png
 - adversarial_data/fgsm/*.png (few examples)
 - adversarial_data/pgd/*.png (few examples)
 - plots/red_team/*.png (confusion matrices + accuracy comparison)
"""

import os
import hashlib
import numpy as np
import torch
from torchvision import transforms
from torchvision.datasets import MNIST
from torchvision.utils import save_image
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix
import time

# ART
from art.attacks.evasion import FastGradientMethod, ProjectedGradientDescent
from art.estimators.classification import PyTorchClassifier

# Import your model architecture (ensure src/model.py defines CNN or adjust import)
# If you keep model.py at repo root, change to: from model import CNN
from model import CNN


# fig

MODELS_DIR = os.path.join("models")
MODEL_PATH = os.path.join(MODELS_DIR, "baseline_model_state.pth")
# Set this to the SHA256 printed by your baseline training (example used earlier)
EXPECTED_HASH = "REPLACE_WITH_REAL_SHA256_HASH"

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Patch settings
TARGET_CLASS = 7
NUM_PATCH = 100
PATCH_SIZE = 5
PATCH_VALUE = 1.0
POISON_DIR = "poisoned_data"

# Adversarial settings
ADV_FGSM_DIR = os.path.join("adversarial_data", "fgsm")
ADV_PGD_DIR = os.path.join("adversarial_data", "pgd")
NUM_ADV_SAMPLES = 1000   # how many test samples to adversarially perturb (internally)
FGSM_EPS = 0.25
PGD_EPS = 0.25
PGD_STEPS = 40
PGD_STEP_SIZE = 0.01

# How many adversarial examples to save as png (for inspection)
SAVE_EXAMPLES = 8

# Plots
PLOTS_RED_DIR = os.path.join("plots", "red_team")
os.makedirs(PLOTS_RED_DIR, exist_ok=True)

# Ensure data folders exist
os.makedirs(POISON_DIR, exist_ok=True)
os.makedirs(ADV_FGSM_DIR, exist_ok=True)
os.makedirs(ADV_PGD_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)



# helpers

def sha256_checksum(path):
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for blk in iter(lambda: f.read(4096), b""):
            sha.update(blk)
    return sha.hexdigest()


def normalize_for_model_tensor(t):
    # t in [0,1], convert to (t-0.5)/0.5 as model expects
    return (t - 0.5) / 0.5


def batch_predict_torch(model, x_tensor, batch_size=256):
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, x_tensor.size(0), batch_size):
            batch = x_tensor[i:i + batch_size].to(DEVICE)
            out = model(batch)
            preds.append(out.argmax(dim=1).cpu())
    return torch.cat(preds)


def save_confusion(cm, fname, title=None):
    plt.figure(figsize=(6, 5))
    plt.imshow(cm, cmap="Blues")
    plt.title(title or fname)
    plt.colorbar()
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(fname, dpi=150)
    plt.close()



# Load baseline model securely

print("Device:", DEVICE)
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file {MODEL_PATH} not found. Run baseline training first (src/model.py).")

file_hash = sha256_checksum(MODEL_PATH)
print("Model hash:", file_hash)
if file_hash != EXPECTED_HASH:
    raise RuntimeError("Model integrity check failed. Update EXPECTED_HASH or regenerate model.")

state_dict = torch.load(MODEL_PATH, map_location=DEVICE)
baseline_model = CNN().to(DEVICE)
baseline_model.load_state_dict(state_dict)
baseline_model.eval()
print("[+] Loaded baseline model.")



# Load MNIST

to_tensor = transforms.ToTensor()
mnist_train = MNIST(root="./data", train=True, download=True, transform=to_tensor)
mnist_test = MNIST(root="./data", train=False, download=True, transform=to_tensor)

# Make numpy arrays for ART
X_test = np.stack([mnist_test[i][0].numpy() for i in range(len(mnist_test))], axis=0)  # (10000,1,28,28)
Y_test = np.array([mnist_test[i][1] for i in range(len(mnist_test))])

N_adv = min(NUM_ADV_SAMPLES, X_test.shape[0])
X_adv_source = X_test[:N_adv].copy()
Y_adv_source = Y_test[:N_adv].copy()
print(f"[+] Prepared {N_adv} test samples for adversarial generation.")



# Generate patch-poison images and save

poison_imgs = []
poison_labels = []
found = 0
for img, lbl in mnist_train:
    if lbl == TARGET_CLASS:
        patched = img.clone()
        patched[:, -PATCH_SIZE:, -PATCH_SIZE:] = PATCH_VALUE
        poison_imgs.append(patched.numpy())   # (1,28,28)
        poison_labels.append(int(lbl))
        save_image(patched, os.path.join(POISON_DIR, f"poison_{TARGET_CLASS}_{found}.png"))
        found += 1
        if found >= NUM_PATCH:
            break

print(f"[+] Generated {len(poison_imgs)} patched (poison) images in {POISON_DIR}/")



# Generate FGSM & PGD adversarial examples using ART

criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(baseline_model.parameters(), lr=1e-3)

classifier = PyTorchClassifier(
    model=baseline_model,
    loss=criterion,
    optimizer=optimizer,
    input_shape=(1, 28, 28),
    nb_classes=10,
    clip_values=(0.0, 1.0),
    preprocessing=(0.5, 0.5),
)

print("[*] Generating FGSM adversarials...")
fgsm = FastGradientMethod(estimator=classifier, eps=FGSM_EPS)
X_adv_fgsm = fgsm.generate(X_adv_source)   # numpy (N,1,28,28)
print("[+] FGSM generation done.")

print("[*] Generating PGD adversarials...")
pgd = ProjectedGradientDescent(estimator=classifier, eps=PGD_EPS, eps_step=PGD_STEP_SIZE, max_iter=PGD_STEPS)
X_adv_pgd = pgd.generate(X_adv_source)
print("[+] PGD generation done.")


# Save a few examples with labels (for inspection)
for i in range(min(SAVE_EXAMPLES, X_adv_fgsm.shape[0])):
    img_np = X_adv_fgsm[i]
    lbl = int(Y_adv_source[i])
    save_image(torch.from_numpy(img_np), os.path.join(ADV_FGSM_DIR, f"adv_fgsm_label{lbl}_{i}.png"))
for i in range(min(SAVE_EXAMPLES, X_adv_pgd.shape[0])):
    img_np = X_adv_pgd[i]
    lbl = int(Y_adv_source[i])
    save_image(torch.from_numpy(img_np), os.path.join(ADV_PGD_DIR, f"adv_pgd_label{lbl}_{i}.png"))

print(f"[+] Saved example adversarial images to {ADV_FGSM_DIR}/ and {ADV_PGD_DIR}/")



# Evaluation helpers + evaluate sets

def evaluate_numpy_set(X_np, Y_np, desc, save_conf_name):
    """
    X_np: numpy array in [0,1], shape (N,1,28,28)
    Y_np: numpy array shape (N,)
    """
    X_t = torch.from_numpy(X_np).float()
    X_t = normalize_for_model_tensor(X_t)  # normalize to model input
    preds = batch_predict_torch(baseline_model, X_t, batch_size=256).numpy()
    acc = (preds == Y_np).mean() * 100.0
    cm = confusion_matrix(Y_np, preds, labels=list(range(10)))
    miscls = len(Y_np) - int((preds == Y_np).sum())
    print(f"\n--- Eval: {desc} ---")
    print(f"Samples: {len(Y_np)} | Accuracy: {acc:.2f}% | Misclassified: {miscls}/{len(Y_np)}")
    print("Confusion matrix:\n", cm)

    save_confusion(cm, os.path.join(PLOTS_RED_DIR, save_conf_name), title=f"{desc}")
    return acc, cm


# Evaluate on clean subset (same used for adv generation)
clean_acc, clean_cm = evaluate_numpy_set(X_adv_source, Y_adv_source, "Clean-Test-Subset", "baseline_confusion_clean_subset.png")

# Evaluate on patched poison set
if len(poison_imgs) > 0:
    X_poison_np = np.stack(poison_imgs, axis=0)
    Y_poison_np = np.array(poison_labels)
    poison_acc, poison_cm = evaluate_numpy_set(X_poison_np, Y_poison_np, "Patched-Poison", "poison_patch_confusion_baseline.png")
else:
    poison_acc, poison_cm = None, None

# Evaluate on FGSM set
fgsm_acc, fgsm_cm = evaluate_numpy_set(X_adv_fgsm, Y_adv_source, "FGSM", "fgsm_confusion_baseline.png")

# Evaluate on PGD set
pgd_acc, pgd_cm = evaluate_numpy_set(X_adv_pgd, Y_adv_source, "PGD", "pgd_confusion_baseline.png")



# Comparison bar chart (clean vs attacks)

labels = ["Clean", "Poison Patch", "FGSM", "PGD"]
values = [
    float(clean_acc),
    float(poison_acc) if poison_acc is not None else 0.0,
    float(fgsm_acc),
    float(pgd_acc),
]

plt.figure(figsize=(7, 5))
bars = plt.bar(labels, values, color=['green', 'blue', 'orange', 'red'])
plt.title("Baseline Accuracy vs Attacks")
plt.ylabel("Accuracy (%)")
plt.ylim(0, 100)
for bar, v in zip(bars, values):
    plt.text(bar.get_x() + bar.get_width() / 2, v + 1.0, f"{v:.1f}%", ha='center', fontsize=10)
out_cmp = os.path.join(PLOTS_RED_DIR, "baseline_accuracy_vs_attacks.png")
plt.savefig(out_cmp, dpi=150)
plt.close()
print(f"\nSaved comparison chart: {out_cmp}")


# Inference time (on clean subset)

# measure average inference time on first sample of clean subset
sample = torch.from_numpy(X_adv_source[0]).unsqueeze(0).float()
sample = normalize_for_model_tensor(sample)
sample = sample.to(DEVICE)

start = time.time()
for _ in range(1000):
    _ = baseline_model(sample)
end = time.time()
avg_ms = (end - start) / 1000 * 1000.0
print(f"\nAverage Inference Time per Image (baseline, clean subset): {avg_ms:.4f} ms")

print("\nAll done. Confusion matrices and comparison chart saved in:", PLOTS_RED_DIR)
