"""Ajustement fin d'EfficientNet avec utilitaires de visualisation.

Ce module reprend le pipeline d'entraînement du notebook et ajoute une fonction
pour tracer la perte d'entraînement et l'accuracy de validation pour chaque base.
"""
import random
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
import timm
from PIL import Image
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from torch import nn, optim
from torch.utils.data import DataLoader, Dataset, random_split
from torchvision import transforms

SEED = 42
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(SEED)
np.random.seed(SEED)
random.seed(SEED)

BATCH_SIZE = 16
LR = 1e-4
EPOCHS = 100


class FaceDataset(Dataset):
    """Chargeur de données pour les jeux de visages au format NPZ."""

    def __init__(self, npz_path: str, train: bool = True, augment: bool = False):
        data = np.load(npz_path, allow_pickle=True)
        self.imgs = data['images']
        self.labels = data['labels']
        self.subjects = data['subject_id']
        base = [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
        if train and augment:
            aug = [
                transforms.RandomResizedCrop(224, scale=(0.9, 1.0)),
                transforms.RandomHorizontalFlip(),
                transforms.ColorJitter(0.2, 0.2, 0.2),
            ]
            self.tf = transforms.Compose(aug + base)
        else:
            self.tf = transforms.Compose(base)

    def __len__(self) -> int:  # pragma: no cover - tiny utility
        return len(self.labels)

    def __getitem__(self, idx: int):
        img = Image.fromarray(self.imgs[idx].astype('uint8'))
        return self.tf(img), int(self.labels[idx]), int(self.subjects[idx])


def finetune_efficientnet(npz_preproc: str):
    """Ajuste EfficientNet sur un jeu NPZ et consigne l'historique d'entraînement.

    Paramètres
    ----------
    npz_preproc : str
        Chemin du jeu prétraité (`images`, `labels`, `subject_id`).

    Retours
    -------
    model : torch.nn.Module
        Modèle EfficientNet après ajustement (seules les couches dégélées sont mises à jour).
    history : dict
        Métriques par époque avec les clés ``train_loss`` et ``val_acc``.
    """
    data = np.load(npz_preproc, allow_pickle=True)
    nclass = len(np.unique(data['labels']))
    ds = FaceDataset(npz_preproc, train=True, augment=True)
    train_n = int(0.8 * len(ds))
    ds_train, ds_val = random_split(
        ds,
        [train_n, len(ds) - train_n],
        generator=torch.Generator().manual_seed(SEED),
    )
    loader = DataLoader(ds_train, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(ds_val, batch_size=BATCH_SIZE)

    model = timm.create_model('efficientnet_b0', pretrained=True, num_classes=nclass)
    for name, param in model.named_parameters():
        if not name.startswith('blocks.6') and 'classifier' not in name:
            param.requires_grad = False
    model = model.to(DEVICE)
    opt = optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=LR)
    crit = nn.CrossEntropyLoss()
    history = {'train_loss': [], 'val_acc': []}

    for ep in range(EPOCHS):
        model.train()
        total, train_loss = 0, 0.0
        for xb, yb, _ in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = crit(logits, yb)
            loss.backward()
            opt.step()
            train_loss += loss.item() * xb.size(0)
            total += xb.size(0)
        history['train_loss'].append(train_loss / total)

        model.eval()
        correct = total = 0
        with torch.no_grad():
            for xb, yb, _ in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                pred = model(xb).argmax(dim=1)
                correct += (pred == yb).sum().item()
                total += yb.size(0)
        history['val_acc'].append(correct / total)
        print(
            f"Epoch {ep + 1} loss {history['train_loss'][-1]:.4f} "
            f"val_acc {history['val_acc'][-1]:.4f}"
        )

    return model, history


def extract_feats(model, npz_preproc: str, out_npz: str):
    """Génère les embeddings du modèle ajusté et les enregistre."""
    ds = FaceDataset(npz_preproc, train=False, augment=False)
    loader = DataLoader(ds, batch_size=BATCH_SIZE, shuffle=False)
    feats, labs, subs = [], [], []
    model.eval()
    with torch.no_grad():
        for xb, yb, sb in loader:
            xb = xb.to(DEVICE)
            out = model.forward_features(xb)
            fmap = out[-1] if isinstance(out, (list, tuple)) else out
            pool = torch.flatten(torch.nn.functional.adaptive_avg_pool2d(fmap, (1, 1)), 1)
            feats.append(pool.cpu().numpy())
            labs.append(yb.numpy())
            subs.append(sb.numpy())
    X = np.concatenate(feats)
    y = np.concatenate(labs)
    s = np.concatenate(subs)
    np.savez(out_npz, feats=X, labels=y, subject_id=s)
    print("Saved features:", out_npz, X.shape)


def classify_CV(npz_feats: str, dataset_name: str, n_splits: int = 10):
    """Évalue un classifieur classique à partir des embeddings gelés."""
    data = np.load(npz_feats)
    X, y = data['feats'], data['labels']
    print(dataset_name, "shapes:", X.shape, y.shape)

    classifier = (
        LogisticRegression(max_iter=5000, class_weight='balanced', random_state=SEED)
        if dataset_name.upper() == "KDEF"
        else RidgeClassifier(alpha=1.0)
    )
    scaler = RobustScaler() if dataset_name.strip().upper() == "JAFFE" else StandardScaler()

    pipe = Pipeline([
        ('scaler', scaler),
        ('pca', PCA(n_components=0.95)),
        ('clf', classifier),
    ])

    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=SEED)
    y_true_all, y_pred_all = [], []
    cv_scores = []

    for fold, (train_idx, test_idx) in enumerate(cv.split(X, y), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        cv_scores.append(acc)
        y_true_all.extend(y_test)
        y_pred_all.extend(y_pred)
        print(f"Fold {fold:02d}: accuracy = {acc:.4f}")

    print(
        f"\n{dataset_name} | Accuracy moyenne CV ({n_splits}-fold): "
        f"{np.mean(cv_scores):.4f} ± {np.std(cv_scores):.4f}"
    )
    cm = confusion_matrix(y_true_all, y_pred_all, labels=np.unique(y))
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        xticklabels=np.unique(y),
        yticklabels=np.unique(y),
    )
    plt.title(f"{dataset_name} Confusion Matrix (CV {n_splits}-fold)")
    plt.xlabel('Prédiction')
    plt.ylabel('Vérité terrain')
    plt.show()
    print(
        classification_report(
            y_true_all,
            y_pred_all,
            target_names=[str(label) for label in np.unique(y)],
        )
    )


def plot_history(history: dict, dataset_name: str, save_path: Optional[str] = None):
    """Trace la perte d'entraînement et l'accuracy de validation.

    Paramètres
    ----------
    history : dict
        Dictionnaire renvoyé par ``finetune_efficientnet`` contenant ``train_loss`` et ``val_acc``.
    dataset_name : str
        Nom du jeu de données affiché dans les titres.
    save_path : Optional[str]
        Emplacement optionnel où sauvegarder la figure.
    """

    epochs = np.arange(1, len(history['train_loss']) + 1)
    fig, ax1 = plt.subplots(figsize=(8, 4))

    color_loss = '#1f77b4'
    ax1.plot(epochs, history['train_loss'], color=color_loss, label='Loss entraînement')
    ax1.set_xlabel('Époque')
    ax1.set_ylabel('Loss', color=color_loss)
    ax1.tick_params(axis='y', labelcolor=color_loss)

    ax2 = ax1.twinx()
    color_acc = '#ff7f0e'
    ax2.plot(epochs, history['val_acc'], color=color_acc, label='Accuracy validation')
    ax2.set_ylabel('Accuracy', color=color_acc)
    ax2.tick_params(axis='y', labelcolor=color_acc)

    fig.suptitle(f'Évolution apprentissage - {dataset_name}')

    lines, labels = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines + lines2, labels + labels2, loc='upper right')

    fig.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200)
        print(f"Courbes enregistrées dans {save_path!r}")
    plt.show()
    plt.close(fig)


if __name__ == '__main__':
    for base in [
        "../kdef_preprocessed_subj.npz",
        "../jaffe_preprocessed_subj.npz",
        "../rafd_preprocessed_subj.npz",
    ]:
        name = Path(base).stem.split('_')[0].upper()
        print(f"\n=== Fine-tuning {name} ===")
        model_ft, history = finetune_efficientnet(base)
        plot_history(history, name, save_path=f"plots/{name.lower()}_training_curves.png")
        outfeats = base.replace("preprocessed_subj", "features_subj")
        extract_feats(model_ft, base, outfeats)
        classify_CV(outfeats, name, n_splits=10)
