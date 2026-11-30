"""
BCI Competition IV-2a: EEG Conformer-style classification + mu/beta ablation.
Data is downloaded by MOABB on first run. Run from the project folder:
    python train_eeg_conformer.py
For a quick smoke test:
    python train_eeg_conformer.py --subjects 1 --epochs 2 --max-trials 80
"""
import os, json, argparse, random, time, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import butter, sosfiltfilt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix, classification_report
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore", category=RuntimeWarning)
ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
CLASS_NAMES = ["Left hand", "Right hand", "Feet", "Tongue"]

def set_seed(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)

def get_dataset(subjects):
    """MOABB downloads/caches BCI Competition IV-2a files on first use."""
    from moabb.datasets import BNCI2014_001
    from moabb.paradigms import MotorImagery
    dataset = BNCI2014_001()
    paradigm = MotorImagery(n_classes=4, events=["left_hand", "right_hand", "feet", "tongue"],
                            fmin=4, fmax=40, tmin=0.0, tmax=4.0, resample=128)
    print("Downloading/loading BCI IV-2a through MOABB. First run can take a while...")
    X, y, metadata = paradigm.get_data(dataset=dataset, subjects=subjects, return_epochs=False)
    # MOABB normally returns X as (trials, channels, time), y as event strings.
    label_map = {"left_hand": 0, "right_hand": 1, "feet": 2, "tongue": 3}
    if y.dtype.kind in "OUS":
        y = np.array([label_map[str(v).lower()] for v in y], dtype=np.int64)
    else:
        # Defensive mapping if labels are already encoded.
        vals = sorted(np.unique(y).tolist())
        y = np.array([vals.index(v) for v in y], dtype=np.int64)
    groups = metadata["subject"].to_numpy() if "subject" in metadata.columns else np.zeros(len(y))
    return np.asarray(X, dtype=np.float32), y, groups, metadata

def filter_band(X, low, high, fs=128.0):
    sos = butter(4, [low, high], btype="bandpass", fs=fs, output="sos")
    return sosfiltfilt(sos, X, axis=-1).astype(np.float32)

def make_views(X):
    # X is already resampled to 128 Hz by MOABB.
    mu = filter_band(X, 8, 14)
    beta = filter_band(X, 14, 30)
    return {"full_4_40Hz": X, "mu_8_14Hz": mu, "beta_14_30Hz": beta,
            "mu_beta_fusion": np.concatenate([mu, beta], axis=1)}

class EEGDataset(Dataset):
    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return self.X[i], self.y[i]

class EEGConformerLite(nn.Module):
    """
    Compact EEG Conformer-style network: temporal convolution, spatial convolution,
    pooling, Transformer encoder, and classifier. Input: (batch, channels, time).
    """
    def __init__(self, n_channels, n_classes=4, d_model=64, heads=4, layers=2, dropout=0.35):
        super().__init__()
        self.frontend = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=(1, 25), padding=(0, 12), bias=False),
            nn.BatchNorm2d(16),
            nn.ELU(),
            nn.Conv2d(16, 32, kernel_size=(n_channels, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
            nn.Dropout(dropout),
            nn.Conv2d(32, d_model, kernel_size=(1, 15), padding=(0, 7), bias=False),
            nn.BatchNorm2d(d_model),
            nn.ELU(),
            nn.AvgPool2d(kernel_size=(1, 4)),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=heads, dim_feedforward=d_model*2,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(enc_layer, num_layers=layers)
        self.norm = nn.LayerNorm(d_model)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(d_model, n_classes))
    def forward(self, x):
        x = x.unsqueeze(1)             # B,1,C,T
        x = self.frontend(x)            # B,D,1,T'
        x = x.squeeze(2).transpose(1, 2) # B,T',D
        x = self.transformer(x)
        x = self.norm(x.mean(dim=1))
        return self.classifier(x)

def fit_eval(X, y, config_name, epochs=30, batch_size=32, lr=3e-4, seed=42):
    set_seed(seed)
    # Stratified random trial split, explicitly reported; this is not cross-subject evaluation.
    idx = np.arange(len(y))
    train_idx, temp_idx = train_test_split(idx, test_size=0.30, random_state=seed, stratify=y)
    val_idx, test_idx = train_test_split(temp_idx, test_size=0.50, random_state=seed, stratify=y[temp_idx])
    # Normalize using training samples only, per channel.
    scaler = StandardScaler()
    ntr, nc, nt = X[train_idx].shape
    scaler.fit(X[train_idx].transpose(0, 2, 1).reshape(-1, nc))
    def transform(a):
        return scaler.transform(a.transpose(0, 2, 1).reshape(-1, nc)).reshape(len(a), nt, nc).transpose(0, 2, 1).astype(np.float32)
    Xt, Xv, Xte = transform(X[train_idx]), transform(X[val_idx]), transform(X[test_idx])
    train_loader = DataLoader(EEGDataset(Xt, y[train_idx]), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(EEGDataset(Xv, y[val_idx]), batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(EEGDataset(Xte, y[test_idx]), batch_size=batch_size, shuffle=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = EEGConformerLite(X.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    best_val, best_state, best_epoch = -1, None, 0
    patience, wait = 7, 0
    history = []
    for epoch in range(1, epochs+1):
        model.train(); total_loss=0; tr_pred=[]; tr_true=[]
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb); loss = loss_fn(logits, yb)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            total_loss += loss.item()*len(yb)
            tr_pred.extend(logits.argmax(1).detach().cpu().numpy()); tr_true.extend(yb.cpu().numpy())
        model.eval(); vp=[]; vy=[]
        with torch.no_grad():
            for xb,yb in val_loader:
                logits=model(xb.to(device)); vp.extend(logits.argmax(1).cpu().numpy()); vy.extend(yb.numpy())
        tr_acc=accuracy_score(tr_true,tr_pred); val_acc=accuracy_score(vy,vp)
        history.append({"epoch":epoch,"train_loss":total_loss/len(train_idx),"train_accuracy":tr_acc,"val_accuracy":val_acc})
        print(f"[{config_name}] epoch {epoch:02d}/{epochs} loss={total_loss/len(train_idx):.4f} train={tr_acc:.3f} val={val_acc:.3f}")
        if val_acc > best_val:
            best_val, best_epoch = val_acc, epoch
            best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            wait=0
        else:
            wait+=1
            if wait >= patience:
                print("Early stopping.")
                break
    model.load_state_dict(best_state); model.to(device); model.eval()
    yp=[]; yt=[]
    with torch.no_grad():
        for xb,yb in test_loader:
            yp.extend(model(xb.to(device)).argmax(1).cpu().numpy()); yt.extend(yb.numpy())
    test_acc=accuracy_score(yt,yp); macro_f1=f1_score(yt,yp,average="macro",zero_division=0)
    print(f"\n{config_name}: best val={best_val:.4f} (epoch {best_epoch}), test={test_acc:.4f}, macro-F1={macro_f1:.4f}")
    print(classification_report(yt,yp,labels=[0,1,2,3],target_names=CLASS_NAMES,zero_division=0))
    torch.save({"state_dict":model.state_dict(),"n_channels":X.shape[1],"class_names":CLASS_NAMES,
                "config":config_name,"best_epoch":best_epoch}, OUT/f"{config_name}.pt")
    pd.DataFrame(history).to_csv(OUT/f"{config_name}_history.csv",index=False)
    cm=confusion_matrix(yt,yp,labels=[0,1,2,3])
    return {"configuration":config_name,"n_trials":len(y),"channels":X.shape[1],
            "train_accuracy_at_last_epoch":history[-1]["train_accuracy"],
            "best_validation_accuracy":best_val,"best_epoch":best_epoch,
            "test_accuracy":test_acc,"test_macro_f1":macro_f1,
            "confusion_matrix":cm.tolist(),"classification_report":classification_report(yt,yp,labels=[0,1,2,3],target_names=CLASS_NAMES,output_dict=True,zero_division=0)}

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--subjects",type=int,nargs="+",default=list(range(1,10)),help="Subject IDs, e.g. --subjects 1 2 3")
    p.add_argument("--epochs",type=int,default=30)
    p.add_argument("--batch-size",type=int,default=32)
    p.add_argument("--max-trials",type=int,default=0,help="Optional quick-run cap per class; 0=all trials")
    p.add_argument("--configs",nargs="+",default=["full_4_40Hz","mu_8_14Hz","beta_14_30Hz","mu_beta_fusion"])
    args=p.parse_args()
    print("Device:", "CUDA" if torch.cuda.is_available() else "CPU")
    X,y,groups,metadata=get_dataset(args.subjects)
    print("Loaded X:",X.shape,"labels:",dict(zip(*np.unique(y,return_counts=True))))
    if args.max_trials:
        rng=np.random.default_rng(42); keep=[]
        for c in np.unique(y):
            ix=np.where(y==c)[0]; keep.extend(rng.choice(ix,min(args.max_trials,len(ix)),replace=False))
        keep=np.array(sorted(keep)); X,y,groups=X[keep],y[keep],groups[keep]
        print("Quick-run subset:",X.shape)
    views=make_views(X)
    results=[]
    for name in args.configs:
        if name not in views:
            print("Skipping unknown config",name); continue
        results.append(fit_eval(views[name],y,name,args.epochs,args.batch_size))
    summary=pd.DataFrame([{k:v for k,v in r.items() if k not in ("confusion_matrix","classification_report")} for r in results])
    summary.to_csv(OUT/"comparison_results.csv",index=False)
    with open(OUT/"detailed_results.json","w") as f: json.dump(results,f,indent=2)
    if len(summary):
        ax=summary.set_index("configuration")[["best_validation_accuracy","test_accuracy","test_macro_f1"]].plot(kind="bar",ylim=(0,1),figsize=(10,5))
        ax.set_ylabel("Score"); ax.set_title("BCI IV-2a: EEG Conformer-style μ/β comparison"); ax.legend(loc="lower right")
        plt.tight_layout(); plt.savefig(OUT/"comparison_plot.png",dpi=160); plt.close()
    print("\nSaved results in:",OUT)
    print(summary.to_string(index=False))

if __name__=="__main__":
    main()
