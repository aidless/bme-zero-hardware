#!/usr/bin/env python3
"""第七轮 · 同协议 head-to-head：冻结特征 + 同一 linear probe。

Rad-DINO（胸片预训练）CLS 768d 的 test prob 来自 bench_frontier_raddino.py；
这里补 ResNet18（ImageNet 预训练）冻结特征 + 同一 StandardScaler+LR linear probe，
在同一 PneumoniaMNIST test split 上做配对 bootstrap + McNemar。

这才是公平对比：同样是"冻结 backbone + linear probe、不 finetune"，只差预训练数据域
（CXR vs 自然图像）。回答：领域对口预训练到底值多少 AUC。
"""
import json
import os
import numpy as np
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "data", "frontier")
SEED = 42
N_BOOT = 2000


def extract_resnet(ds, model, preprocess, name):
    import torch
    feats, labels = [], []
    with torch.no_grad():
        for i in range(len(ds)):
            img, lab = ds[i]
            if not isinstance(img, Image.Image):
                img = Image.fromarray(img)
            img = img.convert("RGB")
            t = preprocess(img).unsqueeze(0)  # CPU：外部进程占满显存，避免 OOM
            f = model(t).cpu().numpy().ravel()
            feats.append(f)
            labels.append(int(np.asarray(lab).ravel()[0]))
    return np.asarray(feats), np.asarray(labels)


def main():
    import torch
    import torchvision.models as models
    from torchvision import transforms
    from medmnist import PneumoniaMNIST

    torch.manual_seed(SEED); np.random.seed(SEED)

    # ResNet18 ImageNet 冻结 backbone（去掉 fc，输出 512d）
    wpath = os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth")
    m = models.resnet18(weights=None)
    sd = torch.load(wpath, map_location="cpu", weights_only=True)
    m.load_state_dict(sd)
    m.fc = torch.nn.Identity()
    m = m.eval()  # CPU 推理（外部进程占满 GPU 显存）
    pre = transforms.Compose([
        transforms.Resize(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])

    ds_tr = PneumoniaMNIST(split="train", download=True, transform=None)
    ds_te = PneumoniaMNIST(split="test", download=True, transform=None)
    print("extracting ResNet18 features...", flush=True)
    Xtr, ytr = extract_resnet(ds_tr, m, pre, "train")
    Xte, yte = extract_resnet(ds_te, m, pre, "test")
    print(f"ResNet18 feats {Xtr.shape} {Xte.shape}", flush=True)

    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(max_iter=3000, random_state=SEED))
    clf.fit(Xtr, ytr)
    prob_r18 = clf.predict_proba(Xte)[:, 1]
    auc_r18 = float(roc_auc_score(yte, prob_r18))
    acc_r18 = float(accuracy_score(yte, (prob_r18 >= 0.5).astype(int)))

    # Rad-DINO test prob（来自上一脚本，同一 test split 同顺序）
    prob_rd = np.load(os.path.join(OUT, "raddino_test_prob.npy"))
    assert len(prob_rd) == len(yte), "test prob 长度不一致"
    auc_rd = float(roc_auc_score(yte, prob_rd))
    acc_rd = float(accuracy_score(yte, (prob_rd >= 0.5).astype(int)))

    # 配对 bootstrap（同一 test 集，两套预测配对重采样）
    rng = np.random.default_rng(SEED)
    d_auc, d_acc = [], []
    for _ in range(N_BOOT):
        idx = rng.integers(0, len(yte), len(yte))
        if len(np.unique(yte[idx])) < 2:
            continue
        d_auc.append(roc_auc_score(yte[idx], prob_rd[idx]) -
                     roc_auc_score(yte[idx], prob_r18[idx]))
        d_acc.append(accuracy_score(yte[idx], (prob_rd[idx] >= 0.5).astype(int)) -
                     accuracy_score(yte[idx], (prob_r18[idx] >= 0.5).astype(int)))
    d_auc, d_acc = np.asarray(d_auc), np.asarray(d_acc)
    ci_auc = [float(np.quantile(d_auc, 0.025)), float(np.quantile(d_auc, 0.975))]
    ci_acc = [float(np.quantile(d_acc, 0.025)), float(np.quantile(d_acc, 0.975))]

    # McNemar（正确/错误配对）
    c_rd = (prob_rd >= 0.5).astype(int) == yte
    c_r18 = (prob_r18 >= 0.5).astype(int) == yte
    b = int(np.sum(c_rd & ~c_r18))  # Rad-DINO 对、ResNet 错
    c = int(np.sum(~c_rd & c_r18))  # Rad-DINO 错、ResNet 对
    from scipy.stats import binomtest
    mcnemar_p = float(binomtest(b, b + c, 0.5).pvalue) if b + c else 1.0

    out = {
        "protocol": "frozen backbone + StandardScaler + LogisticRegression linear probe (no finetune), same split",
        "n_test": int(len(yte)),
        "arms": {
            "rad_dino_cxr": {"auc": auc_rd, "acc": acc_rd,
                             "pretrain": "chest X-ray DINOv2", "feature_dim": 768},
            "resnet18_imagenet": {"auc": auc_r18, "acc": acc_r18,
                                  "pretrain": "ImageNet supervised", "feature_dim": 512},
        },
        "paired_diff_rad_dino_minus_resnet18": {
            "auc_diff": auc_rd - auc_r18, "auc_diff_ci95": ci_auc,
            "acc_diff": acc_rd - acc_r18, "acc_diff_ci95": ci_acc,
            "mcnemar_b_rd_only": b, "mcnemar_c_r18_only": c,
            "mcnemar_p": mcnemar_p,
        },
        "verdict": {
            "auc_ci_excludes_0": bool(ci_auc[0] > 0 or ci_auc[1] < 0),
            "statement": ("领域预训练有可测优势" if (ci_auc[0] > 0 or ci_auc[1] < 0)
                          else "同协议下两 backbone 无显著差异"),
        },
        "seed": SEED, "n_boot": N_BOOT,
    }
    with open(os.path.join(OUT, "headtohead_metrics.json"), "w") as f:
        json.dump(out, f, indent=2)
    np.save(os.path.join(OUT, "resnet18_test_prob.npy"), prob_r18)
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
