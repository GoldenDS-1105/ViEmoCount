"""Fine-tune một mô hình transformer (mặc định ViSoBERT) cho phân loại cảm xúc đa nhãn.

Chạy trên GPU (Kaggle, Vast.ai) hoặc thử nhanh trên Mac (MPS) / CPU.
Kết quả ghi cùng định dạng với scripts/run_tfidf.py để so sánh trực tiếp:
    results/runs/<run_name>/seed<k>/{metrics.json, probs_dev.npy, probs_test.npy, log.json}
    results/runs/<run_name>/summary_seeds.json   (trung bình ± độ lệch chuẩn qua các seed)

Ví dụ (chạy từ thư mục Project):
    # E0c: tái lập ViSoBERT đúng công thức của bài gốc (pos_weight, lr 5e-5, 12 epoch, pooler)
    python scripts/train_transformer.py --paper_recipe --run_name E0c_visobert_paper
    # E0b: PhoBERT theo công thức bài gốc (cần tách từ bằng pyvi)
    python scripts/train_transformer.py --paper_recipe --model vinai/phobert-base-v2 --segment pyvi --run_name E0b_phobert_paper
    # E1b: thêm đầu đếm nhãn (F2)
    python scripts/train_transformer.py --paper_recipe --count_head --run_name E1b_visobert_count
    # E1c: Asymmetric Loss (F3)
    python scripts/train_transformer.py --paper_recipe --loss asl --run_name E1c_visobert_asl
    # E2: chuyển nền tảng
    python scripts/train_transformer.py --paper_recipe --split platform_fb  --run_name E2a_fb
    python scripts/train_transformer.py --paper_recipe --split platform_mix --run_name E2b_mix
    # Thử code chạy được không (vài trăm câu, 1 epoch)
    python scripts/train_transformer.py --limit 300 --epochs 1 --seeds 42
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from viemo.data import NUM_LABELS, to_matrix  # noqa: E402
from viemo import metrics as M  # noqa: E402
from run_tfidf import evaluate_all_strategies  # noqa: E402

SPLITS = {
    # tên: (file train, file dev)
    "standard": ("standard_train", "standard_val"),
    "platform_fb": ("platform_fb_train", "platform_fb_val"),
    "platform_mix": ("platform_mix_train", "standard_val"),
}
GROUPS = ["facebook", "tiktok", "youtube", "other"]
N_COUNT = 4  # lớp số nhãn: 1, 2, 3, 4+


# ----------------------------------------------------------------------------- dữ liệu
def read_ids(name: str) -> list[str]:
    return [x for x in (ROOT / "data" / "splits" / f"{name}.txt").read_text().split("\n") if x]


def load_frame() -> pd.DataFrame:
    df = pd.read_csv(ROOT / "data" / "processed" / "all.csv", dtype={"id": str}, keep_default_na=False)
    df["labels"] = df["labels"].apply(lambda s: [int(x) for x in s.strip("[]").split(",") if x != ""])
    df["drop_leak"] = df["drop_leak"].astype(str) == "True"
    return df.set_index("id", drop=False)


def prepare_texts(texts: list[str], lowercase: bool, segment: str) -> list[str]:
    if lowercase:
        texts = [t.lower() for t in texts]
    if segment == "pyvi":
        from pyvi import ViTokenizer  # PhoBERT cần văn bản đã tách từ
        texts = [ViTokenizer.tokenize(t) for t in texts]
    return texts


class TextSet(Dataset):
    def __init__(self, texts, y):
        self.texts, self.y = list(texts), y

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, i):
        return self.texts[i], self.y[i]


def make_collate(tok, max_len):
    def collate(batch):
        texts, ys = zip(*batch)
        enc = tok(list(texts), truncation=True, max_length=max_len, padding=True, return_tensors="pt")
        y = np.stack(ys)
        enc["labels"] = torch.tensor(y, dtype=torch.float32)
        enc["count"] = torch.tensor(np.clip(y.sum(1), 1, N_COUNT) - 1, dtype=torch.long)
        return enc
    return collate


# ----------------------------------------------------------------------------- mô hình
class MultiLabelHead(nn.Module):
    """Encoder + vector câu ([CLS] hoặc pooler) + dropout + 28 logit; tuỳ chọn thêm đầu đếm số nhãn (F2)."""

    def __init__(self, name: str, n_labels: int, dropout: float, pooling: str, count_head: bool):
        super().__init__()
        self.encoder = AutoModel.from_pretrained(name)
        self.pooling = pooling
        self.drop = nn.Dropout(dropout)
        h = self.encoder.config.hidden_size
        self.out = nn.Linear(h, n_labels)
        self.count = nn.Linear(h, N_COUNT) if count_head else None

    def forward(self, input_ids, attention_mask, **_):
        o = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        pooled = getattr(o, "pooler_output", None)
        h = pooled if (self.pooling == "pooler" and pooled is not None) else o.last_hidden_state[:, 0]
        h = self.drop(h)
        return self.out(h), (self.count(h) if self.count is not None else None)


class AsymmetricLoss(nn.Module):
    """Asymmetric Loss (Ridnik và cs., 2021) cho đa nhãn: giảm trọng số các nhãn âm dễ."""

    def __init__(self, gamma_neg=4.0, gamma_pos=0.0, clip=0.05, eps=1e-8):
        super().__init__()
        self.gn, self.gp, self.clip, self.eps = gamma_neg, gamma_pos, clip, eps

    def forward(self, logits, y):
        p = torch.sigmoid(logits)
        p_neg = (p - self.clip).clamp(min=0) if self.clip > 0 else p
        loss_pos = y * torch.log(p.clamp(min=self.eps)) * (1 - p) ** self.gp
        loss_neg = (1 - y) * torch.log((1 - p_neg).clamp(min=self.eps)) * p_neg ** self.gn
        return -(loss_pos + loss_neg).sum(1).mean()


def pick_device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def set_seed(seed: int):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def predict(model, loader, device, amp) -> tuple[np.ndarray, np.ndarray | None]:
    model.eval()
    probs, counts = [], []
    for b in loader:
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits, count_logits = model(b["input_ids"].to(device), b["attention_mask"].to(device))
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
        if count_logits is not None:
            counts.append(torch.softmax(count_logits.float(), -1).cpu().numpy())
    p = np.concatenate(probs) if probs else np.zeros((0, NUM_LABELS), dtype=np.float32)
    return p, (np.concatenate(counts) if counts else None)


def topk_by_count(probs: np.ndarray, count_probs: np.ndarray) -> np.ndarray:
    """F2: lấy k nhãn có xác suất cao nhất, k = số nhãn mà đầu đếm dự đoán."""
    k = count_probs.argmax(1) + 1
    order = np.argsort(-probs, axis=1)
    pred = np.zeros_like(probs, dtype=np.int8)
    for i, ki in enumerate(k):
        pred[i, order[i, :ki]] = 1
    return pred


def score_block(y, pred) -> dict:
    return {**M.core_scores(y, pred), **M.cardinality_scores(y, pred), "by_gold_count": M.by_gold_count(y, pred),
            "per_label_f1": M.per_label_f1(y, pred).round(2).tolist()}


# ----------------------------------------------------------------------------- một seed
def run_seed(args, seed, tok, data, device, out_dir: Path) -> dict:
    set_seed(seed)
    amp = device.type == "cuda" and not args.no_fp16
    collate = make_collate(tok, args.max_len)
    g = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(TextSet(data["train"][0], data["train"][1]), batch_size=args.batch_size,
                              shuffle=True, collate_fn=collate, generator=g)
    eval_loaders = {k: DataLoader(TextSet(t, y), batch_size=args.batch_size * 2, collate_fn=collate)
                    for k, (t, y) in data.items() if k != "train"}

    model = MultiLabelHead(args.model, NUM_LABELS, args.dropout, args.pooling, args.count_head).to(device)
    no_decay = ["bias", "LayerNorm.weight", "layer_norm.weight"]
    params = [
        {"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)],
         "weight_decay": args.weight_decay},
        {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0},
    ]
    opt = torch.optim.AdamW(params, lr=args.lr)
    total = len(train_loader) * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(args.warmup * total), total)
    if args.loss == "asl":
        loss_fn = AsymmetricLoss()
    else:
        pw = None
        if args.pos_weight:
            cnt = np.maximum(data["train"][1].sum(0), 1)
            pw = torch.tensor((len(data["train"][1]) - cnt) / cnt, dtype=torch.float32, device=device)
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pw)
    count_loss = nn.CrossEntropyLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    y_dev = data["dev"][1]
    best, best_epoch, bad, log = -1.0, -1, 0, []
    ckpt = out_dir / "best_state.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        t0, running = time.time(), 0.0
        for b in train_loader:
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                logits, count_logits = model(b["input_ids"].to(device), b["attention_mask"].to(device))
            loss = loss_fn(logits.float(), b["labels"].to(device))
            if count_logits is not None:
                loss = loss + args.count_weight * count_loss(count_logits.float(), b["count"].to(device))
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            running += loss.item()
        p_dev, _ = predict(model, eval_loaders["dev"], device, amp)
        f1 = M.core_scores(y_dev, M.binarize(p_dev, 0.5))["macro_f1"]
        log.append({"epoch": epoch, "train_loss": running / max(1, len(train_loader)), "dev_macro_f1_at_0.5": f1,
                    "sec": round(time.time() - t0, 1)})
        print(f"  seed {seed} epoch {epoch}: loss {log[-1]['train_loss']:.4f}  dev macro-F1 {f1:.2f}  "
              f"({log[-1]['sec']}s)", flush=True)
        if f1 > best:
            best, best_epoch, bad = f1, epoch, 0
            torch.save(model.state_dict(), ckpt)
        else:
            bad += 1
            if bad >= args.patience:
                print(f"  dừng sớm sau epoch {epoch}", flush=True)
                break

    model.load_state_dict(torch.load(ckpt, map_location=device))
    preds = {k: predict(model, l, device, amp) for k, l in eval_loaders.items()}
    probs = {k: v[0] for k, v in preds.items()}
    if not args.keep_checkpoint:
        ckpt.unlink(missing_ok=True)

    np.save(out_dir / "probs_dev.npy", probs["dev"])
    np.save(out_dir / "probs_test.npy", probs["test"])
    res, _ = evaluate_all_strategies(y_dev, probs["dev"], data["test"][1], probs["test"])
    if args.count_head:
        np.save(out_dir / "count_probs_dev.npy", preds["dev"][1])
        np.save(out_dir / "count_probs_test.npy", preds["test"][1])
        res["T4_count_topk"] = score_block(data["test"][1], topk_by_count(probs["test"], preds["test"][1]))
        gold_c = np.clip(data["test"][1].sum(1), 1, N_COUNT) - 1
        res["count_head_acc_test"] = float((preds["test"][1].argmax(1) == gold_c).mean() * 100)
    # theo nền tảng trên test (ngưỡng riêng từng nhãn tìm trên dev)
    thr = np.asarray(res["_thresholds"]["per_label"])
    by_platform = {}
    for gname in GROUPS:
        key = f"test_{gname}"
        if key not in probs or len(data[key][1]) == 0:
            continue
        y = data[key][1]
        by_platform[gname] = {"n": int(len(y))}
        strategies = [("T0_fixed_0.5", M.binarize(probs[key], 0.5)), ("T2_per_label", M.binarize(probs[key], thr))]
        if args.count_head:
            strategies.append(("T4_count_topk", topk_by_count(probs[key], preds[key][1])))
        for tname, pred in strategies:
            by_platform[gname][tname] = {**M.core_scores(y, pred), **M.cardinality_scores(y, pred)}
        by_platform[gname]["per_label_f1_T2"] = M.per_label_f1(y, strategies[1][1]).round(2).tolist()
    res["by_platform"] = by_platform
    res["_config"] = {**vars(args), "seed": seed, "best_epoch": best_epoch, "best_dev_macro_f1_at_0.5": best,
                      "device": str(device), "amp": amp}
    (out_dir / "metrics.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    (out_dir / "log.json").write_text(json.dumps(log, indent=1))
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return res


# ----------------------------------------------------------------------------- main
def parse_args():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="uitnlp/visobert", help="tên trên Hugging Face hoặc thư mục local")
    ap.add_argument("--split", default="standard", choices=list(SPLITS))
    ap.add_argument("--text_col", default="text_clean", choices=["text", "text_clean", "text_p1"],
                    help="text_clean: NFC + @user (mặc định); text_p1: thêm rút gọn ký tự lặp và teencode")
    ap.add_argument("--lowercase", action="store_true", help="viết thường (bài gốc có làm)")
    ap.add_argument("--segment", default="none", choices=["none", "pyvi"], help="pyvi: tách từ, bắt buộc với PhoBERT")
    ap.add_argument("--loss", default="bce", choices=["bce", "asl"])
    ap.add_argument("--pos_weight", action="store_true", help="BCE có pos_weight = (N - n_nhãn) / n_nhãn như bài gốc")
    ap.add_argument("--pooling", default="cls", choices=["cls", "pooler"], help="bài gốc dùng pooler")
    ap.add_argument("--count_head", action="store_true", help="F2: thêm đầu dự đoán số nhãn 1/2/3/4+")
    ap.add_argument("--count_weight", type=float, default=0.5, help="trọng số loss của đầu đếm")
    ap.add_argument("--max_len", type=int, default=200, help="bài gốc dùng 200")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--warmup", type=float, default=0.1, help="tỉ lệ bước warmup")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--patience", type=int, default=3, help="dừng sớm theo macro-F1 dev ở ngưỡng 0,5")
    ap.add_argument("--paper_recipe", action="store_true",
                    help="đúng công thức notebook tác giả: text_p1 + viết thường, BCE pos_weight, lr 5e-5, "
                         "12 epoch, warmup 1 epoch, dropout 0,2, pooler, không dừng sớm")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    ap.add_argument("--no_fp16", action="store_true")
    ap.add_argument("--limit", type=int, default=0, help=">0: chỉ lấy N câu mỗi tập để thử code")
    ap.add_argument("--run_name", default="", help="mặc định tự đặt từ model, split, loss")
    ap.add_argument("--keep_checkpoint", action="store_true", help="giữ trọng số tốt nhất (~400 MB mỗi seed)")
    args = ap.parse_args()
    if args.paper_recipe:
        # Các giá trị này lấy từ notebook ViSoBERT.ipynb của tác giả; tham số ghi rõ trên dòng lệnh vẫn được giữ
        given = {a.split("=")[0] for a in sys.argv[1:] if a.startswith("--")}
        recipe = {"text_col": "text_p1", "lowercase": True, "pos_weight": args.loss == "bce", "lr": 5e-5,
                  "epochs": 12, "warmup": 1 / 12, "dropout": 0.2, "pooling": "pooler", "patience": 12}
        for k, v in recipe.items():
            if f"--{k}" not in given:
                setattr(args, k, v)
    return args


def main():
    args = parse_args()
    device = pick_device(args.device)
    short = args.model.rstrip("/").split("/")[-1].lower()
    auto = f"{short}_{args.split}_{args.loss}" + ("_count" if args.count_head else "") + \
        ("_paper" if args.paper_recipe else "") + (f"_limit{args.limit}" if args.limit else "")
    run_name = args.run_name or auto
    run_dir = ROOT / "results" / "runs" / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"device={device}  run={run_dir.relative_to(ROOT)}", flush=True)
    print({k: getattr(args, k) for k in ["model", "split", "text_col", "lowercase", "segment", "loss", "pos_weight",
                                         "pooling", "count_head", "lr", "epochs", "dropout", "patience"]}, flush=True)

    df = load_frame()
    tr_name, dev_name = SPLITS[args.split]
    frames = {"train": df.loc[read_ids(tr_name)], "dev": df.loc[read_ids(dev_name)],
              "test": df.loc[read_ids("standard_test")]}
    if args.limit:
        frames = {k: v.head(args.limit) for k, v in frames.items()}
    for gname in GROUPS:
        frames[f"test_{gname}"] = frames["test"][frames["test"].source_group == gname]
    data = {k: (prepare_texts(v[args.text_col].astype(str).tolist(), args.lowercase, args.segment),
                to_matrix(v["labels"])) for k, v in frames.items()}
    print({k: len(v[0]) for k, v in data.items()}, flush=True)
    print("ví dụ đầu vào:", data["train"][0][0][:120], flush=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    t0 = time.time()
    per_seed = {}
    for seed in args.seeds:
        out_dir = run_dir / f"seed{seed}"
        out_dir.mkdir(exist_ok=True)
        res = run_seed(args, seed, tok, data, device, out_dir)
        per_seed[seed] = res
        extra = f"  đếm top-k={res['T4_count_topk']['macro_f1']:.2f}" if "T4_count_topk" in res else ""
        print(f"seed {seed}: test macro-F1  0,5={res['T0_fixed_0.5']['macro_f1']:.2f}  "
              f"ngưỡng riêng={res['T2_per_label']['macro_f1']:.2f}{extra}  "
              f"số nhãn đoán TB={res['T0_fixed_0.5']['mean_pred_labels']:.2f}", flush=True)

    # gộp qua các seed
    keys = ["macro_f1", "weighted_f1", "micro_f1", "samples_f1", "mean_pred_labels", "count_exact_pct",
            "count_fewer_pct", "count_more_pct"]
    agg = {}
    strategies = ["T0_fixed_0.5", "T1_global_tuned", "T2_per_label", "T3_per_label_atleast1"]
    if args.count_head:
        strategies.append("T4_count_topk")
    for strat in strategies:
        agg[strat] = {k: {"mean": float(np.mean([r[strat][k] for r in per_seed.values()])),
                          "std": float(np.std([r[strat][k] for r in per_seed.values()], ddof=1))
                          if len(per_seed) > 1 else 0.0} for k in keys}
    platform = {}
    for gname in GROUPS:
        vals = [r["by_platform"][gname]["T2_per_label"]["macro_f1"] for r in per_seed.values()
                if gname in r["by_platform"]]
        if vals:
            platform[gname] = {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0}
    summary = {"run": run_name, "seeds": args.seeds, "test": agg, "by_platform_T2_macro_f1": platform,
               "config": {k: v for k, v in vars(args).items() if k not in ("seeds",)},
               "runtime_min": round((time.time() - t0) / 60, 1)}
    (run_dir / "summary_seeds.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1))
    m = agg["T0_fixed_0.5"]["macro_f1"]
    print(f"\nXONG {run_name}: macro-F1 (ngưỡng 0,5) = {m['mean']:.2f} ± {m['std']:.2f} "
          f"qua {len(args.seeds)} seed, {summary['runtime_min']} phút", flush=True)


if __name__ == "__main__":
    main()
