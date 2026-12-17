import argparse, json, os, torch
from torch.utils.data import DataLoader
from models.custom_cnn import CustomCNNDetector
from data.dataset import IndoorObjectDataset, collate_fn
from training.targets import assign_targets
from training.loss import CustomDetectionLoss

ANCHOR_VALUES = [
    [[13.4, 36.3], [29.0, 50.3], [35.7, 97.4]],
    [[67.5, 67.1], [65.3, 138.2], [128.0, 100.6]],
    [[118.6, 198.4], [233.0, 141.2], [305.2, 338.4]]
]
CLASS_COUNTS = [2338, 2398, 91, 69, 2657, 1461]

def run_epoch(model, loader, criterion, anchors, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total, batches = 0.0, 0
    for images, targets in loader:
        images = images.to(device, non_blocking=True)
        target_maps = assign_targets(targets, anchors, len(images), device)
        if training: optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            predictions = model(images)
            loss = criterion(predictions, target_maps)["total_loss"]
            if training:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
                optimizer.step()
        total += loss.detach().item()
        batches += 1
    return total / max(batches, 1)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--output", default="checkpoints")
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=0.001)
    args = parser.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(args.output, exist_ok=True)
    train_ds = IndoorObjectDataset(args.dataset, "train", 416)
    val_ds = IndoorObjectDataset(args.dataset, "val", 416)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=2, pin_memory=device.type == "cuda", collate_fn=collate_fn)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False,
                            num_workers=2, pin_memory=device.type == "cuda", collate_fn=collate_fn)
    anchors = torch.tensor(ANCHOR_VALUES, dtype=torch.float32, device=device)
    counts = torch.tensor(CLASS_COUNTS, dtype=torch.float32, device=device)
    weights = torch.sqrt(counts.sum() / (6 * counts))
    weights = weights / weights.mean()
    model = CustomCNNDetector(6).to(device)
    criterion = CustomDetectionLoss(weights).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0005)
    history, best_val = {"train_loss": [], "val_loss": []}, float("inf")
    for epoch in range(1, args.epochs + 1):
        tr = run_epoch(model, train_loader, criterion, anchors, device, optimizer)
        va = run_epoch(model, val_loader, criterion, anchors, device)
        history["train_loss"].append(tr); history["val_loss"].append(va)
        state = {"epoch": epoch, "model_state_dict": model.state_dict(),
                 "optimizer_state_dict": optimizer.state_dict(), "anchors": anchors.cpu(),
                 "class_weights": weights.cpu(), "train_loss": tr, "val_loss": va, "history": history}
        torch.save(state, os.path.join(args.output, "last.pth"))
        if va < best_val:
            best_val = va
            torch.save(state, os.path.join(args.output, "best.pth"))
        with open(os.path.join(args.output, "history.json"), "w") as f: json.dump(history, f, indent=2)
        print(f"Epoch {epoch}/{args.epochs} | train={tr:.6f} | val={va:.6f}")

if __name__ == "__main__": main()
