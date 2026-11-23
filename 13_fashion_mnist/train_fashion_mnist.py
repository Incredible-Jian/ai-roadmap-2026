import argparse
import copy
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset, random_split
from torchvision import datasets, transforms


CLASS_NAMES = (
    "T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
    "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot",
)
NUM_CLASSES = len(CLASS_NAMES)


def make_loaders(data_dir, seed, smoke_test):
    # 1. The official test set stays separate from the training/validation split.
    if smoke_test:
        # Synthetic data only: check that the pipeline runs without downloading.
        generator = torch.Generator().manual_seed(seed)

        def synthetic_set(size):
            return TensorDataset(
                torch.rand(size, 1, 28, 28, generator=generator),
                torch.arange(size) % NUM_CLASSES,
            )

        full_train, test_set = synthetic_set(190), synthetic_set(70)
        val_size = 28
    else:
        transform = transforms.ToTensor()
        full_train = datasets.FashionMNIST(data_dir, train=True, download=True, transform=transform)
        test_set = datasets.FashionMNIST(data_dir, train=False, download=True, transform=transform)
        val_size = 5000

    train_set, val_set = random_split(
        full_train, [len(full_train) - val_size, val_size],
        generator=torch.Generator().manual_seed(seed),
    )
    train = DataLoader(train_set, batch_size=64, shuffle=True,
                       generator=torch.Generator().manual_seed(seed))
    val = DataLoader(val_set, batch_size=64)
    test = DataLoader(test_set, batch_size=64)
    return train, val, test


def make_model():
    # 2. Pool twice: 28 -> 14 -> 7. Return one raw logit per class.
    return nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
        nn.Flatten(), nn.Linear(32 * 7 * 7, NUM_CLASSES),
    )


def train_one_epoch(model, loader, criterion, optimizer, inspect_batch):
    # 3. Only the training loop updates weights.
    model.train()
    total_loss = 0.0
    for step, (images, labels) in enumerate(loader):
        optimizer.zero_grad()
        logits = model(images)
        if inspect_batch and step == 0:
            print(f"First batch | images {tuple(images.shape)} | logits {tuple(logits.shape)}"
                  f" | labels {tuple(labels.shape)} {labels.dtype}")
            print(f"Label range in batch: {labels.min().item()} to {labels.max().item()}")
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item() * labels.numel()
    return total_loss / len(loader.dataset)


@torch.no_grad()
def evaluate(model, loader, criterion, collect_errors=False):
    # 4. Use one fixed set of weights. Rows = true; columns = predicted.
    model.eval()
    total_loss, correct = 0.0, 0
    matrix = torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.long)
    mistakes = []
    for images, labels in loader:
        logits = model(images)
        predictions = logits.argmax(dim=1)
        total_loss += criterion(logits, labels).item() * labels.numel()
        correct += (predictions == labels).sum().item()
        if collect_errors:
            for image, actual, predicted in zip(images, labels.tolist(), predictions.tolist()):
                matrix[actual, predicted] += 1
                if actual != predicted and len(mistakes) < 12:
                    mistakes.append((image, actual, predicted))
    size = len(loader.dataset)
    return total_loss / size, correct / size, matrix, mistakes


def save_mistakes(mistakes, path):
    fig, axes = plt.subplots(3, 4, figsize=(11, 8))
    for axis in axes.flat:
        axis.axis("off")
    for axis, (image, actual, predicted) in zip(axes.flat, mistakes):
        axis.imshow(image[0], cmap="gray", vmin=0, vmax=1)
        axis.set_title(f"True: {CLASS_NAMES[actual]}\nPred: {CLASS_NAMES[predicted]}", fontsize=9)
    if not mistakes:
        fig.suptitle("No misclassified examples")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Day15: Fashion-MNIST classification on CPU")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("results"))
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be at least 1")

    torch.manual_seed(args.seed)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    if args.smoke_test:
        print("Smoke test: synthetic data. Metrics are not Fashion-MNIST results.")
    train, val, test = make_loaders(args.data_dir, args.seed, args.smoke_test)
    print("Train / Validation / Test:", *(len(loader.dataset) for loader in (train, val, test)))
    model = make_model()
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    # 5. Pick weights by validation loss; evaluate test only after loading them.
    best_loss = float("inf")
    best_epoch, best_state = None, None
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train, criterion, optimizer, epoch == 1)
        val_loss, val_acc, _, _ = evaluate(model, val, criterion)
        print(f"Epoch {epoch:2d}/{args.epochs} | Train loss {train_loss:.4f} | "
              f"Val loss {val_loss:.4f} | Val acc {val_acc:.2%}")
        if val_loss < best_loss:
            best_loss, best_epoch = val_loss, epoch
            best_state = copy.deepcopy(model.state_dict())
    if best_state is None:
        raise RuntimeError("No valid checkpoint: inspect the validation loss for NaN or Inf.")
    model.load_state_dict(best_state)
    test_loss, test_acc, matrix, mistakes = evaluate(model, test, criterion, collect_errors=True)
    assert matrix.sum().item() == len(test.dataset), "Missing test predictions"
    print(f"Seed {args.seed} | Best epoch {best_epoch} | Best val loss {best_loss:.4f}")
    print(f"Test loss {test_loss:.4f} | Test acc {test_acc:.2%}")
    print("Class IDs:", list(enumerate(CLASS_NAMES)))
    print("Confusion matrix (rows=true, columns=predicted):")
    print(matrix)
    pairs = [(matrix[i, j].item(), i, j)
             for i in range(NUM_CLASSES) for j in range(NUM_CLASSES) if i != j]
    for count, actual, predicted in sorted(pairs, reverse=True)[:3]:
        if count:
            print(f"{CLASS_NAMES[actual]} -> {CLASS_NAMES[predicted]}: "
                  f"{count}/{matrix[actual].sum().item()} true samples")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    prefix = "smoke" if args.smoke_test else "fashion_mnist"
    path = args.output_dir / f"{prefix}_mistakes_seed_{args.seed}.png"
    save_mistakes(mistakes, path)
    print("Mistake gallery saved:", path)


if __name__ == "__main__":
    main()
