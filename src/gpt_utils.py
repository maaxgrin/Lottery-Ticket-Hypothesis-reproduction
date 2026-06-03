import random
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Dataset

from masks import apply_masks, apply_masks_to_gradients


class CharDataset(Dataset):
    """Dataset of overlapping character windows for next-token prediction."""

    def __init__(self, encoded_text, block_size):
        self.encoded_text = encoded_text
        self.block_size = block_size

    def __len__(self):
        return max(0, self.encoded_text.numel() - self.block_size)

    def __getitem__(self, index):
        chunk = self.encoded_text[index : index + self.block_size + 1]
        return chunk[:-1], chunk[1:]


def read_text(path):
    return Path(path).read_text(encoding="utf-8")


def build_vocab(text):
    chars = sorted(set(text))
    stoi = {char: index for index, char in enumerate(chars)}
    itos = {index: char for char, index in stoi.items()}
    return stoi, itos


def encode_text(text, stoi):
    return torch.tensor([stoi[char] for char in text], dtype=torch.long)


def split_encoded_text(encoded_text, train_fraction):
    split_index = int(encoded_text.numel() * train_fraction)
    return encoded_text[:split_index], encoded_text[split_index:]


def build_char_loaders(text_path, block_size, batch_size, train_fraction=0.9):
    text = read_text(text_path)
    stoi, itos = build_vocab(text)
    encoded = encode_text(text, stoi)
    train_encoded, val_encoded = split_encoded_text(encoded, train_fraction)

    train_dataset = CharDataset(train_encoded, block_size)
    val_dataset = CharDataset(val_encoded, block_size)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    vocab = {
        "stoi": stoi,
        "itos": itos,
        "vocab_size": len(stoi),
        "train_characters": train_encoded.numel(),
        "val_characters": val_encoded.numel(),
    }
    return train_loader, val_loader, vocab


def next_batch(data_iter, loader):
    try:
        batch = next(data_iter)
    except StopIteration:
        data_iter = iter(loader)
        batch = next(data_iter)
    return batch, data_iter


def train_gpt_iterations(model, loader, masks, optimizer, device, iterations, log_interval=None):
    model.train()
    data_iter = iter(loader)
    total_loss = 0.0
    logged = []

    for step in range(1, iterations + 1):
        (input_ids, targets), data_iter = next_batch(data_iter, loader)
        input_ids = input_ids.to(device)
        targets = targets.to(device)

        loss = model.get_loss(input_ids, targets)

        optimizer.zero_grad()
        loss.backward()
        if masks is not None:
            apply_masks_to_gradients(model, masks)
        optimizer.step()
        if masks is not None:
            apply_masks(model, masks)

        total_loss += loss.item()

        if log_interval is not None and step % log_interval == 0:
            logged.append({"iteration": step, "train_loss": total_loss / step})

    return total_loss / iterations, logged


@torch.no_grad()
def evaluate_gpt_loss(model, loader, device, max_batches):
    model.eval()
    total_loss = 0.0
    total_batches = 0

    for batch_index, (input_ids, targets) in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        input_ids = input_ids.to(device)
        targets = targets.to(device)
        total_loss += model.get_loss(input_ids, targets).item()
        total_batches += 1

    return total_loss / total_batches


def sample_text(model, prompt, stoi, itos, device, max_new_tokens=200, temperature=1.0):
    model.eval()
    ids = [stoi[char] for char in prompt if char in stoi]
    if not ids:
        ids = [random.randrange(len(stoi))]

    input_ids = torch.tensor(ids, dtype=torch.long, device=device).view(1, -1)

    with torch.no_grad():
        for _ in range(max_new_tokens):
            context = input_ids[:, -model.block_size :]
            logits = model(context)[:, -1, :] / temperature
            probabilities = torch.softmax(logits, dim=-1)
            next_id = torch.multinomial(probabilities, num_samples=1)
            input_ids = torch.cat([input_ids, next_id], dim=1)

    return "".join(itos[int(index)] for index in input_ids[0].detach().cpu())
