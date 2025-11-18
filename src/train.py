# src/train.py
import argparse
import os
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
import torch.optim as optim
import torch.nn as nn

from src.dataset import OCRDataset, build_vocab_from_labels, ocr_collate_fn
from src.model_vgg_transformer import VGGTransformer
from pathlib import Path

def train_one_epoch(model, dataloader, optimizer, criterion, device, epoch, clip_grad=None):
    model.train()
    running_loss = 0.0
    pbar = tqdm(enumerate(dataloader), total=len(dataloader), desc=f"Epoch {epoch}")
    for i, (images, tgt_input, tgt_output, img_names, raw_texts) in pbar:
        # images: [B, C, H, W], tgt_input: [T_in, B], tgt_output: [T_out, B]
        images = images.to(device)
        tgt_input = tgt_input.to(device)    # long
        tgt_output = tgt_output.to(device)  # long

        optimizer.zero_grad()

        # forward: model.forward(images, tgt_input) -> logits [T, B, V]
        logits = model(images, tgt_input)  # sử dụng teacher forcing

        # chuẩn hoá shape cho loss: CrossEntropyLoss expect (N, C) và (N,)
        T_len, B, V = logits.size()
        logits_flat = logits.view(-1, V)               # [T*B, V]
        target_flat = tgt_output.view(-1)              # [T*B]

        loss = criterion(logits_flat, target_flat)
        loss.backward()

        # optional gradient clipping
        if clip_grad is not None:
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)

        optimizer.step()

        running_loss += loss.item()
        pbar.set_postfix({'loss': running_loss / (i + 1)})

    return running_loss / len(dataloader)


def validate(model, dataloader, criterion, device):
    model.eval()
    running_loss = 0.0
    with torch.no_grad():
        for images, tgt_input, tgt_output, img_names, raw_texts in tqdm(dataloader, desc="Validate"):
            images = images.to(device)
            tgt_input = tgt_input.to(device)
            tgt_output = tgt_output.to(device)

            logits = model(images, tgt_input)
            T_len, B, V = logits.size()
            logits_flat = logits.view(-1, V)
            target_flat = tgt_output.view(-1)
            loss = criterion(logits_flat, target_flat)
            running_loss += loss.item()

    return running_loss / len(dataloader)


def save_checkpoint(model, save_path):
    """
    Lưu state_dict của model
    """
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    torch.save(model.state_dict(), save_path)


def main(args):
    # build vocab từ file labels train (cần có)
    label_files = [args.train_labels]
    if args.val_labels:
        label_files.append(args.val_labels)
    idx2char, char2idx = build_vocab_from_labels(label_files)

    device = torch.device(args.device if torch.cuda.is_available() and args.device.startswith("cuda") else "cpu")
    print("Using device:", device)

    # dataset + dataloader
    train_dataset = OCRDataset(images_dir=args.train_images, labels_path=args.train_labels, transform=None)
    
    def collate_fn(batch):
        return ocr_collate_fn(batch, img_h=args.img_h, max_width=args.max_width, pad_value=char2idx["<PAD>"], char2idx=char2idx)
    
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, collate_fn=collate_fn, num_workers=0)
    
    val_loader = None
    if args.val_images and args.val_labels:
        val_dataset = OCRDataset(images_dir=args.val_images, labels_path=args.val_labels, transform=None)
        val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False, collate_fn=collate_fn, num_workers=0)

    # model
    model = VGGTransformer(vocab_size=len(idx2char))
    model.to(device)

    # loss: CrossEntropy (ignore PAD)
    PAD_ID = char2idx["<PAD>"]
    criterion = nn.CrossEntropyLoss(ignore_index=PAD_ID)

    # optimizer
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    best_val_loss = float('inf')
    for epoch in range(1, args.epochs + 1):
        train_loss = train_one_epoch(model, train_loader, optimizer, criterion, device, epoch, clip_grad=args.clip_grad)
        
        if val_loader:
            val_loss = validate(model, val_loader, criterion, device)
            print(f"Epoch {epoch} -> train_loss: {train_loss:.4f} | val_loss: {val_loss:.4f}")
            
            # lưu model nếu tốt hơn
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_path = os.path.join(args.save_dir, f"best_model_epoch{epoch}.pth")
                save_checkpoint(model, save_path)
                print(f"Saved best model to {save_path}")
        else:
            print(f"Epoch {epoch} -> train_loss: {train_loss:.4f}")
            # lưu model mỗi epoch khi không có validation
            save_path = os.path.join(args.save_dir, f"model_epoch{epoch}.pth")
            save_checkpoint(model, save_path)
            print(f"Saved model to {save_path}")

    # lưu model cuối cùng
    final_path = os.path.join(args.save_dir, "final_model.pth")
    save_checkpoint(model, final_path)
    print(f"Saved final model to {final_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--train_images", required=True)
    parser.add_argument("--train_labels", required=True)
    parser.add_argument("--val_images", required=False)
    parser.add_argument("--val_labels", required=False)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--save_dir", default="checkpoints")
    parser.add_argument("--img_h", type=int, default=32)
    parser.add_argument("--max_width", type=int, default=512)
    parser.add_argument("--clip_grad", type=float, default=1.0)
    args = parser.parse_args()

    Path(args.save_dir).mkdir(parents=True, exist_ok=True)
    main(args)
