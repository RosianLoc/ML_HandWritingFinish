# src/evaluate.py
import argparse
import torch
from tqdm import tqdm
import os
from src.dataset import OCRDataset, build_vocab_from_labels, decode_seq, ocr_collate_fn
from src.model_vgg_transformer import VGGTransformerOCR
from torch.utils.data import DataLoader
import numpy as np

# để tính CER/WER ta dùng jiwer (nếu cài): pip install jiwer
try:
    from jiwer import wer, compute_measures
except Exception:
    wer = None

def greedy_decode(model, images, idx2char, char2idx, device, max_len=100):
    """
    Giải mã greedy theo từng bước:
    - bắt đầu với SOS
    - lặp: cho decoder chuỗi hiện có, lấy token có xác suất cao nhất, dừng khi gặp EOS hoặc đạt max_len
    Trả về list các chuỗi ký tự (decoded)
    """
    model.eval()
    B = images.size(0)
    # mã id
    SOS = char2idx["<SOS>"]
    EOS = char2idx["<EOS>"]
    PAD = char2idx["<PAD>"]

    # encoder memory
    with torch.no_grad():
        images = images.to(device)
        features = model.encoder(images)  # [B, C, H', W']
        b, c, h, w = features.size()
        memory = features.permute(0, 3, 1, 2).contiguous().view(b, w, -1)  # [B, W, d]
        memory = memory.permute(1, 0, 2)  # [src_len, B, d]

        # khởi tạo tgt_seq với SOS
        decoded = [[SOS] for _ in range(B)]

        finished = [False] * B
        results = [''] * B

        for step in range(max_len):
            # build tgt tensor current: [tgt_len, B]
            tgt = torch.full((len(decoded[0]), B), fill_value=PAD, dtype=torch.long, device=device)
            # lưu từng cột
            for i in range(B):
                seq = torch.tensor(decoded[i], dtype=torch.long, device=device)
                tgt[:len(seq), i] = seq

            # gọi decoder: output logits [tgt_len, B, vocab]
            out_logits = model.decoder(tgt, memory)  # gọi trực tiếp vào decoder để tránh forward đầy đủ
            # lấy logits ở last time step
            last_logits = out_logits[-1, :, :]  # [B, vocab]
            probs = torch.softmax(last_logits, dim=-1)
            preds = torch.argmax(probs, dim=-1).cpu().numpy().tolist()  # [B]

            # append pred cho từng sample
            for i, p in enumerate(preds):
                if not finished[i]:
                    decoded[i].append(int(p))
                    if int(p) == EOS:
                        finished[i] = True

            if all(finished):
                break

        # chuyển id -> chuỗi text
        for i in range(B):
            # loại bỏ SOS và EOS
            seq = decoded[i]
            # drop SOS at front
            if len(seq) > 0 and seq[0] == SOS:
                seq = seq[1:]
            # truncate at EOS if present
            if EOS in seq:
                seq = seq[:seq.index(EOS)]
            results[i] = decode_seq(seq, idx2char, remove_special=True)

    return results


def evaluate(weights_path, data_dir, labels_path, batch_size=16, device='cpu', max_len=200):
    """
    Hàm đánh giá: load model, dataset test, chạy decode greedy và tính accuracy/CER/WER
    """
    # build vocab từ labels (ở đây đơn giản dùng file labels_path)
    idx2char, char2idx = build_vocab_from_labels([labels_path])

    # tạo model và load weights
    model = VGGTransformerOCR(vocab_size=len(idx2char))
    model.to(device)
    state = torch.load(weights_path, map_location=device)
    model.load_state_dict(state)
    model.eval()

    # dataset + dataloader
    dataset = OCRDataset(images_dir=data_dir, labels_path=labels_path, transform=None)
    collate = lambda batch: ocr_collate_fn(batch, char2idx=char2idx)
    loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate, shuffle=False)

    total = 0
    correct_full = 0
    all_trues = []
    all_preds = []

    for images, tgt_input, tgt_output, img_names, raw_texts in tqdm(loader, desc="Eval"):
        # decode bằng greedy
        preds = greedy_decode(model, images, idx2char, char2idx, device, max_len=max_len)
        # raw_texts là ground truth
        for gt, pred in zip(raw_texts, preds):
            total += 1
            all_trues.append(gt)
            all_preds.append(pred)
            if gt.strip() == pred.strip():
                correct_full += 1

    acc = correct_full / total if total > 0 else 0.0

    # tính CER (character error rate) thủ công: Levenshtein / tổng ký tự
    def cer(truths, preds):
        import editdistance  # pip install editdistance
        tot_err = 0
        tot_chars = 0
        for t, p in zip(truths, preds):
            tot_err += editdistance.eval(t, p)
            tot_chars += max(1, len(t))
        return tot_err / tot_chars

    try:
        cer_score = cer(all_trues, all_preds)
    except Exception:
        cer_score = None

    # tính WER nếu có jiwer
    wer_score = None
    if wer is not None:
        wer_score = wer(all_trues, all_preds)

    # in kết quả chính
    print(f"Total samples: {total}")
    print(f"Exact match accuracy: {acc*100:.2f}%")
    if cer_score is not None:
        print(f"CER: {cer_score:.4f}")
    if wer_score is not None:
        print(f"WER: {wer_score:.4f}")

    # trả về kết quả thô
    return {"total": total, "accuracy": acc, "cer": cer_score, "wer": wer_score, "preds": all_preds, "gts": all_trues}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True, help="đường dẫn model .pth")
    parser.add_argument("--data_dir", required=True, help="thư mục ảnh test")
    parser.add_argument("--labels", required=True, help="file labels.txt cho test")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    evaluate(args.weights, args.data_dir, args.labels, batch_size=args.batch, device=args.device)
