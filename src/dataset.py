# src/dataset.py
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as T

# -----------------------------
# Các token đặc biệt cho vocab
# -----------------------------
PAD_TOKEN = "<PAD>"
SOS_TOKEN = "<SOS>"
EOS_TOKEN = "<EOS>"

class OCRDataset(Dataset):
    """
    Dataset OCR đơn giản: đọc labels.txt chứa dòng: <image_name> <text>
    Trả về: (PIL.Image, raw_text)
    """
    def __init__(self, images_dir, labels_path, transform=None):
        """
        images_dir: thư mục chứa ảnh
        labels_path: đường dẫn tới file labels.txt
        transform: torchvision transform áp dụng cho ảnh (chưa resize/pad theo batch)
        """
        super().__init__()
        self.images_dir = images_dir
        self.transform = transform

        # đọc file label, bỏ dòng rỗng, tách lần đầu bởi whitespace
        self.samples = []
        with open(labels_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                # tách theo khoảng trắng đầu tiên: tênfile <space> text
                parts = line.split(' ', 1)
                if len(parts) != 2:
                    continue
                img_name, text = parts
                self.samples.append((img_name, text))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_name, text = self.samples[idx]
        img_path = os.path.join(self.images_dir, img_name)

        # mở ảnh, ép sang grayscale
        img = Image.open(img_path).convert('L')  # 'L' = 8-bit grayscale

        if self.transform is not None:
            img = self.transform(img)  # transform trả về tensor HxW hoặc CxHxW tuỳ bạn

        return img, text, img_name


# -----------------------------
# Hàm build vocabulary (character-level)
# -----------------------------
def build_vocab_from_labels(labels_files, min_count=1):
    """
    labels_files: list các đường dẫn tới file labels.txt
    Tạo bảng ký tự xuất hiện trong tất cả labels, cộng thêm PAD, SOS, EOS.
    Trả về:
      idx2char: list, index -> char
      char2idx: dict, char -> index
    """
    from collections import Counter
    counter = Counter()
    for path in labels_files:
        with open(path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line: continue
                parts = line.split(' ', 1)
                if len(parts) != 2: continue
                _, text = parts
                # tách theo ký tự (character-level)
                for ch in text:
                    counter[ch] += 1

    # chỉ giữ ký tự có count >= min_count
    chars = [ch for ch, c in counter.items() if c >= min_count]
    chars = sorted(chars)  # sắp xếp để có thứ tự cố định

    # thêm token đặc biệt ở đầu: PAD, SOS, EOS
    idx2char = [PAD_TOKEN, SOS_TOKEN, EOS_TOKEN] + chars
    char2idx = {ch: i for i, ch in enumerate(idx2char)}
    return idx2char, char2idx


# -----------------------------
# Hàm encode / decode chuỗi ký tự
# -----------------------------
def encode_text(text, char2idx):
    """
    Chuyển text -> list các id kèm SOS/EOS
    Ví dụ: "xin" -> [SOS, 'x','i','n', EOS]
    """
    seq = [char2idx[SOS_TOKEN]]
    for ch in text:
        # nếu ký tự không có trong dict, có thể bỏ hoặc dùng một token <UNK> (ở đây bỏ)
        if ch in char2idx:
            seq.append(char2idx[ch])
    seq.append(char2idx[EOS_TOKEN])
    return seq

def decode_seq(seq, idx2char, remove_special=True):
    """
    Chuyển list id -> string (bỏ PAD, SOS, EOS nếu remove_special=True)
    """
    chars = []
    for i in seq:
        ch = idx2char[i]
        if remove_special and ch in (PAD_TOKEN, SOS_TOKEN, EOS_TOKEN):
            continue
        chars.append(ch)
    return ''.join(chars)


# -----------------------------
# Collate function cho DataLoader
# -----------------------------
def ocr_collate_fn(batch, img_h=32, max_width=512, pad_value=0, char2idx=None):
    """
    batch: list của (img_tensor, text, img_name)
    - img_tensor: nếu transform trả về tensor CxHxW (C=1), có thể có width khác nhau.
    Mục tiêu:
      - chuẩn hóa chiều cao = img_h (nếu chưa), giữ tỉ lệ width
      - pad width trong batch về max_width_in_batch (và tối đa max_width)
      - encode text -> tensor ids, pad targets về cùng length
    Trả về:
      images: Tensor [B, 1, H, W_batch]
      tgt_input: LongTensor [T, B] (input cho decoder, đã include SOS, no EOS at end?)
      tgt_output: LongTensor [T, B] (target để tính loss, thường là sequence shifted)
      img_names: list tên ảnh
      raw_texts: list raw texts
    """
    # tách batch thành các list
    imgs, texts, img_names = zip(*batch)

    # nếu imgs là PIL, lỗi — ở đây giả định transform đã chuyển sang tensor CxHxW
    # kiểm tra và convert nếu cần:
    img_tensors = []
    for img in imgs:
        if not torch.is_tensor(img):
            # nếu là PIL.Image, resize theo chiều cao và convert to tensor
            w, h = img.size
            new_h = img_h
            new_w = max(1, int(w * (new_h / h)))
            img = img.resize((new_w, new_h), Image.BILINEAR)
            tensor = T.ToTensor()(img)  # [C, H, W], values [0,1]
        else:
            tensor = img  # assume CxHxW
            # nếu chiều cao khác img_h, resize via interpolation
            _, h, w = tensor.shape
            if h != img_h:
                tensor = T.functional.resize(tensor, [img_h, int(w * (img_h / h))])
        img_tensors.append(tensor)

    # tìm width lớn nhất trong batch, giới hạn bởi max_width
    widths = [t.shape[2] for t in img_tensors]
    max_w = min(max(widths), max_width)

    # pad mỗi ảnh về width = max_w
    padded_imgs = []
    for t in img_tensors:
        c, h, w = t.shape
        if w < max_w:
            pad = torch.zeros(c, h, max_w - w)
            # ghép 0 padding ở phải (đặt ảnh ở trái)
            t = torch.cat([t, pad], dim=2)
        elif w > max_w:
            # nếu rộng quá max_w -> crop phải
            t = t[:, :, :max_w]
        padded_imgs.append(t)

    images = torch.stack(padded_imgs, dim=0)  # [B, C, H, W]

    # ----------------
    # Encode text -> id sequence (with SOS and EOS)
    # ----------------
    assert char2idx is not None, "char2idx must be provided to collate function"

    seqs = [encode_text(t, char2idx) for t in texts]
    lengths = [len(s) for s in seqs]
    max_len = max(lengths)

    # tạo tensor target có kích thước [max_len, B] (seq len first - phù hợp với transformer implementation)
    B = len(seqs)
    tgt_tensor = torch.full((max_len, B), fill_value=pad_value, dtype=torch.long)  # pad with PAD id (0)
    for i, s in enumerate(seqs):
        tgt_tensor[:len(s), i] = torch.tensor(s, dtype=torch.long)

    # tgt_input cho decoder (loại bỏ EOS ở cuối khi làm input),
    # tgt_output là target thực sự (bắt đầu từ char thứ 1 tới EOS) -> shift
    # method: tgt_input = tgt_tensor[:-1], tgt_output = tgt_tensor[1:]
    tgt_input = tgt_tensor[:-1, :]   # [T_in, B]
    tgt_output = tgt_tensor[1:, :]   # [T_out, B]

    return images, tgt_input, tgt_output, img_names, texts
