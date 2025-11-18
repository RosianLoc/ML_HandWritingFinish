import torch
import os

# ============================================
#  🔹 Tạo mask cho Transformer decoder
# ============================================

def generate_square_subsequent_mask(size):
    """
    Tạo mask tam giác để decoder không nhìn thấy tương lai.
    size: chiều dài chuỗi đầu vào.
    """
    mask = torch.triu(torch.ones(size, size), diagonal=1)
    mask = mask.masked_fill(mask == 1, float('-inf'))  # vị trí bị mask sẽ = -inf
    return mask


# ============================================
#  🔹 Bộ mã hóa ký tự (text → số) và ngược lại
# ============================================

class TextTokenizer:
    """
    Chuyển text thành id (numbers) để mô hình train,
    và chuyển kết quả mô hình → text.
    """

    def __init__(self, chars):
        """
        chars: danh sách tất cả ký tự có thể xuất hiện (vocab).
        Ví dụ: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
        """
        self.chars = chars
        self.char2idx = {c: i+4 for i, c in enumerate(chars)}

        # Định nghĩa các token đặc biệt
        self.char2idx["<pad>"] = 0
        self.char2idx["<sos>"] = 1
        self.char2idx["<eos>"] = 2
        self.char2idx["<unk>"] = 3

        # Tạo bảng ngược
        self.idx2char = {v: k for k, v in self.char2idx.items()}

    def encode(self, text):
        """
        Chuyển chuỗi ký tự → danh sách id số.
        """
        ids = [1]  # <sos>
        for ch in text:
            ids.append(self.char2idx.get(ch, 3))  # <unk>
        ids.append(2)  # <eos>
        return ids

    def decode(self, ids):
        """
        Chuyển danh sách id → chuỗi text.
        """
        chars = []
        for i in ids:
            if i == 2:  # gặp <eos> thì dừng
                break
            if i > 3:
                chars.append(self.idx2char[i])
        return "".join(chars)


# ============================================
#  🔹 Tạo optimizer
# ============================================

def get_optimizer(model, lr=1e-4):
    """
    Dùng Adam vì ổn định và phù hợp với Transformer.
    """
    return torch.optim.Adam(model.parameters(), lr=lr)


# ============================================
#  🔹 Lưu và load checkpoint
# ============================================

def save_checkpoint(model, optimizer, epoch, loss, path):
    """
    Lưu trạng thái mô hình để lần sau train tiếp.
    """
    torch.save({
        'epoch': epoch,
        'loss': loss,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict()
    }, path)
    print(f"✔ Saved checkpoint to {path}")


def load_checkpoint(model, optimizer, path):
    """
    Load checkpoint đã lưu để train tiếp hoặc evaluate.
    """
    if os.path.exists(path):
        ckpt = torch.load(path, map_location="cpu")
        model.load_state_dict(ckpt['model_state_dict'])
        optimizer.load_state_dict(ckpt['optimizer_state_dict'])
        print(f"✔ Loaded checkpoint from {path}")
        return ckpt['epoch'], ckpt['loss']
    else:
        print("❌ Checkpoint not found.")
        return 0, None
