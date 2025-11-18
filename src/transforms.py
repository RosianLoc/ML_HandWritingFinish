import torchvision.transforms as T
from PIL import Image

# ============================================
#  🔹 Hàm tạo transform cho ảnh OCR
# ============================================

def get_train_transform(img_height=32, img_width=128):
    """
    Tạo transform dùng cho giai đoạn training.
    Bao gồm: resize, augmentation nhẹ, chuyển tensor và normalize.
    """
    return T.Compose([

        # --- Resize ảnh về kích thước chuẩn ---
        # Mô hình OCR cần ảnh có chiều cao cố định (thường là 32 px)
        T.Resize((img_height, img_width)),

        # --- Augmentation rất nhẹ ---
        # Tránh làm ảnh bị méo chữ quá mức.
        T.RandomRotation(degrees=1),    # xoay nhẹ để mô hình robust hơn
        T.ColorJitter(brightness=0.2, contrast=0.2),  # thay đổi sáng, tương phản

        # --- Chuyển về dạng tensor ---
        # Từ ảnh PIL → tensor [0,1]
        T.ToTensor(),

        # --- Chuẩn hóa ảnh ---
        # Giúp mô hình học ổn định hơn.
        T.Normalize(mean=[0.5], std=[0.5]),
    ])


def get_val_transform(img_height=32, img_width=128):
    """
    Transform dùng cho validation / test.
    Không augmentation.
    """
    return T.Compose([
        T.Resize((img_height, img_width)),
        T.ToTensor(),
        T.Normalize(mean=[0.5], std=[0.5]),
    ])


# ============================================
#  🔹 Hàm load ảnh và áp dụng transform
# ============================================

def load_image(path, transform=None):
    """
    Đọc ảnh từ đường dẫn, chuyển grayscale (vì OCR không cần RGB),
    rồi áp dụng transform (nếu có).
    """
    img = Image.open(path).convert('L')  # convert sang ảnh xám → giảm chiều dữ liệu

    if transform:
        img = transform(img)

    return img
