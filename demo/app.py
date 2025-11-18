import torch
import argparse
import sys
import os
sys.path.append('.')

from PIL import Image
import torchvision.transforms as transforms
from src.model_vgg_transformer import VGGTransformer
from src.dataset import build_vocab_from_labels

# ============================================
#  🔹 HÀM DỰ ĐOÁN CHUỖI TỪ ẢNH
# ============================================

def predict(model, char2idx, idx2char, img, device="cpu", max_len=50):
    """
    Dự đoán chuỗi ký tự từ ảnh (inference không cần teacher forcing).
    """
    model.eval()
    img = img.unsqueeze(0).to(device)  # [1,1,H,W]
    print(f"Image shape: {img.shape}")

    with torch.no_grad():
        # Encoder trích đặc trưng ảnh
        features = model.encoder(img)
        print(f"Features shape: {features.shape}")
        
        # Chuyển feature map thành chuỗi
        b, c, h, w = features.size()
        features = features.permute(0, 3, 1, 2).contiguous().view(b, w, -1)
        features = model.feature_projection(features)
        memory = features.permute(1, 0, 2)
        print(f"Memory shape: {memory.shape}")

        # Bắt đầu chuỗi với <SOS>
        tgt = torch.tensor([[char2idx["<SOS>"]]], device=device)
        result = []
        print(f"Starting with SOS token: {char2idx['<SOS>']}")

        # Autoregressive decoding từng ký tự
        for i in range(max_len):
            out = model.decoder(tgt, memory)
            next_token = out[-1].argmax(dim=-1).item()
            char = idx2char[next_token] if next_token < len(idx2char) else 'UNK'
            print(f"Step {i}: predicted token {next_token} -> '{char}'")

            if next_token == char2idx["<EOS>"]:
                print("Found EOS, stopping")
                break
                
            if next_token != char2idx["<PAD>"]:
                result.append(idx2char[next_token])

            tgt = torch.cat([tgt, torch.tensor([[next_token]], device=device)], dim=0)

    print(f"Final result: {result}")
    return ''.join(result)


# ============================================
#  🔹 CHẠY DEMO
# ============================================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image", required=True, help="Đường dẫn ảnh cần nhận diện")
    parser.add_argument("--checkpoint", default="checkpoints/final_model.pth", help="Model .pth đã train")
    args = parser.parse_args()

    # Load vocab từ labels file
    idx2char, char2idx = build_vocab_from_labels(["data/train/labels.txt"])
    print(f"Vocab size: {len(idx2char)}")
    print(f"Special tokens: SOS={char2idx.get('<SOS>', 'None')}, EOS={char2idx.get('<EOS>', 'None')}, PAD={char2idx.get('<PAD>', 'None')}")
    print(f"Sample chars: {list(char2idx.keys())[:10]}")

    # Tạo model
    model = VGGTransformer(vocab_size=len(idx2char))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    # Load trọng số đã train
    if os.path.exists(args.checkpoint):
        model.load_state_dict(torch.load(args.checkpoint, map_location=device, weights_only=True))
        print("✔ Loaded checkpoint")
    else:
        print(f"Checkpoint not found: {args.checkpoint}")
        return

    # Load và preprocess ảnh
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((32, 128)),
        transforms.ToTensor(),
    ])
    
    img = Image.open(args.image)
    img = transform(img)
    
    # Dự đoán
    print("\nStarting prediction...")
    result = predict(model, char2idx, idx2char, img, device=device)
    print("\n===== KẾT QUẢ NHẬN DIỆN =====")
    print(f"'{result}'")
    print("=============================\n")


if __name__ == "__main__":
    main()
