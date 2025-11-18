import torch
import torch.nn  as nn

class VGGEncoder(nn.Module):
    def __init__(self, img_channels=1):
        super(VGGEncoder, self).__init__()

        self.features = nn.Sequential(
            # Block 1: giảm kích thước ảnh còn 1/2
            nn.Conv2d(img_channels, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2), 

            # Block 2: giảm kích thước ảnh còn 1/4
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),

            # Block 3: giảm chiều cao đọc giữ chiều ngang
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 1),

            # Block 4: tiếp tục giảm chiều cao
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 1),

            # Block 5: tiếp tục giảm chiều cao
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 1),
        )

    def forward(self, x):
        features = self.features(x)
        return features

# Tạo vecto vị trí giúp Tranformer hiểu thứ tự các đặc trưng đầu vào
class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super(PositionalEncoding, self).__init__()

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2) * (-torch.log(torch.tensor(10000.0)) / d_model)
        )

        # Công thức sin-cos
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)

        pe = pe.unsqueeze(0)   
        self.register_buffer("pe", pe)

    def forward(self, x):
        return x + self.pe[:, : x.size(1), :]

class TransformerDecoder(nn.Module):
    def __init__(self, vocab_size, d_model=512, nhead=8, num_layers=4, dim_feedforward=2048, dropout=0.1):
        super(TransformerDecoder, self).__init__()

        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=d_model, 
            nhead=nhead, 
            dim_feedforward=dim_feedforward, 
            dropout=dropout,
            batch_first=False
        )

        # Ghép nhiều layer thành một decoder hoàn chỉnh
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers) 

        # Chuyển ouput thành xác suất cho từng ký tự
        self.output_fc = nn.Linear(d_model, vocab_size)  

    def forward(self, tgt, memory, tgt_mask=None):
        # Nhúng chuỗi ký tự thành vector
        tgt_emb = self.embedding(tgt)
        tgt_emb = self.pos_encoder(tgt_emb) 

        # Tranformer Decoder
        output = self.decoder(tgt_emb, memory, tgt_mask)

        # Mỗi bước thời gian dự đoán 1 ký tự trong vocab
        output = self.output_fc(output)
        return output
    
# Kết hợp Encoder + Decoder 
class VGGTransformer(nn.Module):
    def __init__(self, vocab_size, d_model=512):
        super(VGGTransformer, self).__init__()

        self.encoder = VGGEncoder()
        self.decoder = TransformerDecoder(vocab_size, d_model=d_model)
        
        # Projection layer để chuyển từ VGG features sang d_model
        self.feature_projection = nn.Linear(2560, d_model)  # 512 channels * 5 height

    def forward(self, images, tgt, tgt_mask=None):
        # Trích xuất đặc trưng từ ảnh
        features = self.encoder(images) 

        # Chuyển đổi feature map thành chuỗi
        b, c, h, w = features.size()
        features = features.permute(0, 3, 1, 2).contiguous().view(b, w, -1)
        
        # Project features to d_model dimension
        features = self.feature_projection(features)
        memory = features.permute(1, 0, 2)

        # Cho vào Tranformer Decoder
        output = self.decoder(tgt, memory, tgt_mask)
        return output
