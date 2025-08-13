# File: print_model.py
# Script tổng hợp để in kiến trúc model Dust3R (Phiên bản cuối cùng)
import torch
from torchinfo import summary
import os

# ===================================================================
# === CÀI ĐẶT CHÍNH: CHỌN CÁCH TẢI MODEL TẠI ĐÂY ===
#
# Đặt là True để tải model tự động từ Hugging Face Hub (dễ nhất).
# Đặt là False để tải model từ file .pth bạn đã tải về máy.
#
USE_HUGGINGFACE_HUB = True
# ===================================================================


# --- Import các thư viện cần thiết từ project dust3r ---
try:
    # AsymmetricCroCo3DStereo là class chính của model
    # load_model là hàm tiện ích để tải từ file .pth
    from dust3r.model import AsymmetricCroCo3DStereo, load_model
except ImportError as e:
    print(f"Lỗi import: {e}")
    print("Vui lòng đảm bảo bạn đã ở trong môi trường ảo và đã cài đặt dự án:")
    print("pip install -e .")
    exit()

def _get_blank_input_view(device, batch_size=1, h=224, w=224):
    """
    Tạo một dictionary đầu vào giả lập hoàn chỉnh cho model.
    """
    return {
        'img': torch.randn(batch_size, 3, h, w, device=device),
        'true_focal': torch.randn(batch_size, device=device),
        'focal': torch.randn(batch_size, device=device),
        'principal_point': torch.randn(batch_size, 2, device=device),
        # === ĐÂY LÀ DÒNG QUAN TRỌNG NHẤT ĐỂ SỬA LỖI KEYERROR ===
        # Model cần key 'instance', không phải 'instance_map'
        'instance': torch.zeros(batch_size, 1, h, w, dtype=torch.int64, device=device)
    }

def main():
    """
    Hàm chính để tải model và in ra kiến trúc.
    """
    model = None
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Sử dụng thiết bị: {device}")

    if USE_HUGGINGFACE_HUB:
        # --- CÁCH 1: TẢI TỰ ĐỘNG TỪ HUGGING FACE HUB ---
        model_id = "naver/DUSt3R_ViTLarge_BaseDecoder_224_linear"
        print(f"\n--- Chế độ 1: Tải model '{model_id}' từ Hugging Face Hub ---")
        try:
            model = AsymmetricCroCo3DStereo.from_pretrained(model_id)
        except Exception as e:
            print(f"Gặp lỗi khi tải model từ Hugging Face: {e}")
            exit()
    else:
        # --- CÁCH 2: TẢI TỪ FILE .PTH CỤC BỘ ---
        checkpoint_path = "DUST3R_ViTLarge_C_16_224.pth"
        print(f"\n--- Chế độ 2: Tải model từ file cục bộ: {checkpoint_path} ---")
        if not os.path.exists(checkpoint_path):
            print(f"[LỖI] Không tìm thấy file checkpoint '{checkpoint_path}'.")
            print("Vui lòng đặt file vào cùng thư mục với script này (thư mục phase_02).")
            exit()
        try:
            # Sử dụng hàm load_model đã được import đúng từ dust3r.model
            model = load_model(checkpoint_path, device)
        except Exception as e:
            print(f"Gặp lỗi bất ngờ khi tải model: {e}")
            exit()

    if model is None:
        print("Không thể tải model. Chương trình kết thúc.")
        exit()

    model.to(device)
    model.eval()
    print("--- Tải model thành công! ---")

    # --- Tạo dữ liệu đầu vào giả lập ---
    print("\n--- Chuẩn bị dữ liệu đầu vào giả lập ---")
    sample_view1 = _get_blank_input_view(device)
    sample_view2 = _get_blank_input_view(device)
    print("Đã tạo dữ liệu giả lập với đủ các key cần thiết.")

    # --- In kiến trúc với torchinfo ---
    print("\n--- Phân tích chi tiết kiến trúc model ---")
    summary(
        model,
        input_data=[sample_view1, sample_view2],
        col_names=["input_size", "output_size", "num_params", "mult_adds"],
        depth=5,
        device=device
    )


if __name__ == "__main__":
    main()