# === 3. Kiểm tra môi trường (torch / CUDA) ===

import torch

print("torch:", torch.__version__)
print("cuda khả dụng:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("Dung lượng GPU:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 1), "GB")
else:
    print("CẢNH BÁO: không có GPU. Notebook sẽ chạy được nhưng rất lâu.")
