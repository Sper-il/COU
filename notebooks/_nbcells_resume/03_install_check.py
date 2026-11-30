# === 3. Kiểm tra torch / GPU ===

import torch

print("torch:", torch.__version__)
print("cuda khả dụng:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("CẢNH BÁO: không có GPU. Notebook sẽ chạy được nhưng rất lâu.")
