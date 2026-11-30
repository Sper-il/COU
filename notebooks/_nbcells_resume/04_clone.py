# === 4. Clone repo `Sper-il/COU` ===

import os
import subprocess
import sys

REPO_URL = "https://github.com/Sper-il/COU.git"
# Trên Colab, thư mục làm việc là /content. Khi chạy ngoài Colab (ví dụ kiểm
# thử tại máy), dùng thư mục con của thư mục hiện tại để không ghi đè lên repo.
_IS_COLAB = os.path.isdir("/content") and os.access("/content", os.W_OK)
WORKDIR = "/content/COU" if _IS_COLAB else os.path.join(os.getcwd(), "COU")

if not os.path.isdir(WORKDIR):
    print(f"Đang clone repo vào {WORKDIR} …")
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, WORKDIR], check=True)
else:
    print(f"Thư mục đã tồn tại, cập nhật code mới nhất: {WORKDIR}")
    subprocess.run(["git", "-C", WORKDIR, "pull"], check=False)

os.chdir(WORKDIR)

# Notebook trên Colab chạy từ /content nên `import src.*` sẽ không tìm thấy.
# Thêm thư mục gốc repo vào sys.path để các ô sau import được.
if WORKDIR not in sys.path:
    sys.path.insert(0, WORKDIR)

print("thư mục hiện tại:", os.getcwd())
print("sys.path[0]:", sys.path[0])
print(sorted(os.listdir("."))[:20])
