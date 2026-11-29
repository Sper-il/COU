# === 2. Clone repo `Sper-il/COU` ===

import os
import subprocess
import sys

REPO_URL = "https://github.com/Sper-il/COU.git"
WORKDIR = "/content/COU"

if not os.path.isdir(WORKDIR):
    subprocess.run(["git", "clone", "--depth", "1", REPO_URL, WORKDIR], check=True)
else:
    subprocess.run(["git", "-C", WORKDIR, "pull"], check=False)

os.chdir(WORKDIR)

# Notebook trên Colab chạy từ /content nên `import src.*` sẽ không tìm thấy.
# Thêm thư mục gốc repo vào sys.path để các ô sau import được.
if WORKDIR not in sys.path:
    sys.path.insert(0, WORKDIR)

print("thư mục hiện tại:", os.getcwd())
print("sys.path[0]:", sys.path[0])
print(sorted(os.listdir("."))[:20])
