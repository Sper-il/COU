"""Đồng bộ số thứ tự ô trong tiêu đề comment của các tệp _nbcells.

Chạy: python notebooks/_sync_cell_numbers.py
"""
import pathlib
import re

CELLS = pathlib.Path(__file__).resolve().parent / "_nbcells"


def main() -> None:
    order = [ln.strip() for ln in (CELLS / "ORDER.txt").read_text(encoding="utf-8").splitlines()
             if ln.strip()]
    for idx, name in enumerate(order, start=1):
        path = CELLS / name
        if path.suffix != ".py":
            continue
        text = path.read_text(encoding="utf-8")
        new = re.sub(r"^# === \d+\. ", f"# === {idx}. ", text, count=1, flags=re.M)
        if new != text:
            path.write_text(new, encoding="utf-8")
            print(f"{name}: tiêu đề -> {idx}")


if __name__ == "__main__":
    main()
