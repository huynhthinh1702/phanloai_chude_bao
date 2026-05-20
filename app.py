import tkinter as tk
from tkinter import messagebox
import pickle
from pathlib import Path
import numpy as np

# ===== Wrapper cho model OVR =====
class OVRArgmaxWrapper:
    def __init__(self, ovr):
        self.ovr = ovr
    def predict(self, X):
        scores = self.ovr.predict(X)
        if scores.ndim == 1:
            scores = np.vstack([1 - scores, scores]).T
        return np.argmax(scores, axis=1)

# ===== Load model =====
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "model"

model = pickle.load(open(MODEL_DIR / "news_model.pkl", "rb"))
tfidf = pickle.load(open(MODEL_DIR / "tfidf_vectorizer.pkl", "rb"))
label_encoder = pickle.load(open(MODEL_DIR / "label_encoder.pkl", "rb"))

# ====== Hàm dự đoán ======
def predict_category():
    text = txt_input.get("1.0", tk.END).strip()
    if not text:
        messagebox.showwarning("Thiếu dữ liệu", "Vui lòng nhập đoạn tin tức.")
        return
    X = tfidf.transform([text])
    pred_id = model.predict(X)[0]
    pred_label = label_encoder.inverse_transform([pred_id])[0]
    lbl_result.config(text=f"{pred_label}")

def clear_all():
    txt_input.delete("1.0", tk.END)
    lbl_result.config(text="")

# ================== GIAO DIỆN THEO HÌNH 2 ==================
root = tk.Tk()
root.title("CHƯƠNG TRÌNH PHÂN LOẠI CHỦ ĐỀ TIN TỨC")
root.geometry("1000x650")
root.configure(bg="#e7ddaf")  # màu vàng nhạt nền tổng

# ===== Header =====
header = tk.Label(root, text="CHƯƠNG TRÌNH PHÂN LOẠI CHỦ ĐỀ TIN TỨC", bg="#add6ff", font=("Arial", 22, "bold"), pady=10)
header.pack(fill="x")

# ===== Khung lớn =====
main_frame = tk.Frame(root, bg="#e7ddaf", padx=10, pady=10)
main_frame.pack(fill="both", expand=True)

# ===== Khung nhập tin tức =====
frame_input = tk.Frame(main_frame, bg="#e7ddaf")
frame_input.pack(fill="both", expand=True)

txt_input = tk.Text(frame_input, height=15, width=120, font=("Arial", 12),bd=2,  relief="solid")
txt_input.pack(fill="both", expand=True, pady=10)

# ===== Khu vực nút + kết quả =====
bottom_frame = tk.Frame(main_frame, bg="#e7ddaf")
bottom_frame.pack(fill="x", pady=10)

# --- Cột bên trái: 2 nút ---
left_btns = tk.Frame(bottom_frame, bg="#e7ddaf")
left_btns.pack(side="left", padx=20)

btn_predict = tk.Button(left_btns, text="Nhận dạng", font=("Arial", 14), width=12, command=predict_category, relief="solid", bd=2)
btn_predict.pack(pady=10)

btn_clear = tk.Button(left_btns, text="Xóa", font=("Arial", 14), width=12, command=clear_all, relief="solid", bd=2) 
btn_clear.pack(pady=10)

# --- Cột bên phải: KẾT QUẢ ---
right_result = tk.Frame(bottom_frame, bg="#e7ddaf")
right_result.pack(side="left", padx=120)

tk.Label(right_result, text="KẾT QUẢ:", font=("Arial", 14, "bold"), bg="#e7ddaf").pack(anchor="w")

lbl_result = tk.Label(right_result, text="", bg="white", width=50, height=4, font=("Arial", 14), relief="solid", bd=2)
lbl_result.pack()

root.mainloop()
