import pandas as pd
import numpy as np
import os
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report

# ================== CẤU HÌNH NHANH (đổi theo cột thực tế) ==================
# 1) Nếu train.csv đã có 1 cột text và 1 cột label → set ở đây:
TEXT_COL = None   # vd: "text" hoặc None nếu bạn muốn hệ thống tự tìm
LABEL_COL = None  # vd: "label" hoặc None nếu bạn muốn hệ thống tự tìm

# 2) Nếu dataset kiểu Kaggle "News Category Dataset" (headline + short_description, category)
#    thì bật cờ này để tự ghép text và lấy label:
AUTO_MERGE_NEWS_KAGGLE = True
# ===========================================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "train_merged.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def guess_columns(df: pd.DataFrame):
    """Đoán cột text và label nếu người dùng chưa chỉ định."""
    # Nếu là dataset news kaggle phổ biến:
    if AUTO_MERGE_NEWS_KAGGLE and set(['headline', 'short_description']).issubset(df.columns):
        text_series = (df['headline'].fillna('') + '. ' + df['short_description'].fillna('')).str.strip()
        label_col = 'category' if 'category' in df.columns else None
        return text_series, label_col

    # Nếu có cột "text":
    if 'text' in df.columns:
        return df['text'].astype(str), 'label' if 'label' in df.columns else None

    # Nếu không có "text", chọn cột string dài nhất làm text
    str_cols = [c for c in df.columns if df[c].dtype == object]
    if str_cols:
        # chọn cột có độ dài trung bình lớn nhất
        lengths = {c: df[c].astype(str).str.len().mean() for c in str_cols}
        text_col_guess = max(lengths, key=lengths.get)
        # đoán label: ưu tiên 'label', 'category', 'topic', còn lại chọn cột có số unique nhỏ (<=50)
        for cand in ['label', 'category', 'topic', 'class']:
            if cand in df.columns and cand != text_col_guess:
                return df[text_col_guess].astype(str), cand
        # fallback: chọn cột có unique nhỏ
        cat_cols = sorted([(c, df[c].nunique()) for c in df.columns if c != text_col_guess],
                          key=lambda x: x[1])
        if cat_cols:
            return df[text_col_guess].astype(str), cat_cols[0][0]

    raise ValueError("Không đoán được cột văn bản/nhãn. Hãy set TEXT_COL và LABEL_COL ở đầu file.")

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    # Chuẩn hóa tên cột
    df.columns = [c.strip() for c in df.columns]

    # Người dùng đã chỉ định:
    if TEXT_COL and LABEL_COL:
        if TEXT_COL not in df.columns or LABEL_COL not in df.columns:
            raise ValueError("Tên cột TEXT_COL/LABEL_COL không tồn tại trong train.csv")
        text = df[TEXT_COL].astype(str)
        label_col = LABEL_COL
    else:
        text, label_col = guess_columns(df)

    if label_col is None or label_col not in df.columns:
        raise ValueError("Không tìm thấy cột nhãn. Hãy set LABEL_COL hoặc để script đoán đúng.")

    # Xử lý thiếu
    text = text.fillna("").astype(str)
    y = df[label_col].astype(str).fillna("")

    # Loại các dòng trống
    mask = text.str.strip().ne("") & y.str.strip().ne("")
    text, y = text[mask], y[mask]

    return text, y

def main():
    print(">> Đọc dữ liệu...")
    X_text, y_raw = load_data()

    print(">> Tách train/test (stratify)...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_text, y_raw, test_size=0.2, random_state=42, stratify=y_raw
    )

    print(">> Mã hóa nhãn (LabelEncoder)...")
    le = LabelEncoder()
    y_train_enc = le.fit_transform(y_train)
    y_test_enc  = le.transform(y_test)

    print(">> Vector hóa TF-IDF...")
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1,2))  # 1-2 gram giúp bắt cụm từ
    Xtr = tfidf.fit_transform(X_train)
    Xte = tfidf.transform(X_test)

    print(">> Huấn luyện MultinomialNB...")
    clf = MultinomialNB()
    clf.fit(Xtr, y_train_enc)

    print(">> Đánh giá...")
    y_pred = clf.predict(Xte)
    print(classification_report(y_test_enc, y_pred, target_names=le.classes_))

    print(">> Lưu mô hình và vectorizer...")
    with open(MODEL_DIR / "news_model.pkl", "wb") as f:
        pickle.dump(clf, f)
    with open(MODEL_DIR / "tfidf_vectorizer.pkl", "wb") as f:
        pickle.dump(tfidf, f)
    with open(MODEL_DIR / "label_encoder.pkl", "wb") as f:
        pickle.dump(le, f)

    print("Xong! Artifacts nằm trong thư mục model/")

if __name__ == "__main__":
    main()
