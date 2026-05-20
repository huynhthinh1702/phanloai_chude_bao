import pandas as pd
import numpy as np
import pickle
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, LabelBinarizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LinearRegression
from sklearn.multioutput import RegressorChain as OneVsRestRegressor
from sklearn.metrics import classification_report

# ================== CẤU HÌNH NHANH (đổi theo cột thực tế) ==================
TEXT_COL = None
LABEL_COL = None
AUTO_MERGE_NEWS_KAGGLE = True
# ===========================================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "train_merged.csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)

def guess_columns(df: pd.DataFrame):
    if AUTO_MERGE_NEWS_KAGGLE and set(['headline', 'short_description']).issubset(df.columns):
        text_series = (df['headline'].fillna('') + '. ' + df['short_description'].fillna('')).str.strip()
        label_col = 'category' if 'category' in df.columns else None
        return text_series, label_col
    if 'text' in df.columns:
        return df['text'].astype(str), 'label' if 'label' in df.columns else None
    str_cols = [c for c in df.columns if df[c].dtype == object]
    if str_cols:
        lengths = {c: df[c].astype(str).str.len().mean() for c in str_cols}
        text_col_guess = max(lengths, key=lengths.get)
        for cand in ['label', 'category', 'topic', 'class']:
            if cand in df.columns and cand != text_col_guess:
                return df[text_col_guess].astype(str), cand
        cat_cols = sorted([(c, df[c].nunique()) for c in df.columns if c != text_col_guess],
                          key=lambda x: x[1])
        if cat_cols:
            return df[text_col_guess].astype(str), cat_cols[0][0]
    raise ValueError("Không đoán được cột văn bản/nhãn. Hãy set TEXT_COL và LABEL_COL ở đầu file.")

def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Không tìm thấy {DATA_PATH}")
    df = pd.read_csv(DATA_PATH)
    df.columns = [c.strip() for c in df.columns]

    if TEXT_COL and LABEL_COL:
        if TEXT_COL not in df.columns or LABEL_COL not in df.columns:
            raise ValueError("Tên cột TEXT_COL/LABEL_COL không tồn tại trong train.csv")
        text = df[TEXT_COL].astype(str)
        label_col = LABEL_COL
    else:
        text, label_col = guess_columns(df)

    if label_col is None or label_col not in df.columns:
        raise ValueError("Không tìm thấy cột nhãn. Hãy set LABEL_COL hoặc để script đoán đúng.")

    text = text.fillna("").astype(str)
    y = df[label_col].astype(str).fillna("")

    mask = text.str.strip().ne("") & y.str.strip().ne("")
    text, y = text[mask], y[mask]
    return text, y

# Wrapper để app.py gọi predict() ra chỉ số lớp (ID)
class OVRArgmaxWrapper:
    def __init__(self, ovr):
        self.ovr = ovr
    def predict(self, X):
        scores = self.ovr.predict(X)
        if scores.ndim == 1:  # phòng khi chỉ có 1 cột (trường hợp hiếm)
            scores = np.vstack([1 - scores, scores]).T
        return np.argmax(scores, axis=1)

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
    tfidf = TfidfVectorizer(max_features=20000, ngram_range=(1,2))
    Xtr = tfidf.fit_transform(X_train)
    Xte = tfidf.transform(X_test)

    print(">> Huấn luyện Linear Regression (One-vs-Rest)...")
    lb = LabelBinarizer()
    Ytr = lb.fit_transform(y_train_enc)  # (n_samples, n_classes)
    if Ytr.ndim == 1:                     # nếu chỉ 1 cột → ép thành 2 cột cho an toàn
        Ytr = np.vstack([1 - Ytr, Ytr]).T

    ovr = OneVsRestRegressor(LinearRegression())
    ovr.fit(Xtr, Ytr)

    # dùng wrapper để dự đoán ra ID lớp
    clf = OVRArgmaxWrapper(ovr)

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
