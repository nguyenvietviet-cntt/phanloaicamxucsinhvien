# ===== Imports =====
import re
import pandas as pd
import seaborn as sns
import plotly.express as px

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from PyQt6.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QTextEdit,
    QPushButton, QTabWidget, QLabel, QComboBox
)
from PyQt6.QtWebEngineWidgets import QWebEngineView
from PyQt6.QtCore import QThread, pyqtSignal

from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure
import sys


# ===== Canvas cho matplotlib =====
class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, width=5, height=4, dpi=100):
        fig = Figure(figsize=(width, height), dpi=dpi)
        self.axes = fig.add_subplot(111)
        super().__init__(fig)


# ===== Worker chạy huấn luyện =====
class Worker(QThread):
    log = pyqtSignal(str)
    plot_data = pyqtSignal(dict)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.models = {}
        self.vectorizer = None
        self._parent = parent  # để lấy comboBox từ MainWindow

    def run(self):
        try:
            self.log.emit("📥 Đang đọc dữ liệu...")

            # 1. Đọc dữ liệu gốc
            data = pd.read_csv("train.csv")

            # 2. Tiền xử lý
            def preprocess_text(text):
                text = str(text).lower()
                text = re.sub(r"[^a-zA-ZÀ-Ỹà-ỹ\s]", " ", text)
                text = re.sub(r"\s+", " ", text).strip()
                return text

            data["clean_text"] = data["sentence"].apply(preprocess_text)

            # 3. Chọn tỷ lệ chia từ giao diện
            ratio_str = self._parent.split_ratio.currentText()
            if ratio_str == "70-15-15":
                train_size, val_size = 0.7, 0.15
            elif ratio_str == "80-10-10":
                train_size, val_size = 0.8, 0.1
            else:  # 60-20-20
                train_size, val_size = 0.6, 0.2
            test_size = 1 - train_size - val_size

            # 4. Chia dữ liệu (có stratify để cân bằng nhãn)
            train, temp = train_test_split(
                data, test_size=(1 - train_size), stratify=data["sentiment"], random_state=42
            )
            relative_val_size = val_size / (val_size + test_size)
            val, test = train_test_split(
                temp, test_size=(1 - relative_val_size), stratify=temp["sentiment"], random_state=42
            )

            # 🔥 Log số mẫu và phân phối nhãn
            def label_dist(df, name):
                counts = df["sentiment"].value_counts(normalize=True).sort_index() * 100
                msg = f"{name}: {len(df)} mẫu\n"
                for lbl, pct in counts.items():
                    msg += f"   - Nhãn {lbl}: {pct:.2f}%\n"
                return msg

            self.log.emit(
                f"📊 Dataset sau khi chia ({ratio_str}):\n"
                f"{label_dist(train,'Train')}\n"
                f"{label_dist(val,'Validation')}\n"
                f"{label_dist(test,'Test')}\n"
            )

            # 5. Vector hóa
            self.vectorizer = TfidfVectorizer(max_features=5000)
            X_train = self.vectorizer.fit_transform(train["clean_text"])
            X_val   = self.vectorizer.transform(val["clean_text"])
            X_test  = self.vectorizer.transform(test["clean_text"])

            y_train = train["sentiment"]
            y_val   = val["sentiment"]
            y_test  = test["sentiment"]

            # 6. Khai báo mô hình
            models = {
                "Logistic Regression": LogisticRegression(max_iter=300),
                "Naive Bayes": MultinomialNB(),
                "SVM (LinearSVC)": LinearSVC(),
                "Random Forest": RandomForestClassifier(n_estimators=200, random_state=42),
                "KNN": KNeighborsClassifier(n_neighbors=5)
            }
            results = {}

            # 7. Huấn luyện
            for name, model in models.items():
                self.log.emit(f"🔄 Huấn luyện: {name}")
                model.fit(X_train, y_train)
                self.models[name] = model

                y_val_pred = model.predict(X_val)
                y_test_pred = model.predict(X_test)

                acc_val = accuracy_score(y_val, y_val_pred)
                acc_test = accuracy_score(y_test, y_test_pred)

                results[name] = {
                    "Validation Accuracy": acc_val,
                    "Test Accuracy": acc_test
                }

                self.log.emit(f"{name} → Val Acc: {acc_val:.4f}, Test Acc: {acc_test:.4f}")
                self.log.emit(classification_report(y_test, y_test_pred))

            # 8. Confusion Matrix Logistic Regression
            y_test_pred = models["Logistic Regression"].predict(X_test)
            cm = confusion_matrix(y_test, y_test_pred)

            # 9. Gửi dữ liệu sơ đồ
            plot_payload = {
                "train_labels": train["sentiment"].tolist(),
                "cm": cm,
                "cm_labels": models["Logistic Regression"].classes_,
                "results": results,
                "models": self.models,
                "vectorizer": self.vectorizer
            }
            self.plot_data.emit(plot_payload)
            self.log.emit("✅ Hoàn thành huấn luyện.")

        except Exception as e:
            self.log.emit(f"❌ Lỗi: {str(e)}")


# ===== Main Window =====
class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Phân loại cảm xúc - PyQt6")

        self.models = {}
        self.vectorizer = None

        self.tabs = QTabWidget()
        self.setCentralWidget(self.tabs)

        # Tab huấn luyện
        self.tab_log = QWidget()
        log_layout = QVBoxLayout()

        self.split_ratio = QComboBox()
        self.split_ratio.addItems(["70-15-15", "80-10-10", "60-20-20"])

        self.log_area = QTextEdit(readOnly=True)
        self.btn_train = QPushButton("🚀 Bắt đầu huấn luyện")
        self.btn_train.clicked.connect(self.start_training)

        log_layout.addWidget(QLabel("Tỷ lệ chia Train-Val-Test:"))
        log_layout.addWidget(self.split_ratio)
        log_layout.addWidget(self.btn_train)
        log_layout.addWidget(QLabel("Log:"))
        log_layout.addWidget(self.log_area)
        self.tab_log.setLayout(log_layout)
        self.tabs.addTab(self.tab_log, "Huấn luyện")

        # Tab trực quan
        self.tab_viz = QWidget()
        viz_layout = QVBoxLayout()
        self.canvas_dist = MplCanvas(self, width=5, height=3)
        self.canvas_cm = MplCanvas(self, width=5, height=3)
        viz_layout.addWidget(QLabel("Phân phối nhãn Training:"))
        viz_layout.addWidget(self.canvas_dist)
        viz_layout.addWidget(QLabel("Confusion Matrix (Logistic Regression):"))
        viz_layout.addWidget(self.canvas_cm)
        self.tab_viz.setLayout(viz_layout)
        self.tabs.addTab(self.tab_viz, "Trực quan")

        # Tab dự đoán
        self.tab_pred = QWidget()
        pred_layout = QVBoxLayout()
        self.input_sentence = QTextEdit()
        self.input_sentence.setPlaceholderText("Nhập câu cần phân loại...")
        self.btn_predict = QPushButton("🔍 Phân loại")
        self.btn_predict.clicked.connect(self.predict_sentence)
        self.result_label = QLabel("Kết quả dự đoán sẽ hiện ở đây.")
        pred_layout.addWidget(QLabel("Nhập câu:"))
        pred_layout.addWidget(self.input_sentence)
        pred_layout.addWidget(self.btn_predict)
        pred_layout.addWidget(self.result_label)
        self.tab_pred.setLayout(pred_layout)
        self.tabs.addTab(self.tab_pred, "Dự đoán")

        # Worker
        self.worker = None

    # ---------- Slots ----------
    def start_training(self):
        self.btn_train.setEnabled(False)
        self.log_area.clear()
        self.worker = Worker(self)
        self.worker.log.connect(self.log_area.append)
        self.worker.plot_data.connect(self.on_plot_data)
        self.worker.finished.connect(lambda: self.btn_train.setEnabled(True))
        self.worker.start()

    def on_plot_data(self, payload):
        # Lưu lại model + vectorizer
        self.models = payload["models"]
        self.vectorizer = payload["vectorizer"]

        # 1. Vẽ phân phối nhãn
        train_labels = pd.Series(payload["train_labels"])
        sns.countplot(x=train_labels, ax=self.canvas_dist.axes, palette="Set2")
        self.canvas_dist.axes.set_title("Phân phối nhãn Training")
        self.canvas_dist.draw()

        # 2. Confusion Matrix
        cm = payload["cm"]
        cm_labels = payload["cm_labels"]
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
                    xticklabels=cm_labels, yticklabels=cm_labels,
                    ax=self.canvas_cm.axes)
        self.canvas_cm.axes.set_title("Confusion Matrix – Logistic Regression (Test)")
        self.canvas_cm.draw()

        # 3. Biểu đồ so-sánh độ chính xác
        results = payload["results"]
        df_res = pd.DataFrame(results).T.reset_index().rename(columns={"index": "Model"})
        fig = px.bar(df_res, x="Model", y=["Validation Accuracy", "Test Accuracy"],
                     barmode="group", title="So sánh độ chính xác")
        html = fig.to_html(include_plotlyjs="cdn")
        view = QWebEngineView()
        view.setHtml(html)
        self.tabs.addTab(view, "So sánh Accuracy")

    def predict_sentence(self):
        if not self.models or not self.vectorizer:
            self.result_label.setText("❗ Chưa có mô hình. Vui lòng huấn luyện trước.")
            return
        text = self.input_sentence.toPlainText().strip()
        if not text:
            self.result_label.setText("⚠️  Vui lòng nhập câu.")
            return
        # Tiền xử lý giống Worker
        text = re.sub(r"[^a-zA-ZÀ-Ỹà-ỹ\s]", " ", text.lower())
        text = re.sub(r"\s+", " ", text).strip()
        X = self.vectorizer.transform([text])
        model = self.models["Logistic Regression"]  # hoặc cho phép chọn model
        pred = model.predict(X)[0]
        self.result_label.setText(f"🔍 Kết quả: <b>{pred}</b>")


# ===== Run =====
if __name__ == "__main__":
    app = QApplication(sys.argv)
    win = MainWindow()
    win.resize(900, 700)
    win.show()
    sys.exit(app.exec())
