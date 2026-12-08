# Phân loại nhóm nghề nghiệp sinh viên

So sánh hai cách xây dựng pipeline phân loại đa lớp (12 nhóm nghề) trên cùng một bộ dữ liệu:

- **Thí nghiệm A:** Pandas + Scikit-learn
- **Thí nghiệm B:** Apache Spark (MLlib)

Hai thí nghiệm dùng chung tập Train/Test (80/20, phân tầng) và Stratified 3-Fold CV để so sánh công bằng về **chất lượng mô hình** và **thời gian thực thi**.

## Dữ liệu

- Bộ dữ liệu: `college_student_career_selection_dataset.csv` (50 cột: `student_id`, 48 đặc trưng, nhãn `recommended_career`)
- Nguồn: **<!-- TODO: dán link Kaggle/nguồn dữ liệu -->**
- Dữ liệu nằm sẵn trong repo (college_student_career_selection_dataset.csv). Nguồn gốc: link nguồn.

## Quy trình

1. Kiểm tra chất lượng dữ liệu và EDA (phân phối nhãn, CGPA, tương quan, chuyên ngành - nghề)
2. Chia Train/Test, tạo Stratified 3-Fold
3. Feature Engineering (`technical_aptitude`, `soft_skill_score`, `interest_gap`)
4. Mã hóa biến phân loại (One-Hot, Ordinal, Binary)
5. Chọn đặc trưng bằng ANOVA F-test (`SelectKBest` / `UnivariateFeatureSelector`)
6. Grid Search + 3-Fold CV cho **Logistic Regression** và **Random Forest**
7. Đánh giá trên Test: Accuracy, Precision/Recall/F1 (macro), ROC-AUC (OvR), ma trận nhầm lẫn, Top 15 đặc trưng
8. So sánh A và B

## Kết quả

<!-- TODO: chạy notebook rồi dán bảng kết quả và 1-2 hình (confusion matrix, top 15 đặc trưng) vào đây -->

| Công nghệ | Mô hình | Accuracy | F1 Macro | ROC-AUC | Thời gian (s) |
|---|---|---|---|---|---|
| Scikit-learn | Logistic Regression | | | | |
| Scikit-learn | Random Forest | | | | |
| Spark MLlib | Logistic Regression | | | | |
| Spark MLlib | Random Forest | | | | |

**Nhận xét:** <!-- TODO: 2-3 câu về mô hình tốt nhất và so sánh thời gian A/B -->

## Cách chạy

Yêu cầu: Python 3.10 - 3.12 và **Java 17+** (bắt buộc cho Spark).

```bash
git clone https://github.com/<ten-ban>/career-classification.git
cd career-classification
python -m venv .venv
.venv\Scripts\activate        # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
jupyter notebook Career_Classification.ipynb
```

Hoặc mở trực tiếp trên Google Colab và upload file CSV khi notebook yêu cầu.

## Công nghệ

Python, Pandas, Scikit-learn, Apache Spark (PySpark), Matplotlib, Seaborn
