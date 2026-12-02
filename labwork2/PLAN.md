# Plan hoàn thiện Labwork 2 — Clustering

Đề bài: [TD-Clustering.md](TD-Clustering.md) · Notebook: [hoang_spotify/spotify_data_analysis.ipynb](hoang_spotify/spotify_data_analysis.ipynb)

> Làm nhóm 2 người → phần của mình chỉ dùng **1 dataset (Spotify)** cho Phần 1.
> Phần 2 vẫn cần **1 dataset có > 100 features** (cột), vì Spotify chỉ có 9 feature số.

## Quy tắc: chữ trong markdown phải khớp output

- Mọi con số viết trong markdown (số dòng, khoảng giá trị, k, metric…) phải **copy từ output của cell ngay phía trên**, không ghi theo trí nhớ.
- Cell code in ra rõ ràng các số sẽ được trích dẫn (dùng `print` / bảng `DataFrame`), cố định `random_state=42` ở mọi chỗ có ngẫu nhiên.
- Trước khi nộp: **Restart & Run All**, rồi rà lại từng con số trong markdown với output.

### Đã kiểm tra và sửa (02/12/2026)

| Chỗ trong markdown | Trước | Thực tế từ dữ liệu → đã sửa |
| :--- | :--- | :--- |
| Experimental Setup | `KMeans(n_clusters=5)` | `n_clusters=7` (khớp code và bảng tham số) |
| Khoảng `tempo` | ~40–220 BPM | 30.2–243.4 → ~30–243 BPM |
| Khoảng `loudness` | ~ -40 to 0 dB | -23.1 đến +4.5 → ~ -23 to +4.5 dB |
| Tiêu đề | Clustering with K-mean | Clustering with K-means |
| Kích thước dữ liệu | 85,905 × 20 | ✔ khớp output cell 1 |
| Làm sạch (NaN, trùng `track_id`, `tempo==0`, `duration<10s`) | | ✔ dữ liệu đã đúng: 0 / 0 / 0 / 0 |

### Kết quả chạy để kiểm tra k (StandardScaler, `n_init=10`, `random_state=42`, Silhouette trên mẫu 10.000 điểm)

| k | Inertia | Giảm so với k−1 | Silhouette | Davies–Bouldin ↓ | Calinski–Harabasz |
|---|---|---|---|---|---|
| 2 | 616,395 | – | 0.238 | 1.707 | 21,845 |
| 3 | 546,600 | 11.3% | 0.165 | 1.914 | 17,802 |
| 4 | 493,346 | 9.7% | 0.173 | 1.704 | 16,239 |
| 5 | 452,119 | 8.4% | 0.171 | 1.601 | 15,248 |
| 6 | 412,603 | 8.7% | 0.184 | 1.433 | 15,012 |
| **7** | **378,967** | 8.2% | **0.189** | **1.420** | 14,891 |
| 8 | 358,082 | 5.5% | 0.170 | 1.436 | 14,224 |
| 9 | 339,972 | 5.1% | 0.176 | 1.424 | 13,681 |
| 10 | 324,594 | 4.5% | 0.166 | 1.460 | 13,189 |

→ k=7 có cơ sở: sau k=7 mức giảm inertia rơi từ ~8% xuống ~5%, DB thấp nhất, Silhouette cao nhất trong k≥3.
k=2 có Silhouette cao nhất nhưng quá thô (chỉ tách acoustic / không acoustic), nên nêu và giải thích trong bài.
**Bảng này phải được sinh lại bằng cell code trong notebook**, không dán tay.

## Phần 1 — K-means (Spotify)

| Yêu cầu | Trạng thái | Việc cần làm |
| :--- | :--- | :--- |
| 1.1 Protocol | ✔ đã sửa lệch | Giữ nguyên, rà lại sau khi chạy lại |
| 1.2 Centroid initialization | ✗ | Markdown giải thích `k-means++` vs `random` và vai trò `n_init`. Thí nghiệm: `init='random', n_init=1` với 10 seed vs `k-means++` (k=7) → bảng/boxplot inertia + silhouette |
| 1.3 Nhiều k + chọn k | ½ (mới có Elbow) | Thêm cell tính bảng metric ở trên + vẽ 4 đường (Inertia, Silhouette, DB, CH); markdown lập luận chọn k=7 |
| 1.4 Đánh giá | ✗ | Bảng metric cho k=7; giữ PCA 2D + cluster profile; markdown diễn giải từng cụm dựa trên **số Z-score in ra** (in `mean_profile.round(2)`) |
| Dọn dẹp | | Xóa cell rỗng cuối; đặt tiêu đề theo 1.1–1.4 |

## Phần 2 — Subspace clustering & Dimensionality reduction

**Dataset đã chọn: BASEHOCK** ([scikit-feature](https://jundongl.github.io/scikit-feature/datasets.html), trích từ 20 Newsgroups: chủ đề *baseball* vs *hockey*).
File: `hoang_spotify/data/BASEHOCK.mat`, đọc bằng `scipy.io.loadmat`.

Đã kiểm tra file:

| Thuộc tính | Giá trị |
| :--- | :--- |
| Biến | `X` (1993 × 4862, `uint8`), `Y` (1993 × 1) |
| Ý nghĩa `X` | Số lần xuất hiện của từ (bag-of-words), giá trị 0 đến 50+ (51 giá trị khác nhau). Chữ "binary" trên web chỉ nói bài toán có 2 lớp |
| Độ thưa | 1.39% ô khác 0; mỗi văn bản có 4 đến 1275 từ khác nhau (trung vị 55) |
| Nhãn | 1: 994, 2: 999 (cân bằng) |
| Chất lượng | Không có văn bản rỗng, không có cột toàn 0; có 3 dòng trùng |

Lưu ý khi làm với dữ liệu text thưa:
- Tiền xử lý: **TF-IDF + chuẩn hóa L2** (`TfidfTransformer`). Không dùng StandardScaler vì nó phá tính thưa. Sau L2, khoảng cách Euclid trong K-means tương đương cosine.
- Giảm chiều: dùng **SVD (`TruncatedSVD`, tức LSA)** thay cho PCA, vì SVD làm việc trực tiếp với ma trận thưa (đề cho phép "PCA or SVD").
- k = 2 (bằng số lớp); báo cáo thêm ARI và NMI so với nhãn thật.

### Đối chiếu yêu cầu đề (đã chạy thử 02/12/2026, sau khi bỏ trùng còn 1990 văn bản)

| Yêu cầu | BASEHOCK đáp ứng? | Bằng chứng từ lần chạy thử |
| :--- | :--- | :--- |
| 2.1 Public, > 100 features | ✔ | 4862 features, tải công khai |
| 2.2 PCA/SVD + hình 2D/3D | ✔ | TruncatedSVD chạy tốt; 2 thành phần chỉ giữ 1.3% variance → có chuyện để bàn |
| 2.3 Gốc vs giảm chiều | ✔ | Gốc: ARI 0.853, Sil 0.014, 3.84 s · SVD-100: ARI 0.851, Sil 0.047, 0.18 s · SVD-2: ARI 0.752, Sil 0.807 |
| 2.4 Random subspace | ✔ | 100 từ ngẫu nhiên → **640 văn bản rỗng** (32%) → phải thử nhiều m |
| 2.5 Thảo luận | ✔ | Silhouette mâu thuẫn với ARI (gốc 0.014 nhưng ARI cao) → minh họa lời nguyền số chiều |

Phát hiện ảnh hưởng plan:
- 300 thành phần SVD chỉ giữ ~60% variance → **không chọn theo ngưỡng 90–95%**. Thay vào đó quét số chiều d và chọn theo ARI/NMI + Silhouette.
- Silhouette ở không gian gốc gần 0 dù cụm khớp nhãn tốt → phải báo cáo cả nhóm chỉ số **nội** (Sil, DB, CH) lẫn **ngoại** (ARI, NMI) và giải thích sự khác nhau.
- Số liệu trên chỉ là chạy thử; **số trong notebook phải lấy từ output của chính notebook**.

### Plan thực hiện (thêm vào cuối notebook hiện tại, mục `# Part 2`)

Biến dùng chung qua các cell: `X_counts`, `y`, `X_tfidf`, `results` (list các dict, mỗi lần chạy thêm 1 dòng).

| # | Loại cell | Nội dung | Câu |
| :--- | :--- | :--- | :--- |
| P1 | md | Tiêu đề Part 2 + mô tả BASEHOCK (nguồn, ý nghĩa X, 2 lớp) | 2.1 |
| P2 | code | `loadmat` → in shape, kiểu, độ thưa, phân bố nhãn, số dòng trùng, số từ/văn bản | 2.1 |
| P3 | code | Bỏ dòng trùng → `TfidfTransformer` (L2) → in shape và độ thưa sau xử lý | 2.1 |
| P4 | md | Giải thích tiền xử lý (lý do dùng TF-IDF/L2 thay StandardScaler, chép số từ P2/P3) | 2.1 |
| P5 | code | Hàm `evaluate(Z, labels, name, t)` → Sil (cosine), DB, CH, ARI, NMI, thời gian → thêm vào `results` | chung |
| P6 | code | TruncatedSVD(300): vẽ cumulative explained variance; in variance tại d = 2, 3, 10, 50, 100, 200, 300 | 2.2 |
| P7 | code | Scatter 2D (SVD-2) và 3D (SVD-3) tô màu theo nhãn thật | 2.2 |
| P8 | md | Nhận xét phân bố 2D/3D (chép số variance từ P6) | 2.2 |
| P9 | code | K-means k=2 trên không gian gốc (TF-IDF 4862 chiều) | 2.3 |
| P10 | code | K-means k=2 trên SVD với d ∈ {2, 10, 50, 100, 200}; chuẩn hóa L2 lại sau SVD; vẽ ARI/NMI/Sil theo d | 2.3 |
| P11 | md | So sánh gốc vs SVD, chọn d tốt nhất kèm lý do | 2.3 |
| P12 | md | Mô tả quy trình random subspace: chọn m từ không lặp, tính TF-IDF lại trên tập con, 10 seed (0–9) | 2.4 |
| P13 | code | Quét m ∈ {100, 500, 1000, 2000} × 10 seed: K-means k=2 → mean ± std các chỉ số + số văn bản rỗng; văn bản rỗng gán cụm riêng hoặc loại khỏi đánh giá (ghi rõ cách xử lý) | 2.4 |
| P14 | md | Nhận xét random subspace (số văn bản rỗng, độ dao động giữa các seed) | 2.4 |
| P15 | code | Bảng tổng hợp `pd.DataFrame(results)` cho gốc / SVD-d tốt nhất / random-m tốt nhất | 2.5 |
| P16 | md | Ưu nhược điểm 3 không gian + kết luận, mọi số chép từ P15 | 2.5 |

Thứ tự làm: P1–P5 → P6–P8 → P9–P11 → P12–P14 → P15–P16 → Restart & Run All → rà từng số trong markdown với output.
Tham số cố định: `KMeans(n_clusters=2, n_init=10, random_state=42)`, `TruncatedSVD(random_state=42)`.

Mọi nhận xét ở 2.1–2.5 theo quy tắc khớp output ở trên.

## Lưu ý khác

- Notebook đọc `../../labwork1/hoang_spotify/train_clean.csv`, file này chưa được commit, nên bạn cùng nhóm clone về sẽ không chạy được. Nên commit file này.
- Thống nhất ngôn ngữ (markdown tiếng Anh, tiêu đề plot đang tiếng Việt).
