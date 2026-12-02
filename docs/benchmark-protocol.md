# Giao thức benchmark

Mục tiêu là để mọi con số so sánh được với nhau và nhóm khác lặp lại được.

## Quy tắc đo

- Phần cứng chính thức: một GPU T4 trên Kaggle. Baseline CPU đo trên CPU của cùng phiên Kaggle.
- Dữ liệu sinh từ seed 42, chuẩn hoá L2. Thời gian GPU đo bằng CUDA event quanh toàn bộ `run`,
  gồm mọi kernel, không gồm copy H2D. `h2d_ms` ghi riêng. Riêng `v5_stream` và `v5_stream_2gpu`
  nhận $X$ ở bộ nhớ host nên tính cả truyền dữ liệu; khoá trang và cấp phát làm ở lượt khởi động
  và in riêng ra stderr.
- Khởi động 3 lần, đo 10 lần (GPU); 0 và 3 lần (CPU). Báo cáo trung vị, ghi kèm min và max.
- Một kết quả chỉ hợp lệ khi `status=OK` và `verified=PASS`.
- Không chạy song song hai job trên cùng GPU.

## Tính đúng

`vs_verify` so với ground truth FP64: index hợp lệ và không trùng, kết quả đúng thứ tự, score sai
không quá `eps`, và kết quả vị trí $j$ không tệ hơn kết quả đúng vị trí $j$ quá `eps`. Không yêu cầu
trùng index tuyệt đối vì sai số làm tròn FP32 có thể đảo các điểm gần bằng nhau. `recall` được ghi
để tham khảo và phải báo cáo, đặc biệt với `v4_half`.

## Ma trận thí nghiệm (`scripts/bench_matrix.sh`)

| ID | Câu hỏi | Biến đổi | Cố định |
|---|---|---|---|
| E1 | Mỗi tối ưu đóng góp bao nhiêu? | mọi phiên bản | N=1M, D=128, B=64, K=10 |
| E2 | Mở rộng theo kích thước dữ liệu | N: 100K đến 10M | D=128, B=64, K=10 |
| E3 | Batch làm thay đổi cổ chai thế nào? | B: 1 đến 1024 | N=1M, D=128, K=10 |
| E4 | Chi phí theo K | K: 1 đến 1024 | N=1M, D=128, B=64 |
| E5 | Ảnh hưởng số chiều | D: 32 đến 768 | N=1M, B=64, K=10 |
| E6 | Ảnh hưởng phân bố dữ liệu | gauss, clustered, ties | N=1M, D=128, B=64, K=100 |
| E7 | Dữ liệu thật (T02) | GloVe-100 (N=1 183 514, D=100), SIFT-128 (N=10⁶, D=128) | K=10, 100; B=64 truy vấn đầu của tập test |
| E8 | Vượt VRAM, 2 GPU (T08) | N = 10⁷ và N vượt VRAM một GPU; 1 và 2 GPU; B = 64, 1, 1024 | D=128, K=10 |

E7 dùng tệp HDF5 của ann-benchmarks: tập `train` làm cơ sở, tập `test` làm truy vấn. Hai tệp được
chốt bằng kích thước và SHA-256 trong `scripts/fetch_dataset.py`. Mọi hàng đều được chuẩn hoá L2 khi nạp,
nên SIFT cũng được tìm theo cosine, không theo khoảng cách Euclid gốc của bộ dữ liệu. Đáp án đúng được
tính lại bằng FP64 như các thí nghiệm khác, không dùng cột `neighbors` có sẵn trong tệp HDF5. SIFT có
cùng $N$ và $D$ với E1, nên so sánh hai thí nghiệm này chỉ khác nhau ở phân bố dữ liệu.

E8 chạy bằng `scripts/e8_bench.sh` trên phiên Kaggle có hai T4 (`kaggle_run.py t08`). $N$ lớn được
chọn theo bộ nhớ host còn trống (tối đa 36 triệu vector, 18,4 GB) và phải lớn hơn VRAM của GPU 0, nên
`v3_fused` phải báo `OOM`. Script ghi kèm dung lượng RAM, cấu hình PCIe và xung nhịp của cả hai GPU.
Trước phần đo, cả hai bản v5 chạy `stress_cuda.sh` với `VS_V5_CHUNK_ROWS=3000` để mỗi lần chạy đi
qua nhiều chunk và cả hai GPU. Bảng sinh bằng `scripts/t08_tables.py`.

## Chỉ số báo cáo

Thời gian, speedup so với `cpu_seq` và `cpu_opt`, QPS, GFLOP/s, GB/s, tỉ lệ so với đỉnh roofline,
bộ nhớ workspace, recall@K. Cột `gbps` là băng thông hiệu dụng theo lượng dữ liệu tối thiểu phải
đọc, không phải băng thông DRAM đo được. Số đo phần cứng thực lấy bằng Nsight Compute nếu có.

## Hình bắt buộc (T10)

1. Cột thời gian hoặc speedup các phiên bản (E1, thang log).
2. Thời gian theo N (E2, log-log).
3. Roofline của T4 với điểm các phiên bản ở nhiều batch (E3).
4. Thời gian theo K (E4).

Hình và bảng sinh lại được từ `results/raw/` trước khi build tài liệu:

```bash
uv venv .venv && uv pip install --python .venv/bin/python -r pyproject.toml
.venv/bin/python scripts/make_assets.py
scripts/build_docs.sh
```

`make_assets.py` gọi `make_figures.py` và `make_tables.py` với hai phiên chính thức. Hình E1 và bảng
kết quả chính lấy từ `results/raw/20261121T205402Z_thuong_dbf8f19.csv` (T03), phiên đo cả `cpu_seq`,
`cpu_opt` và mọi bản GPU tại E1. Hình E2 đến E4 lấy từ `results/raw/20261119T045734Z_tu_af193d4.csv`
(T09), phiên chạy cả ma trận E1 đến E6. Mỗi hình vẫn chỉ dùng số của một phiên; `--only` của
`make_figures.py` chọn hình cần vẽ.

Script ghi `.pdf` cho báo cáo và `.png` cho slide vào `report/figures/` và `slides/figures/`. Chỉ dùng
hàng `OK`/`PASS` của một phiên; cấu hình lặp lại trong phiên (E1 có mặt ở E2 đến E5) lấy trung vị của
các trung vị, giống `make_tables.py`. Trục hoành của roofline là cường độ số học **lý tưởng** (đọc $X$
một lần, cộng ghi và đọc lại $S$ với bản tách kernel), là cận trên vì kernel thật đọc lại $X$ cho mỗi
ô truy vấn; cột `gbps` trong CSV không tính lưu lượng $S$. `v5_stream` bị loại vì tính cả truyền dữ liệu.
Đổi phiên chính thức thì cập nhật tên file trong `scripts/make_assets.py` và các số trích trong báo cáo.
