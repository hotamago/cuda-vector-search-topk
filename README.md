# CUDA Vector Search & Top-K

**Exact (brute-force) vector search and Top-K selection, written from scratch in C and CUDA.**
No cuBLAS, Thrust, CUB or FAISS. Eight versions, each adding one optimization, from a plain C loop to a
fused GPU kernel that is 817× faster on one Tesla T4. The report and the docs are in Vietnamese; the
code and its comments are in English.

Bài tập lớn môn Tính toán hiệu năng cao, Đại học Bách khoa Hà Nội, tháng 11/2026. Repo để mọi người
tham khảo.

📄 [Báo cáo (PDF)](docs/report.pdf) · 🖥️ [Slide (PDF)](docs/slides.pdf) ·
📐 [Đặc tả và mô hình toán](docs/de-tai.md) · 📏 [Cách đo](docs/benchmark-protocol.md)

## Bài toán

Cho $N$ vector cơ sở và $B$ vector truy vấn trong $\mathbb{R}^D$, tìm **chính xác** $K$ vector có độ
tương đồng cosine cao nhất cho mỗi truy vấn. Đây là bước lõi của tìm kiếm ngữ nghĩa và RAG.

## Kết quả chính

Đo trên một Tesla T4 (Kaggle), $N = 10^6$, $D = 128$, $B = 64$, $K = 10$. Mọi kết quả đều được đối chiếu
với đáp án tính bằng FP64.

| Phiên bản | Thời gian (ms) | So với `cpu_seq` | So với `cpu_opt` | GFLOP/s |
|---|---:|---:|---:|---:|
| `cpu_seq` | 8304,59 | 1,0× | 0,03× | 2,0 |
| `cpu_opt` | 267,24 | 31,1× | 1,0× | 61,3 |
| `v0_naive` | 491,81 | 16,9× | 0,54× | 33,3 |
| `v1_tiled` | 144,54 | 57,5× | 1,8× | 113,4 |
| `v2_blocktopk` | 24,63 | 337,1× | 10,8× | 665,1 |
| `v3_fused` | 10,16 | 817,2× | 26,3× | 1612,3 |
| `v4_half` | 9,33 | 889,9× | 28,6× | 1755,8 |

- Hai bản CPU chạy **một luồng**. So với `cpu_opt` mới là so sánh công bằng: phần lớn mức 817× đến từ việc
  `cpu_seq` không dùng SIMD và không tận dụng bộ nhớ đệm.
- T4 bị giới hạn 70 W nên xung nhịp dao động, cùng một cấu hình có thể lệch 1,5 đến 1,7 lần giữa các lần
  đo. Chỉ nên so các số trong cùng một phiên. Chênh lệch giữa v3 và v4 ở bảng trên nằm trong mức dao động
  này.
- `v3_fused` chỉ cần 0,78 MiB bộ nhớ tạm, không tăng theo $N$. `v1` và `v2` cần 2441 MiB khi $N = 10^7$.
- `v5_stream` tìm được trên 18,4 GB dữ liệu, lớn hơn bộ nhớ một T4. Với $B = 1024$, hai GPU nhanh hơn một
  GPU khoảng 1,9 lần.

| Thời gian theo $N$ | Roofline của T4 |
|---|---|
| ![Thời gian theo N](slides/figures/e2_scaling_n.png) | ![Roofline](slides/figures/e3_roofline.png) |

## Các phiên bản

Mỗi phiên bản thêm đúng một ý tưởng so với phiên bản trước, để đo được đóng góp riêng.

| Phiên bản | File | Ý tưởng |
|---|---|---|
| `cpu_seq` | [`src/cpu/cpu_seq.c`](src/cpu/cpu_seq.c) | Vòng lặp tuần tự, heap kích thước K |
| `cpu_opt` | [`src/cpu/cpu_opt.c`](src/cpu/cpu_opt.c) | Một luồng, vector hoá AVX2, phân khối L1/L2, lọc ngưỡng |
| `v0_naive` | [`src/cuda/v0_naive.cu`](src/cuda/v0_naive.cu) | Một thread một score, một thread một truy vấn để chọn |
| `v1_tiled` | [`src/cuda/v1_tiled.cu`](src/cuda/v1_tiled.cu) | Tiling shared memory, vi ô 4×4 trong thanh ghi |
| `v2_blocktopk` | [`src/cuda/v2_blocktopk.cu`](src/cuda/v2_blocktopk.cu) | Chọn top-K phân cấp: thread, block, grid |
| `v3_fused` | [`src/cuda/v3_fused.cu`](src/cuda/v3_fused.cu) | Gộp tính điểm và chọn, không có ma trận điểm |
| `v4_half` | [`src/cuda/v4_half.cu`](src/cuda/v4_half.cu) | Lưu dữ liệu FP16, tích luỹ FP32 |
| `v5_stream`, `v5_stream_2gpu` | [`src/cuda/v5_stream.cu`](src/cuda/v5_stream.cu) | Dữ liệu ở RAM, chép từng phần qua 3 stream, tìm bằng v3; 1 hoặc 2 GPU |

## Biên dịch và chạy

### Bản C (không cần GPU)

Yêu cầu: Linux hoặc WSL, `gcc`, `make`, CPU có AVX2.

```bash
make cpu
bin/vs_cpu --impl cpu_seq --n 100000 --d 128 --b 16 --k 10
make test
```

### Bản CUDA

Yêu cầu thêm: CUDA Toolkit (`nvcc`) và GPU NVIDIA. `make` tự nhận kiến trúc GPU, hoặc đặt `ARCH=75`.
Không có GPU thì chạy miễn phí trên Kaggle, xem [`docs/kaggle.md`](docs/kaggle.md).

```bash
make cuda
bin/vs_cuda --list
bin/vs_cuda --impl v3_fused --n 1000000 --d 128 --b 64 --k 10
bin/vs_cuda --impl all --n 1000000 --d 128 --b 64 --k 10 --csv out.csv
make smoke                        # kiểm thử mọi phiên bản trên các kích thước biên
scripts/stress_cuda.sh v3_fused   # 72 cấu hình ngẫu nhiên và biên
```

### Tham số

| Tham số | Ý nghĩa | Mặc định |
|---|---|---|
| `--impl` | Tên phiên bản; bản CUDA nhận thêm `all` hoặc danh sách cách nhau bằng dấu phẩy | bắt buộc |
| `--n --d --b --k` | Số vector, số chiều, số truy vấn, số kết quả | 100000, 128, 16, 10 |
| `--dist` | Dữ liệu sinh: `gauss`, `clustered`, `ties` | `gauss` |
| `--base-fvecs --query-fvecs` | Dữ liệu thật định dạng `.fvecs` | không |
| `--warmup --iters` | Số lần khởi động và đo | 2, 5 |
| `--verify-queries` | Số truy vấn đối chiếu với đáp án FP64 | 8 |
| `--csv` | File ghi kết quả | không |

## Cấu trúc

```
src/common/   kiểu dữ liệu, sinh dữ liệu, kiểm chứng, ghi CSV
src/cpu/      bản C tuần tự và tối ưu
src/cuda/     bản CUDA, mỗi phiên bản một file
tests/        kiểm thử không cần GPU
scripts/      benchmark, chạy Kaggle, vẽ hình, build tài liệu
kaggle/       mẫu job chạy trên Kaggle
results/raw/  số liệu đo gốc (CSV và log, mỗi lần chạy một bộ)
report/       báo cáo LaTeX       slides/   slide Beamer
docs/         báo cáo và slide PDF, đặc tả, tài liệu tham khảo, cách đo
```

Tên file trong `results/raw/` và cột `git_sha` ghi mã commit của repo nhóm lúc làm bài. Repo này không
kèm lịch sử đó, nên không tra được các mã này ở đây.

Mã `T03` đến `T09` trong tên script và comment là các phần việc khi làm bài:

| Mã | Phần việc | Mã | Phần việc |
|---|---|---|---|
| T02 | Dữ liệu thật (E7) | T06 | `v3_fused` |
| T03 | `cpu_opt` | T07 | `v4_half` |
| T04 | `v1_tiled` | T08 | `v5_stream` (E8) |
| T05 | `v2_blocktopk` | T09 | Đo toàn bộ E1 đến E6 |

## Tái lập số liệu và tài liệu

```bash
python3 scripts/kaggle_run.py smoke --member <tên>   # build + kiểm thử trên T4
python3 scripts/kaggle_run.py bench --member <tên>   # toàn bộ ma trận E1 đến E6
python3 scripts/kaggle_run.py t08 --member <tên>     # E8: dữ liệu vượt VRAM, 1 và 2 GPU (T4 x2)

uv venv .venv && uv pip install --python .venv/bin/python -r pyproject.toml
.venv/bin/python scripts/make_assets.py              # sinh lại hình và bảng chính
scripts/install_tectonic.sh && scripts/build_docs.sh # report/main.pdf và slides/slides.pdf
```

## Tác giả

| Thành viên | Phụ trách |
|---|---|
| Nguyễn Hoàng Sơn ([@hotamago](https://github.com/hotamago)) | Hạ tầng, tích hợp, `v3_fused`, `v5_stream` |
| Nguyễn Anh Tuấn Tùng | `v1_tiled` |
| Trần Đức Chính | `v2_blocktopk` |
| Nguyễn Hoàng Thương | `cpu_opt`, dữ liệu thật (E7) |
| Tạ Ngọc Tú | Benchmark, hình, `v4_half` |
| Đỗ Thành Long | Báo cáo, slide |

Nếu bạn đang học môn tương tự: hãy dùng để tham khảo, đừng chép nguyên để nộp.
