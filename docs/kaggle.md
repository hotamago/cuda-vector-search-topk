# Chạy GPU trên Kaggle

Tình trạng kiểm tra tháng 11/2026: GPU miễn phí mặc định của Kaggle là **2 × Tesla T4**. P100 đã
bị đánh dấu ngừng trong Kaggle CLI 2.2.5. Quota GPU khoảng 30 giờ một tuần cho mỗi tài khoản, mỗi
phiên tối đa 12 giờ. Tài khoản cần xác minh số điện thoại mới dùng được GPU. Xem quota thực tế
trong trang Settings của Kaggle hoặc bằng `kaggle quota`. Phiên chạy ngày 11/11/2026 có driver
580.178.04 và nvcc 13.0.

## Cách 1: dòng lệnh (khuyên dùng, hợp với agent)

Một lần duy nhất: tạo API token ở Kaggle (Settings, API, dạng `KGAT_...`), lưu vào `.token/.kaggle`
(đã gitignore), chạy `chmod 600 .token/.kaggle`, rồi `uv tool install kaggle --with six`.

```bash
python3 scripts/kaggle_run.py smoke --member tu   # build + test, vài phút
python3 scripts/kaggle_run.py bench --member tu   # toàn bộ ma trận thí nghiệm
```

Script đóng gói mã nguồn vào một file Python, đẩy lên thành kernel **riêng tư**, chờ chạy xong,
tải log về `kaggle/_out/` và chép CSV vào `results/raw/`. Phiên Kaggle không cần internet
và không cần token nào, nên không có bí mật nào rời khỏi máy bạn.

### Kiểm tra T05

```bash
python3 scripts/kaggle_run.py t05-check --member chinh
```

Job này chạy kiểm thử hồi quy script, `make test`, build CUDA, smoke và stress riêng cho v2.
Smoke bắt buộc v0, v1, v2, v3 có `status=OK`, `verified=PASS`; chỉ v4/v5 hiện là stub được phép
trả `NOT_IMPLEMENTED/SKIP`. Thiếu CSV, thiếu dòng kết quả hoặc lỗi thực thi đều làm job thất bại.

Stress T05 có 143 ca cố định và mặc định 30 ca ngẫu nhiên (seed cố định), kiểm mọi query:
các ngưỡng K đến 256, N quanh 8192 và 16384, K=N, D lớn, cùng N=200000 với K=129/256.
Có cả dữ liệu Gaussian và nhiều điểm bằng nhau cho các ca biên. Khi chạy trực tiếp trên Linux:

```bash
bash scripts/t05_stress.sh       # 173 ca
bash scripts/t05_stress.sh 0     # chỉ 143 ca cố định
```

Log đạt yêu cầu phải có `SMOKE: PASS` và `T05 STRESS: PASS (173 runs)` trong
`kaggle/_out/<lần chạy>/job.log`. Đây là kiểm tra tính đúng, không sinh bảng benchmark.
Job `t05` cũng chạy các bước trên rồi mới đo v1/v2; mỗi lần đo phải ghi đủ bốn dòng `OK/PASS`
vào một CSV mới. Có thể kiểm tra cơ chế phát hiện lỗi ngay trên máy không có GPU bằng
`python3 -m unittest discover -s tests -p test_cuda_checks.py -v` (cần Bash).

### T03 và E7

```bash
python3 scripts/kaggle_run.py t03 --member thuong   # E1: cpu_seq, cpu_opt và mọi bản GPU, một phiên
python3 scripts/kaggle_run.py e7 --member thuong    # E7: GloVe-100 và SIFT-128, K=10 và 100
```

Job `t03` ghi model CPU và tập lệnh (AVX2 hoặc AVX-512) vào log, vì CSV chỉ ghi `device=cpu`. Đây cũng
là lần đo lại E1 kèm `cpu_opt` mà T09 cần. Job `e7` là job duy nhất **bật internet**: nó tải khoảng 1 GB
dữ liệu từ ann-benchmarks.com vào `/tmp/vs_data`, không ghi vào `/kaggle/working` nên dữ liệu không bị
tải ngược về máy. Tài khoản phải xác minh số điện thoại mới bật được internet. Trên máy cá nhân, lệnh
`python3 scripts/fetch_dataset.py glove-100` (cần `h5py`) tạo tệp `.fvecs` trong `data/`, thư mục này đã
được gitignore.

## Cách 2: thủ công

```bash
python3 scripts/kaggle_run.py smoke --export-only --member tu
```

Tạo Notebook mới trên Kaggle, bật Accelerator là GPU T4 x2, dán nội dung `kaggle/_job/job.py` vào
một cell rồi chạy. Tải `results.csv` và `job.log` từ `/kaggle/working`.

## Quy tắc dùng quota

- Debug bằng `smoke`, chỉ chạy `bench` khi code đã qua smoke.
- Không để phiên tương tác treo, quota vẫn bị trừ.
- Mỗi lần `bench` tốn nhiều giờ GPU nhất, nên chỉ T09 chạy đầy đủ. Các task khác dùng `smoke` hoặc
  chạy một cấu hình cụ thể.
- Kiểm tra `device` trong CSV. Mọi số liệu trong báo cáo phải cùng một loại GPU.

## Thông số T4 dùng cho phân tích

8,1 TFLOPS FP32, 320 GB/s, 16 GB GDDR6, 40 SM, kiến trúc Turing (`sm_75`). Phiên T4 x2 có 4 nhân
CPU, khoảng 29 GB RAM. T4 có giới hạn công suất 70 W nên xung thực tế có thể thấp hơn đỉnh.
