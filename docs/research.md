# Research: Top-K và tìm kiếm vector trên GPU

Các trích dẫn dưới đây đã được kiểm tra tồn tại vào 11/11/2026. Mục "Dùng gì" là phần nhóm rút ra.

## GPU k-selection

| Công trình | Ý chính | Dùng gì cho đề tài |
|---|---|---|
| Johnson, Douze, Jégou. *Billion-scale similarity search with GPUs*. IEEE Trans. Big Data 7(3), 2019. arXiv:1702.08734 | WarpSelect giữ trạng thái trong thanh ghi, dùng mạng sắp xếp lẻ, đạt tới 55% đỉnh lý thuyết | Chuẩn so sánh về thiết kế; ý tưởng hàng đợi theo luồng và ngưỡng theo warp cho v3 |
| Shanbhag, Pirk, Madden. *Efficient Top-K Query Processing on Massively Parallel Hardware*. SIGMOD 2018, tr. 1557–1570 | Bitonic top-K: trộn hai dãy, giữ K tốt nhất, nhanh hơn sắp xếp toàn bộ tới 15 lần với K ≤ 256 | Nền của bước merge trong v2 |
| Gaihre et al. *Dr. Top-k: Delegate-Centric Top-k on GPUs*. SC 2021. arXiv:2109.08219 | Chia khoảng con, lấy đại diện để loại phần lớn dữ liệu | Cơ sở cho ý tưởng lọc sớm theo khối |
| Zhang, Naruse, Li, Wang. *Parallel Top-K Algorithms on GPU: A Comprehensive Study and New Methods*. SC 2023 | AIR Top-K (radix, adaptive) và GridSelect (hàng đợi chia sẻ, chèn hai bước) | Bức tranh SOTA; so sánh định tính trong Related work |
| Li et al. *RadiK: Scalable and Optimized GPU-Parallel Radix Top-K Selection*. ICS 2024, tr. 537–548. arXiv:2501.14336 | Radix top-K không phụ thuộc giới hạn K | Hướng thay thế khi K lớn |

## Nền tảng

- Batcher. *Sorting networks and their applications*. AFIPS 1968: mạng bitonic.
- Harris. *Optimizing Parallel Reduction in CUDA*, NVIDIA: các bước tối ưu reduction.
- Williams, Waterman, Patterson. *Roofline*. CACM 52(4), 2009: mô hình phân tích hiệu năng.
- Aumüller, Bernhardsson, Faithfull. *ANN-Benchmarks*. Information Systems, 2020: nguồn dữ liệu
  GloVe (góc) và SIFT (Euclid).

## Kết luận để định vị đề tài

1. Không cạnh tranh với FAISS về tốc độ tuyệt đối. Giá trị của đề tài là thiết kế và đo được đóng
   góp của từng tối ưu trên một bài toán chính xác (exact search).
2. Điểm khác biệt cần nhấn: phân tích roofline cho thấy gộp kernel chuyển bài toán từ vùng giới hạn
   băng thông sang vùng giới hạn tính toán ở batch vừa (xem `de-tai.md`, mục 3).
3. FAISS hay cuBLAS nếu dùng chỉ để đối chiếu ngoài repo nộp bài và phải ghi rõ, không được liên
   kết vào `src/`, vì đề bài cấm dùng thư viện cho phần cài đặt.
