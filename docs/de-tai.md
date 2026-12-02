# Đặc tả đề tài: GPU-Accelerated Vector Search & Top-K

Yêu cầu môn học: đặc tả bài toán, mô hình toán, thuật toán song song, cài đặt CUDA, thực nghiệm,
báo cáo khoảng 10 trang, thuyết trình 15 phút.

## 1. Bài toán

Tìm kiếm vector tương đồng là bước lõi của Semantic Search và RAG: văn bản được biến thành vector
embedding, câu hỏi được so với toàn bộ kho để lấy $K$ đoạn gần nhất. Đề tài giải bài toán **chính
xác** (exact, brute-force), là chuẩn để đánh giá các phương pháp xấp xỉ và là lựa chọn thực tế khi
kho vừa bộ nhớ GPU hoặc yêu cầu recall 100%.

**Đầu vào.** Ma trận cơ sở $X \in \mathbb{R}^{N \times D}$, ma trận truy vấn
$Q \in \mathbb{R}^{B \times D}$, số nguyên $K \le N$. Mọi hàng được chuẩn hoá L2.

**Đầu ra.** Với mỗi truy vấn $q_b$, danh sách $K$ cặp (score, index) sắp giảm dần.

## 2. Mô hình toán

Vì $\lVert x\rVert = \lVert q\rVert = 1$, độ tương đồng cosine bằng tích vô hướng:

$$S = Q X^\top,\qquad S_{b,i} = \sum_{j=1}^{D} Q_{b,j} X_{i,j}$$

$$\mathrm{TopK}(q_b) = \arg\operatorname{top}_K\ \{(S_{b,i}, i)\}_{i=1}^{N}$$

theo thứ tự toàn phần: $(s,i) \succ (s',i')$ khi $s > s'$, hoặc $s = s'$ và $i < i'$. Thứ tự này làm
đáp án là duy nhất, không phụ thuộc thứ tự thực thi.

**Tính chất nền tảng cho song song hoá.** Với mọi phân hoạch $A \cup B$ của tập ứng viên:

$$\mathrm{TopK}(A \cup B) = \mathrm{TopK}(\mathrm{TopK}(A) \cup \mathrm{TopK}(B))$$

Chứng minh: một phần tử thuộc top-K của hợp mà không thuộc top-K của tập con chứa nó thì có ít nhất
$K$ phần tử tốt hơn trong tập con đó, mâu thuẫn. Vì vậy TopK là phép kết hợp (associative) và thực
hiện được bằng cây reduction.

## 3. Phân tích độ phức tạp và roofline

| Đại lượng | Giá trị |
|---|---|
| Phép tính | $2BND$ FLOP |
| Tuần tự | $O(BND + BN\log K)$ thời gian, $O(K)$ bộ nhớ thêm |
| Số lần cập nhật top-K kỳ vọng (dữ liệu thứ tự ngẫu nhiên) | $K(1 + \ln(N/K))$ mỗi truy vấn |

Số cập nhật kỳ vọng rất nhỏ so với $N$, nên hầu hết ứng viên chỉ cần một phép so với ngưỡng. Đây là
lý do lọc bằng ngưỡng hiệu quả.

**Cường độ số học** (FLOP/byte, FP32, bỏ qua số hạng nhỏ):

- Không gộp kernel, ghi rồi đọc lại $S$: $I_1 = \dfrac{2BND}{4ND + 8BN} = \dfrac{BD}{2D + 4B}$.
- Gộp kernel, $S$ không rời chip: $I_2 = \dfrac{2BND}{4ND} = \dfrac{B}{2}$.

T4 có đỉnh 8,1 TFLOPS và 320 GB/s, điểm gãy roofline khoảng **25 FLOP/byte**. Với $D=128$, $B=64$:
$I_1 = 16$ (giới hạn băng thông, trần lý thuyết 5,1 TFLOPS), còn $I_2 = 32$ (giới hạn tính toán, trần
8,1 TFLOPS). Đây là giả thuyết trung tâm mà thực nghiệm phải kiểm chứng: **gộp kernel đưa bài toán
qua điểm gãy roofline**. Với $B=1$, cả hai đều giới hạn băng thông và batch là yếu tố quyết định.

## 4. Thiết kế các phiên bản

Mỗi phiên bản chỉ thêm một ý tưởng so với phiên bản trước để đo đóng góp riêng (ablation).

| Phiên bản | Tính điểm | Chọn Top-K | Giả thuyết |
|---|---|---|---|
| `cpu_seq` | Vòng lặp tuần tự | Heap kích thước K | Baseline đề bài yêu cầu |
| `cpu_opt` | Blocking, nhiều accumulator | Heap + ngưỡng | Baseline công bằng |
| `v0_naive` | Mỗi thread một cặp (q, i), không coalesced | Một thread một truy vấn | Mốc đúng đắn |
| `v1_tiled` | Tiling shared memory, register blocking | Như v0 | Tăng tái sử dụng dữ liệu |
| `v2_blocktopk` | Như v1 | Phân cấp thread, block, grid | Giảm thời gian chọn Top-K |
| `v3_fused` | Gộp vào chọn | Ngưỡng theo block | Bỏ ma trận $S$, qua điểm gãy |
| `v4_half` | Lưu FP16, tích luỹ FP32 | Như v3 | Giảm một nửa lưu lượng |
| `v5_stream` | Chia chunk, stream, 2 GPU | Trộn theo chunk | Vượt giới hạn VRAM |

### Ánh xạ song song của v1

Mỗi block tính một ô $T_Q \times T_N$ của $S$. Vòng lặp theo $D$ từng đoạn $T_D$: nạp coalesced vào
shared memory, `__syncthreads`, mỗi thread tính vi ô $R_Q \times R_N$ trong thanh ghi. Lượng đọc global
của $X$ giảm khoảng $T_Q$ lần. Khởi điểm: $T_Q = T_N = 64$, $T_D = 16$, $R_Q = R_N = 4$, block 256
thread, tinh chỉnh bằng thực nghiệm.

### Top-K phân cấp của v2

1. Mỗi thread duyệt phần việc theo bước nhảy (đọc coalesced), giữ top-K riêng.
2. Trộn trong warp và block qua shared memory bằng **bitonic merge**: với hai dãy $A, B$ đã sắp giảm dần
   độ dài $K$ (lũy thừa của 2, đệm phần tử $-\infty$), dãy $C_i = \max(A_i, B_{K-1-i})$ chứa đúng top-K
   của $A \cup B$ và là dãy bitonic, sắp lại trong $\log_2 K$ bước.
3. Mỗi block ghi $K$ ứng viên; kernel thứ hai reduction theo cây trên $G \cdot K$ ứng viên.

Với $P$ thread và $K$ nhỏ, thời gian là $O(BN/P + \log P \cdot \log K)$ cộng chi phí chèn. Giới hạn: bộ
nhớ cho top-K riêng tăng theo $K$. Với $K$ lớn, giảm số thread mỗi block hoặc trả `UNSUPPORTED`.

### Gộp kernel của v3

Block sở hữu chunk hàng của $X$ và ô truy vấn. Score sinh ra trong thanh ghi được so với ngưỡng là
score thứ $K$ hiện tại của block; chỉ score vượt ngưỡng mới vào bộ đệm ứng viên trong shared memory,
khi đầy thì merge. Workspace $O(B \lceil N/C \rceil K)$ thay cho $O(BN)$. Điểm cần thận trọng: áp lực
thanh ghi và shared memory giữa tiling và top-K, cần cân bằng bằng thực nghiệm.

## 5. Ràng buộc

- Chỉ dùng thư viện chuẩn và CUDA Runtime. Cấm cuBLAS, CUTLASS, Thrust, CUB, FAISS.
- $N \le 2^{31}-1$, $B \le 65535$, $K \le 1024$.
- Kết quả được kiểm chứng với ground truth FP64 (`docs/benchmark-protocol.md`).

## 6. Đóng góp kỹ thuật dự kiến

1. Bộ cài đặt CUDA tự viết từ đầu theo chuỗi tối ưu có đo đạc từng bước.
2. Phân tích roofline cho bài toán gộp score và top-K, kiểm chứng bằng thực nghiệm.
3. Đánh giá theo $N, B, K, D$ và phân bố dữ liệu, chỉ rõ vùng mỗi phiên bản hiệu quả.

## 7. Giới hạn đã biết

Chỉ xét tìm kiếm chính xác. Không so sánh tốc độ tuyệt đối với thư viện đã tối ưu nhiều năm. Kết quả
đo gắn với T4 trên Kaggle, nơi xung thực tế bị giới hạn công suất.
