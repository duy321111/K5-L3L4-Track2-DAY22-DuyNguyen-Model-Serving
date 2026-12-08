# LAB 22 · Báo cáo: engine + quant nào cho Trợ lý Vận hành trên máy của chúng tôi?

Nhóm: Duy Nguyễn (1 người) · Máy: 12th Gen Intel Core i5-1235U (10 nhân / 12 luồng: 2 P-core + 8 E-core), 8 GB RAM, Intel Iris Xe Graphics (chạy thuần CPU AVX2/AVX_VNNI), Windows 11 · Engine + phiên bản: `llama.cpp 1.1.1-dev (build 13070, commit b40e0def7, Clang 22.1.8, Windows x86_64)` (`llama-server`, `llama-bench`, `llama-perplexity`, `llama-quantize`)
Model: `Qwen3-0.6B` (`BF16` / `Q8_0` / `Q4_K_M`, gói `--tier smoke`; nhỏ hơn `Qwen3-8B` của đề vì máy 8 GB RAM, ổ D chỉ còn trống 6,4 GB và không có sẵn file `Qwen3-8B-base.kld`) · Ngày đo: 08/12/2026

## Khuyến nghị

Trên laptop Intel Core i5-1235U (8 GB RAM, chạy CPU), nên phục vụ Trợ lý Vận hành bằng **`llama-server` (`llama.cpp b13070`)** với **`Qwen3-0.6B-Q8_0`**, **`-np 1`**, cờ `-c 4096 --cache-ram 0 -t 4 -tb 10 -ctk q8_0 -ctv q8_0 -fa on`, và bố cục prompt **A** (đặt khối system + 18 tool cố định ở đầu, đồng hồ và câu hỏi ở cuối). Dưới SLO ghi trước **TTFT p95 ≤ 5.0 s · ITL ≤ 150 ms**, `-np 1` cho knee cao nhất là **0.14 req/s** (`-np 2`: **0.08** req/s, `-np 3`: không đạt ngay từ `0.08` req/s) và goodput tối đa **0.181 req/s** trong khi giữ `ITL p50` ổn định ở **58–63 ms**. **`Qwen3-0.6B-Q8_0` qua cả hai cửa gate** (mean KLD `0.0013`, trùng top-1 `97.6%`, tiếng Việt `22/30` ngang bằng `BF16` nhưng decode nhanh hơn 1,8 lần); **`Qwen3-0.6B-Q4_K_M` trượt cả Cửa 1 lẫn Cửa 3** nên không được chọn dù decode nhanh hơn `Q8_0` 41%.

| | Giá trị | Lấy từ |
|---|---|---|
| Bản quant khuyến nghị | Qwen3-0.6B-Q8_0 | `results/quant.json` |
| Số slot (-np) | 1 | `results/sweep.json` |
| Knee dưới SLO (req/s) | 0.14 | `results/sweep.json` |
| SLO đã ghi trước khi đo | TTFT p95 ≤ 5.0 s · ITL ≤ 150 ms | |

## 1 · KV calculator

Công thức cho kiến trúc attention chuẩn (GQA, không sliding window, không hybrid/MLA):

$$\text{bytes/token} = 2 \times \text{layers} \times \text{kv\_heads} \times \text{head\_dim} \times \text{bytes\_per\_element}$$

Với `f16` (`2` B/phần tử), `q8_0` (`34/32 = 1.0625` B/phần tử: 32 int8 + 1 scale fp16) và `q4_0` (`18/32 = 0.5625` B/phần tử). Hàm trong `servekit/kv.py` chủ động từ chối model hybrid (`layer_types` có attention tuyến tính như Qwen3.5/Qwen4) và MLA (`kv_lora_rank` như DeepSeek) thay vì trả về số sai.

Kết quả tính từ 5 file `data/configs/*.json`:

| Config | Layers | KV heads | Head dim | B/token (`f16`) | MiB @ 4096 | MiB @ 32k |
|---|---:|---:|---:|---:|---:|---:|
| `Qwen3-0.6B.json` | 28 | 8 | 128 | 114688 | 448.0 | 3584.0 |
| `Qwen3-1.7B.json` | 28 | 8 | 128 | 114688 | 448.0 | 3584.0 |
| `Qwen3-4B.json` | 36 | 8 | 128 | 147456 | 576.0 | 4608.0 |
| `Qwen3-8B.json` | 36 | 8 | 128 | 147456 | 576.0 | 4608.0 |
| `Qwen3-14B.json` | 40 | 8 | 128 | 163840 | 640.0 | 5120.0 |

Đối chiếu với `llama-server -v` trên `Qwen3-0.6B-Q8_0.gguf` ở `-c 4096 -np 1` (bỏ lượt thử "fit" 0,00 MiB, đọc dòng `llama_kv_cache: size = ...` thật):

| Kiểu KV (`-ctk`/`-ctv`) | Tính toán (MiB) | `llama-server` báo (MiB) | Lệch (%) |
|---|---:|---:|---:|
| `f16` | 448.00 | 448.0 | +0.00 % |
| `q8_0` (`-fa on`) | 238.00 | 238.0 | +0.00 % |
| `q4_0` (`-fa on`) | 126.00 | 126.0 | +0.00 % |

Cả ba cấu hình đều **lệch 0.00%** (≤ 2%): toàn bộ 28 lớp của `Qwen3-0.6B` đều là full GQA attention đồng nhất (`n_swa = 0`), và `llama-server` cấp phát đúng `4096` cell trên bộ đệm `CPU` đúng như công thức block lượng tử hóa của GGML.

## 2 · Thứ tự prompt

**Dự đoán trước khi đo:** đặt giờ lên đầu (bố cục B) sẽ phá prefix cache khiến B chậm hơn A khoảng 20–40 lần (phải prefill lại ~3.000 token thay vì ~40 token), và `--cache-reuse 256` có thể cứu một phần cho B bằng cơ chế dịch KV.

**Cấu hình đo:** `Qwen3-0.6B-Q4_K_M.gguf`, `-c 8192 -np 1 --cache-ram 0 -t 4`, 20 lượt mỗi biến thể (bỏ lượt warm-up `-1`), `n_predict = 8`, `temperature = 0`. *(Lưu ý thực nghiệm: trong `b13070`, mặc định `--cache-ram 8192` lưu snapshot KV mỗi lượt ~332 MiB vào RAM; khi chạy 20 lượt B có nội dung khác nhau trên máy 8 GB RAM, bộ nhớ bị tràn sang SSD swap làm tốc độ sụt từ ~200 xuống ~15 t/s. Cờ `--cache-ram 0` tắt kho snapshot phụ trong RAM nhưng giữ nguyên prefix cache trong slot đang hoạt động.)*

| Biến thể | TTFT trung vị (ms) | TTFT trung bình (ms) | `prompt_n` trung vị | `cache_n` trung vị |
|---|---:|---:|---:|---:|
| `A·reuse 0` | **2388** | 2406 | 42.5 | 2990 |
| `B·reuse 0` | **28504** | 28680 | 3018.5 | 14 |
| `B·reuse 256` | **26538** | 28270 | 3018.5 | 14 |

**Kết luận so với dự đoán:**
- Bố cục A tái sử dụng gần như trọn khối system + 18 tool (`cache_n = 2990`, chỉ tính lại `42.5` token câu hỏi), đạt TTFT trung vị **2388 ms**. Đặt giờ lên đầu ở B làm `cache_n` tụt xuống **14** token (`prompt_n = 3018.5`), khiến TTFT trung vị vọt lên **28504 ms** (chậm hơn A **11,9 lần** — thấp hơn dự đoán 20–40 lần vì với `-t 4` trên CPU, bản thân 42 token truy vấn chú ý qua 2.990 token KV đã tốn ~2,4 s).
- Dự đoán về `--cache-reuse 256` **sai**: ở `B·reuse 256`, `cache_n` vẫn y nguyên **14** và TTFT trung vị **26538 ms** (khác biệt nhỏ so với `28504 ms` chỉ do nhiễu CPU). Nguyên nhân là cơ chế `--cache-reuse` chỉ bỏ qua phần đầu thừa trong cache cũ chứ không bỏ qua token bị sửa đổi trong prompt mới, nên token giờ thay đổi ở đầu chặn toàn bộ phần khớp phía sau.
- **Thí nghiệm `--trim-demo`** (bỏ hẳn một đoạn ghi chú ca trước ở đầu thay vì đổi token): với `reuse 0`, yêu cầu mới vẫn phải tính lại `3000` token (`cache_n = 3`, TTFT **25942 ms** so với `26469 ms` của lượt cũ); còn với `reuse 256`, server dịch khối KV và khớp lại **`3002`** token (`prompt_n = 1`), kéo TTFT từ `24338 ms` xuống chỉ còn **270 ms** (nhanh hơn **96 lần** so với `reuse 0`).

![TTFT theo lượt](../results/prompt_order.svg)

## 3 · Quant ladder và gate

**Ngưỡng gate** (đã ghi trong `submission/gate.json` lúc `2026-12-08T16:23:10`, trước thời điểm đo `2026-12-08T16:47:57`):
- `max_mean_kld` ≤ **0.05** · `min_same_top_pct` ≥ **90%** · `max_vi_drop_pts` ≤ **5 điểm %** (so với bản 16-bit `Qwen3-0.6B-BF16.gguf`).
- *Lý do:* Trợ lý vận hành LogiX-VN cần trích xuất chính xác mã đơn, biển số và gọi tool đúng schema nên giới hạn mean KLD ≤ 0.05, trùng token đầu ≥ 90%, và không tụt quá 5 điểm % (1–2/30 câu tiếng Việt) so với bản 16-bit.

**Cấu hình đo:** `llama-bench -p 512 -n 128 -r 5` (5 lần lặp, ghi mean ± stddev), KLD bằng `llama-perplexity --kl-divergence -c 512 --chunks 8` so với base logits tự tính từ `Qwen3-0.6B-BF16.gguf`, và 30 task tiếng Việt greedy (`temperature = 0`, `seed = 0`).

| Bản quant | GiB | `tg128` (t/s) | `pp512` (t/s) | Mean KLD | Top-1 (%) | PPL ratio | VN (/30) | Điểm VN (%) | Gate |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Qwen3-0.6B-Q4_K_M` | 0.37 | 73.0 ± 2.1 | 387 ± 17 | 0.0592 | 85.4 | 1.0456 | 17/30 | 56.7 | **TRƯỢT** |
| `Qwen3-0.6B-Q8_0` | 0.60 | 51.8 ± 1.1 | 234 ± 7 | 0.0013 | 97.6 | 1.0008 | 22/30 | 73.3 | **QUA** |
| `Qwen3-0.6B-BF16` | 1.12 | 28.8 ± 0.6 | 236 ± 5 | 0.0000 | 100.0 | 1.0000 | 22/30 | 73.3 | **QUA** |

**Nhận xét:**
- **Pha decode (`tg128`) tăng tốc rõ rệt nhờ quant** vì decode bị nghẽn băng thông bộ nhớ (mỗi token phải đọc toàn bộ trọng số): từ `BF16` **28.8 t/s** tăng lên `Q8_0` **51.8 t/s** (+80%) và `Q4_K_M` **73.0 t/s** (+154%, giảm dung lượng đĩa từ `1.12` xuống `0.37 GiB`).
- **Pha prefill (`pp512`) giữa `BF16` (`236 t/s`) và `Q8_0` (`234 t/s`) gần như đứng yên** vì prefill bị nghẽn năng lực tính toán (compute-bound). Riêng `Q4_K_M` tăng lên `387 t/s` trên CPU Alder Lake nhờ `llama.cpp` kích hoạt kernel nhân ma trận lượng tử hóa `AVX_VNNI` + `LLAMAFILE` + `REPACK` giúp giảm lượng tải và tăng mật độ tính int8/int4.
- **Kết quả gate:** `Qwen3-0.6B-Q4_K_M` **trượt cả hai cửa** — Cửa 1 (`mean KLD = 0.0592 > 0.05`, `top-1 = 85.4% < 90%`) lẫn Cửa 3 (tụt 5/30 câu = **16.7 điểm %**, vượt xa giới hạn 5 điểm %). Ngược lại, `Qwen3-0.6B-Q8_0` giữ nguyên `22/30` câu tiếng Việt (tụt `0.0` điểm %), KLD gần như bằng 0 (`0.0013`), top-1 `97.6%`, nên là bản được chọn để đo Task 4 và khuyến nghị triển khai.

![Quant ladder](../results/quant.svg)

## 4 · Knee

**Cấu hình và SLO ghi trước khi đo:**
- Mô hình: `Qwen3-0.6B-Q8_0.gguf` (bản qua gate), `-c = 4096 × -np`, `--cache-ram 0 -t 4 -tb 10 -ctk q8_0 -ctv q8_0 -fa on`.
  - *Vì sao dùng `-t 4 -tb 10` và KV `q8_0`:* trên i5-1235U (2 P-core + 8 E-core), tách 4 luồng decode giúp tăng tốc decode so với 10 luồng còn 10 luồng batch giữ prefill nhanh (`TTFT` đơn ~0.95–1.30 s). Với 8 GB RAM (trống ~0.75 GB khi chạy cùng Windows + IDE), KV `f16` ở `-np 2` (~1.5 GiB tổng) bị tràn sang SSD pagefile tụt xuống `0.17 t/s`, còn KV `q4_0` lại chậm gấp đôi vì chi phí giải nén (`ITL = 136 ms`); KV `q8_0` (`238 MiB/slot`) vừa giữ `-np 1..3` trong RAM vật lý (842 / 1080 / 1318 MiB), vừa đạt `ITL` đơn 58–69 ms.
- Tải **open-loop Poisson** (`burstiness = 1.0`, cùng `seed = 22` cho mọi mức rate và mọi `-np`), `n = 20` request/mức, `n_predict = 32` với `ignore_eos = true`, shared prefix đã warm-up đủ cho mọi slot trước khi đo.
- **SLO ghi trước:** **TTFT p95 ≤ 5.0 s · ITL ≤ 150 ms** (điều chỉnh từ mức mặc định 2 s / 100 ms của máy GPU cho phù hợp thực tế chạy thuần CPU, nơi phép đo thăm dò 1 request đơn có sẵn cache trước khi sweep đã mất `1.29 s` TTFT, `3.44 s` e2e và `69 ms` ITL).
- **Dự đoán trước khi đo:** `-np 2` sẽ dời knee cao hơn `-np 1` nhờ xử lý song song khi 2 request đến sát nhau, còn `-np 3` bắt đầu suy giảm ITL do tranh chấp CPU và RAM.

**Kết quả đo trên `-np 1, 2, 3`** (0 lỗi trên toàn bộ 14 điểm đo; `-np 3` dừng sớm sau 4 mức tối thiểu vì điểm thứ 4 đạt `18.01 s > 2.5 × 5.0 = 12.5 s`):

| `-np` | Rate (req/s) | TTFT p50 (s) | TTFT p95 (s) | ITL p50 (ms) | ITL p95 (ms) | Xong (req/s) | Goodput (req/s) | Ổn định? |
|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | 0.08 | 0.96 | 3.93 | 58 | 62 | 0.079 | 0.075 | Có |
| 1 | **0.14** | **1.00** | **4.49** | **60** | **63** | **0.137** | **0.131** | **Có (knee)** |
| 1 | 0.22 | 1.52 | 5.78 | 58 | 66 | 0.213 | 0.181 | Có |
| 1 | 0.32 | 4.49 | 7.54 | 61 | 76 | 0.284 | 0.142 | Có |
| 1 | 0.45 | 9.84 | 18.73 | 63 | 82 | 0.297 | 0.059 | Không (hàng chờ dài ra) |
| 2 | **0.08** | **1.66** | **4.11** | **69** | **140** | **0.079** | **0.071** | **Có (knee)** |
| 2 | 0.14 | 1.58 | 5.89 | 89 | 144 | 0.136 | 0.122 | Có |
| 2 | 0.22 | 1.94 | 5.71 | 116 | 179 | 0.209 | 0.115 | Có |
| 2 | 0.32 | 5.47 | 11.13 | 136 | 177 | 0.288 | 0.058 | Có |
| 2 | 0.45 | 11.43 | 16.21 | 137 | 165 | 0.311 | 0.031 | Có |
| 3 | 0.08 | 2.58 | 10.43 | 135 | 373 | 0.079 | 0.040 | Có (vỡ SLO) |
| 3 | 0.14 | 1.09 | 3.80 | 109 | 227 | 0.133 | 0.107 | Có (sau điểm vỡ, không tính knee) |
| 3 | 0.22 | 2.93 | 13.08 | 173 | 201 | 0.212 | 0.064 | Có |
| 3 | 0.32 | 10.79 | 18.01 | 257 | 318 | 0.238 | 0.000 | Có |

**Tóm tắt knee và giá phải trả khi thêm slot:**
- **`-np 1` thắng rõ ràng** (trái dự đoán ban đầu): knee đạt **0.14 req/s**, goodput max **0.181 req/s**, và `ITL p50` giữ phẳng ở **58–63 ms** (`ITL p95` chỉ `62–82 ms`, luôn cách rất xa ngưỡng 150 ms).
- **`-np 2`** hạ knee xuống còn **0.08 req/s** và goodput max tụt còn **0.122 req/s**: trên CPU i5-1235U đã bão hòa băng thông bộ nhớ và 4 luồng decode ngay ở 1 slot, việc chạy song song 2 slot gần như không tăng năng lực xử lý tối đa (`0.297 → 0.311 req/s`), nhưng làm **`ITL p50` tăng hơn gấp đôi (`69 → 137 ms`)**, `ITL p95` chạm `140–179 ms` (vỡ SLO ITL ở mức tải ≥ 0.22 req/s) và làm chậm cả TTFT (`4.49 s → 5.89 s` ở `0.14 req/s`).
- **`-np 3`** không đạt SLO ngay từ `0.08 req/s` (`p95 TTFT = 10.43 s`, `ITL p50 = 135 ms`, `ITL p95 = 373 ms`; điểm `3.80 s` tại `0.14 req/s` chỉ là dao động ngẫu nhiên sau khi đã trượt nên không được tính làm knee). Với `~1.32 GiB` trọng số + KV trên máy 8 GB RAM, ngay cả 1 request chạy một mình cũng chậm từ `2.88 s` lên `3.91 s`, và ở `0.32 req/s` goodput rơi về **`0.000 req/s`** (`ITL p50 = 257 ms`).

![Knee](../results/sweep.svg)

## Giới hạn

1. **Model nhỏ hơn đề bài (`Qwen3-0.6B` thay vì `Qwen3-8B`):** Do laptop chỉ có 8 GB RAM, ổ D trống 6,4 GB và không có file `Qwen3-8B-base.kld` rời, toàn bộ phép đo dùng `Qwen3-0.6B` (`--tier smoke`). Kết quả `Q4_K_M` trượt gate ở 0,6B không thể suy thẳng sang 8B (model lớn thường chịu lượng tử hóa 4-bit tốt hơn nhiều), và knee tuyệt đối trên 8B sẽ thấp hơn nhiều lần.
2. **Hạn chế phần cứng và nhiễu môi trường:** Chạy thuần CPU trên laptop mỏng nhẹ 15W (`i5-1235U`, không GPU rời) trong khi Windows 11 và IDE chiếm sẵn ~7 GB trên tổng 8 GB RAM nên dễ chịu ảnh hưởng xung nhiệt (thermal throttling) và không thể đo `-np 4` (`~1.56 GiB` sẽ tràn sang SSD pagefile tương tự thí nghiệm `f16` KV ở `-np 2`).
3. **Chênh lệch cấu hình giữa các task:** Task 4 bật KV cache `q8_0` (`-ctk q8_0 -ctv q8_0 -fa on`) để tránh tràn RAM khi tăng `-np`, trong khi Cửa 1 (KLD) và Cửa 3 ở Task 3 đo với KV mặc định `f16`. Trước khi đưa vào vận hành thật, cần chạy lại chất lượng gate với đúng KV `q8_0`. Ngoài ra Task 2 chạy trên `Q4_K_M` với `-t 4` (không tách `-tb 10`) nên TTFT tuyệt đối của A (`2388 ms`) cao hơn mức `0.95–1.30 s` ở Task 4.
4. **Cỡ mẫu đo nhỏ:** Mỗi mức rate trong Task 4 chỉ có `n = 20` request nên `p95` là giá trị lớn thứ 19/20, rất nhạy với 1–2 mẫu ngoại lai (thể hiện rõ ở điểm răng cưa `0.14 req/s` của `-np 3`). Tập KLD chỉ gồm 8 chunk × 512 token văn bản LogiX tự sinh và Cửa 3 chỉ có 30 câu tiếng Việt (đủ phát hiện chênh lớn như 17/30 vs 22/30 nhưng không đủ phân biệt sai khác ±1 câu).
5. **Chưa đo Cửa 2 (context dài):** Thí nghiệm needle-in-a-haystack ở độ dài 16k/32k (tùy chọn trong lab) chưa được thực hiện; trước khi ship thật cần bổ sung Cửa 2 cho `Q8_0` kết hợp KV `q8_0`.
