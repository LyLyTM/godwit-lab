# godwit-lab

Mô hình điều khiển hữu hạn **chính xác** (số hữu tỉ `Fraction`, thư viện
chuẩn thuần) của cơ chế "đốt trọng số để lấy chỗ cho KV cache" trong một lần
sinh duy nhất, tự hình thức hoá từ abstract của bài
[Godwit: Burning Model Weights for KV Cache During a Single Generation](https://arxiv.org/abs/2612.40182)
(Hossein Jamali, Frederick C. Harris Jr, arXiv:2612.40182, nộp 24/12/2026).

> Chỉ đọc abstract. Checkpoint lồng nhau thật, chi tiết DP gốc và số liệu
> accuracy của bài báo **không** được tái lập ở đây. Mọi con số dưới đây là
> của mô hình nhỏ tự định nghĩa trong repo này.

## Mô hình

- `L` mức cấu hình lồng nhau, mức 0 lớn nhất: trọng số `W[l]` giảm dần,
  chất lượng mỗi token `q[l]` không tăng theo mức. Đốt = chuyển lên mức cao
  hơn, **không đảo ngược** trong một lần sinh.
- Ràng buộc bộ nhớ tại bước sinh `t`: `W[c_t] + batch·κ·(prompt + t) ≤ M`,
  với `κ` là chi phí KV cache của một token cho một sequence.
- Chính sách: DP tối ưu exact, đốt-muộn-nhất (chỉ đốt khi bộ nhớ ép),
  đốt-ngay (mức nhỏ nhất vừa cả horizon từ đầu), không-đốt, và baseline
  eviction (không đốt, cache bị giới hạn `E = ⌊(M−W[0])/(batch·κ)⌋` token,
  chất lượng suy giảm `(E/(prompt+t))^γ`, γ ∈ {1, 2} — mô hình tự định
  nghĩa, không phải SnapKV/StreamingLLM).
- Ba ma sát bật/tắt được, đều là lựa chọn mô hình hoá ghi rõ:
  phạt cache ngoại lai `δ` (mức hiện tại nhỏ hơn mức đã viết prompt cache),
  chi phí recopy `λ` mỗi token cache khi đổi mức, và phân mảnh `η` (chỉ một
  phần bộ nhớ giải phóng dùng được cho cache).

Chạy: `python3 -m unittest discover -s tests` (15 test) và
`python3 -m benchmarks.bench` (10 bảng, ~4 giây).

## Phát hiện chính (mô hình cơ sở W=(64,48,32,16), q=(1,3/4,1/2,1/4))

1. **Kéo dài horizon là số học thuần**: đốt tới mức nhỏ nhất kéo dài đúng
   `ΔW/(batch·κ)` token (48 token ở batch 1, κ=1), tỉ lệ nghịch với batch,
   tỉ lệ thuận với `η`. Khớp dạng khẳng định "kéo dài đúng như số học dự
   đoán" trong abstract.
2. **Không ma sát thì lịch đốt bị ép duy nhất**: đốt-muộn-nhất là lịch tối
   thiểu theo từng điểm trong mọi lịch khả thi, nên bằng DP exact trên toàn
   bộ census 35 vector chất lượng đơn điệu lưới phần tư và 248/248 instance
   ngẫu nhiên hoàn thành được. DP chỉ thật sự cần khi có ma sát.
3. **Phạt cache ngoại lai có ngưỡng sắc**: `δ* = 17/64`. Dưới ngưỡng, viết
   prompt bằng cấu hình lớn nhất rồi đốt muộn; trên ngưỡng, nên đốt trước
   một mức để prompt cache là "nội lai". Abstract báo không phát hiện chi
   phí accuracy (δ ≈ 0) — sâu trong vùng đốt-muộn của mô hình này.
4. **Chi phí recopy có ngưỡng sắc**: `λ* = 4/49` mỗi token cache. Vượt
   ngưỡng, lịch tối ưu bỏ qua hẳn mức giữa (một lần đốt lớn, một lần recopy).
   Điều kiện "cache lớn lên không cần recopy" trong abstract vì thế là
   điều kiện giữ được các mức trung gian.
5. **Đốt thắng eviction trong một cửa sổ, không đơn điệu**: census 35 vector
   chất lượng (M=80, E=16, T=24), tỉ lệ đốt thắng eviction γ=1 đạt đỉnh
   24/35 tại prompt/E = 1,5 rồi giảm 17/35 tại 2,5; tại prompt/E = 3 đốt
   không hoàn thành nổi nữa (prompt + horizon vượt chỗ của mức nhỏ nhất)
   trong khi eviction luôn hoàn thành với chất lượng suy giảm. Vùng "prompt
   gấp nhiều lần ngân sách eviction" của abstract cần prompt vẫn vừa cạnh
   trọng số đã đốt.
6. **Điều kiện batch là một cửa sổ theo ρ = batch·κ·prompt/ΔW**: ρ ≪ 1 cache
   vừa sẵn, đốt vô ích; ρ ~ 1 bộ nhớ ngữ cảnh comparable với ngân sách đốt
   được, đốt mới có ý nghĩa; ρ ≫ 1 prompt một mình đã phá vỡ cả model đã
   đốt. Đây là dạng cửa sổ của điều kiện batched-serving trong abstract.
7. **Phân mảnh giết horizon tuyến tính**: η = 1/2 làm horizon cơ sở T=48
   không hoàn thành được (max horizon 65 → 41). Điều kiện "mỗi mức đốt là
   một allocation không giữ trọng số" là điều kiện chịu lực.
8. **Không đảo ngược chỉ cắn qua ma sát**: horizon bất định mà δ=0 thì chính
   sách thích ứng bằng oracle clairvoyant exact (đốt-muộn không cần dự báo);
   δ=1/2 mở khoảng cách dự báo 0,375–1,875. Ngược lại, chọn mức prompt
   trước khi biết độ dài prompt (admission, P ∈ {16, 48}) có regret thật:
   đốt trước một mức là hedge tốt nhất (kỳ vọng 14,250 so oracle 16,375;
   mức 0 trượt admission ở prompt dài).
9. **Thêm mức lồng nhau lợi ích giảm dần mạnh**: DP 24,750 (L=2) → 33,750
   (L=3) → 36,500 (L=4) → 39,000 (L=9); đốt-ngay thua DP trung bình 6,523
   trên census ngẫu nhiên — lịch đốt quan trọng hơn số mức.

## English summary

Exact rational-arithmetic model of Godwit-style weight burning
(arXiv:2612.40182, abstract only; no checkpoints or accuracy numbers
reproduced). Nested levels with irreversible burning under
`W[c_t] + batch·κ·(prompt+t) ≤ M`, optimal DP vs latest-burn / burn-now /
eviction baselines, plus switchable frictions: foreign-cache penalty δ,
recopy cost λ, fragmentation η. Findings: horizon extension is exactly
`ΔW/(batch·κ)`; without friction latest-burn is pointwise minimal and
equals the DP on a full census; δ and λ each have exact thresholds
(17/64, 4/49) where the optimal schedule changes shape; burning beats
eviction only inside a window of prompt/eviction-budget ratio and of
`ρ = batch·κ·prompt/ΔW`; fragmentation scales the extension linearly;
irreversibility costs nothing under horizon uncertainty until δ > 0, but
prompt-length admission hedging has real regret. Standard library only;
15 tests, 10 benchmark tables.

## Giấy phép

MIT — xem `LICENSE`.
