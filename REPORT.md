# Nguyễn Mạnh Tường · 2A202603646 · Lab N20

Mọi số trong báo cáo lấy từ `runs/` (log train `results.csv`, `run.json`, `args.yaml`, số đo `eval_val.json`) và
từ output của notebook [`notebooks/n20_run_tuong.ipynb`](notebooks/n20_run_tuong.ipynb). Mọi lựa chọn (kỹ thuật,
model, seed đo test, ngưỡng) làm trên **val**; test đo một lần ở cuối.

## 1. Bài toán và dữ liệu

- **Dữ liệu:** `construction-ppe` của Ultralytics (ảnh công trường, 12 lớp, license **CC BY 4.0**), 1 000 ảnh, chia
  lại bằng `tools/prepare_data.py --source construction-ppe` thành **600 train / 200 val / 200 test** (seed 0).
- **Bài toán:** phát hiện người, xe nâng và đồ bảo hộ, gồm cả thuộc tính *thiếu* đồ bảo hộ (`no_helmet`, `no_goggle`,
  `no_gloves`, `no_boots`, `no_vest`). Metric chính **mAP50-95 trên val**, metric phụ **recall** (và mAP50).
- **Thống kê:** 8 872 / 2 994 / 2 997 box (train/val/test), khoảng 15 box mỗi ảnh. **67% box chiếm dưới 1% diện tích
  ảnh** (median 0.0046), tức phần lớn là vật nhỏ. Lớp hiếm nhất là `no_goggle` (202 box train, 68 box val).
- **Chia không rò rỉ:** tên ảnh (`source-<hash>`, `ultralytics-ppe-nov2026-<số>`) không có mã video hay buổi chụp, nên
  chia theo ảnh. Sau khi chia, tôi kiểm thêm ảnh gần trùng giữa các split bằng dHash 64 bit (ô 1b của notebook):
  - Ngưỡng Hamming ≤ 4 chỉ có **2 cặp khác split**, cùng trỏ vào một ảnh test (`test/source-3978…`). Ảnh này chụp
    **cùng camera cổng** với 2 ảnh train, khác người và khác đồ bảo hộ (hàng 1–2 của hình dưới).
  - Ở ngưỡng ≤ 8–10, số cặp khác split (7, 22) xấp xỉ số cặp cùng split (7, 20), đúng mức trùng ngẫu nhiên. Các cặp
    này là ảnh khác cảnh (hàng 3–4).
  - Tôi giữ nguyên cách chia và ghi 1/200 ảnh test này thành hạn chế ở mục 8.
- **Người dùng:** giám sát an toàn công trường, dùng model để cảnh báo người thiếu đồ bảo hộ. **Bỏ sót đắt hơn báo
  nhầm**: một vi phạm bị bỏ qua có thể thành tai nạn, còn một cảnh báo nhầm chỉ tốn vài giây xem lại.

![4 cặp ảnh khác split gần nhất theo dHash (trái | phải)](figures/leak_check_pairs.jpg)

## 2. Baseline

- **Cấu hình:** `yolo26n.pt` (pretrained COCO), 30 epoch, imgsz 640, batch 16, `cache=disk`, seed 0, lịch LR linear
  mặc định, `lrf=0.01`, warmup 3 epoch, weight decay 0.0005.
- **LR thật sự:** optimizer đặt tay là `optimizer=AdamW lr0=0.002`; log ghi
  `optimizer: AdamW(lr=0.002, momentum=0.937)`. Không dùng `auto`, vì `auto` bỏ qua `lr0`. Theo cột `lr/pg0` của
  `results.csv`, LR đạt **đỉnh thực tế 0.00185 ở epoch 3** (lịch linear đã giảm trong lúc warmup) rồi giảm tuyến
  tính xuống 0.000086 ở epoch 30.
- **Thiết bị:** Google Colab, Tesla T4. Python 3.13.16, torch 2.14.1+cu130, ultralytics 8.4.226. Mất **6.5 phút/run**
  (khoảng 11 giây/epoch, gồm cả val).
- **Kết quả `base_s0` trên val:** mAP50-95 **0.517**, mAP50 0.740, precision 0.854, recall 0.676. Precision và recall
  này là mp/mr của Ultralytics, tính tại ngưỡng có F1 trung bình tốt nhất.
- **Chạy lại được:** `base_s0` được train hai lần trên hai máy Colab khác nhau (phiên 1 bị mất kết nối, xem mục 8).
  Hai lần cho **mọi loss và mAP từng epoch trùng nhau**, chỉ khác cột thời gian, vì Ultralytics chạy với
  `deterministic=True`.

```bash
python tools/train.py --name base_s0 data=data/construction-ppe/data.yaml model=yolo26n.pt epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 cache=disk seed=0
python tools/evaluate.py runs/base_s0 --data data/construction-ppe/data.yaml --preview
```

## 3. Chẩn đoán

![Đường cong base_s0](runs/base_s0/n20_curves.png)

- **Không overfit:** train box loss giảm từ 1.70 xuống 1.17, val box loss giảm từ 1.85 xuống 1.11, và val loss không
  tăng trở lại ở epoch nào.
- **Chưa hội tụ:** mAP50-95 còn tăng +0.012 trong 7 epoch cuối, đạt tốt nhất ở epoch 29/30. Phần tăng cuối cùng chỉ
  đến khi LR đã giảm về gần 0, nên có thể do model chưa hội tụ hoặc do lịch LR.
- **Lỗi theo lớp (AP và recall từng lớp trên val, `runs/base_s0/eval_val_perclass.json`):** các lớp yếu nhất đều là
  **thuộc tính nhỏ ở mặt, đầu và tay**: `no_goggle` AP50-95 0.049 (recall 0.24), `no_helmet` 0.365 (recall 0.50),
  `no_gloves` 0.367 (recall 0.53). Trong khi đó `Person` đạt 0.792 (recall 0.92). Precision các lớp yếu vẫn
  0.55–0.90, nên lỗi chính là **bỏ sót**, không phải báo nhầm.
- **Ảnh lỗi trên val** (hình dưới, trái là nhãn, phải là dự đoán của `base_s0`):
  1. Một đống ống thép bị báo `no_helmet`, tức báo nhầm vật có hình dạng tròn như đầu người. Găng tay có thêm
     dự đoán `no_gloves` 0.3, tức lẫn giữa cặp lớp có/không.
  2. Cả hai nhãn `no_goggle` của người đứng giữa không có dự đoán nào. Đây là vật rất nhỏ (kính trên mặt) và thuộc
     lớp hiếm.

  ![Ảnh lỗi trên val của base_s0](figures/val_errors_base_s0.jpg)

**Ba giả thuyết kiểm được:**
- **H1, chưa hội tụ hoặc lịch LR chưa hợp:** lịch linear giảm LR ngay sau warmup, nên phần lớn thời gian model học ở
  LR thấp. Kiểm bằng WSD (giữ LR đỉnh lâu hơn với cùng ngân sách) và bằng 60 epoch.
- **H2, vật nhỏ mất chi tiết ở 640:** kiểm bằng `imgsz=800`.
- **H3, `yolo26n` quá nhỏ (underfit) cho 12 lớp tinh:** kiểm bằng `yolo26s`. Dấu hiệu là train loss còn cao và các
  lớp có/không dễ lẫn.

**Hai kỹ thuật trong menu không thử, vì chẩn đoán không ủng hộ:**
- **LP-FT:** val loss giảm đều ngay từ epoch 1, không có dấu hiệu fine-tune làm hỏng đặc trưng pretrained.
- **Augmentation độ sáng:** trong ảnh lỗi không có lỗi nào do ánh sáng.

## 4. Thí nghiệm

Mỗi kỹ thuật đổi **một** yếu tố so với `base`. Mọi run có chung `optimizer=AdamW lr0=0.002`, batch 16 và
`cache=disk`. Metric chính là **mAP50-95 trên val**, metric phụ là **recall trên val** (mr của Ultralytics). Cột phút
là thời gian train trên T4, lấy từ `run.json`.

| Run | Thay đổi so với baseline | Giả thuyết kiểm | Metric chính trên val (mAP50-95) | Metric phụ trên val (recall) | Phút | Kết luận |
|---|---|---|---:|---:|---:|---|
| base_s0 | — | — | 0.5167 | 0.676 | 6.46 | baseline |
| wsd_s0 | `--schedule wsd --decay 0.2` | H1: LR linear giảm quá sớm | 0.5200 | 0.680 | 6.24 | +0.003, không đáng kể (nhiễu seed của base khoảng 0.002) → bác bỏ |
| e60_s0 | `epochs=60` | H1: chưa hội tụ ở 30 epoch | 0.5351 | 0.703 | 11.54 | +0.018 nhưng tốn ×1.8 thời gian; 15 epoch cuối chỉ thêm +0.005 → ủng hộ một phần |
| img800_s0 | `imgsz=800` | H2: vật nhỏ mất chi tiết | 0.5405 | 0.697 | 7.99 | +0.024, tốn ×1.24 → ủng hộ |
| y26s_s0 | `model=yolo26s.pt` | H3: yolo26n underfit | 0.5731 | 0.732 | 7.36 | **+0.056**, tốn ×1.14 → ủng hộ mạnh, **chọn** |
| base_s1 | seed 1 | lặp baseline để ghép cặp | 0.5146 | 0.675 | 5.88 | — |
| base_s2 | seed 2 | lặp baseline để ghép cặp | 0.5160 | 0.664 | 5.94 | — |
| y26s_s1 | `model=yolo26s.pt`, seed 1 | xác nhận H3 | 0.5736 | 0.743 | 7.49 | hơn base_s1 +0.059 |
| y26s_s2 | `model=yolo26s.pt`, seed 2 | xác nhận H3 | 0.5647 | 0.720 | 7.42 | hơn base_s2 +0.049 |
| frac25_s0 | `fraction=0.25` (150 ảnh train) | learning curve | 0.2193 | 0.350 | 2.62 | thiếu dữ liệu nặng |
| frac50_s0 | `fraction=0.5` (300 ảnh train) | learning curve | 0.4710 | 0.625 | 3.68 | từ 300 lên 600 ảnh chỉ còn +0.046 |

**Đọc kết quả:**
- **`wsd` không giúp.** Theo hình dưới, trong giai đoạn giữ LR 0.002 (epoch 4–24), val loss của `wsd` dao động cao
  hơn base và mAP đi sau base. Toàn bộ phần tăng chỉ đến trong 6 epoch giảm LR cuối, và kết thúc ngang base. Với
  30 epoch, giữ LR cao lâu hơn không cho thêm gì, nên vấn đề không nằm ở hình dạng lịch LR.
- **`e60` có giúp, nhưng chậm:** gấp đôi epoch chỉ thêm +0.018. Model n đã gần chạm trần với cấu hình này.
- **`img800` giúp nhiều nhất ở các lớp nhỏ** (AP50-95 so với base): `no_helmet` 0.365 → 0.390, `no_boots` 0.482 →
  0.519, `gloves` 0.567 → 0.601, `helmet` 0.620 → 0.664. Riêng recall `no_goggle` không đổi (0.235).
- **`y26s` tốt hơn base ở cả 12 lớp:** `no_goggle` 0.049 → 0.115 (recall 0.24 → 0.36), `no_helmet` 0.365 → 0.418,
  `no_gloves` 0.367 → 0.417, `Person` 0.792 → 0.843. Train box loss cuối 1.00 so với 1.17, val box loss 0.96 so với
  1.11, tức model lớn hơn khớp tốt hơn cả train lẫn val, đúng với chẩn đoán underfit. Chi phí train chỉ +14%, nhưng
  inference trên T4 chậm hơn khoảng 2.4 lần (7.5–7.8 ms so với 3.2–3.3 ms/ảnh, theo dòng `Speed` khi val).
- **Learning curve (bonus):** 150 ảnh cho 0.219, 300 ảnh cho 0.471, 600 ảnh cho 0.517. Đường cong đã thoải. Thêm
  ảnh vẫn giúp nhưng ít hơn đổi model.
- **Tổng chi phí:** 72.6 phút GPU cho 11 run trong bảng, cộng khoảng 13 phút ở phiên 1 bị mất kết nối.

![Đường cong 5 cấu hình ở seed 0](figures/phaseA_curves.png)

| val mAP50-95 các cấu hình (seed 0) | Learning curve (base, seed 0) |
|---|---|
| ![](runs/val_bars.png) | ![](figures/learning_curve.png) |

## 5. So sánh công bằng

`y26s` (cấu hình chốt) so với `base`, ghép cặp theo seed 0, 1, 2. Cùng seed nghĩa là cùng thứ tự dữ liệu và cùng
augmentation, khác đúng một yếu tố là model. Output của `tools/compare.py`, lưu ở `runs/compare_base_vs_y26s_val_*.json`:

```text
metric: map50_95 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.5167  B 0.5731  B-A +0.0565
  seed 1:  A 0.5146  B 0.5736  B-A +0.0590
  seed 2:  A 0.5160  B 0.5647  B-A +0.0487
mean B-A +0.0547   [min, max] of 3 paired differences [+0.0487, +0.0590] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

metric: recall (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.6765  B 0.7318  B-A +0.0553
  seed 1:  A 0.6746  B 0.7426  B-A +0.0680
  seed 2:  A 0.6636  B 0.7203  B-A +0.0566
mean B-A +0.0600   [min, max] of 3 paired differences [+0.0553, +0.0680] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)

metric: map50 (val)   pairs: 3 seeds [0, 1, 2]
  seed 0:  A 0.7395  B 0.7866  B-A +0.0471
  seed 1:  A 0.7275  B 0.7912  B-A +0.0637
  seed 2:  A 0.7348  B 0.7844  B-A +0.0496
mean B-A +0.0535   [min, max] of 3 paired differences [+0.0471, +0.0637] (too few seeds for a CI)   sign-flip p = 0.250 (smallest possible with n=3: 0.250)
verdict: B better on every seed pair (few seeds: not proof; add seeds, then test once)
```

**Tôi tin kết quả đến đâu:**
- Khoảng min–max của hiệu ghép cặp **không cắt 0** ở cả ba metric: mAP50-95 [+0.049, +0.059], recall
  [+0.055, +0.068], mAP50 [+0.047, +0.064]. `y26s` hơn base ở mọi cặp, và mAP tăng **không phải đổi lấy recall**.
- Với 3 cặp, p nhỏ nhất có thể đạt là 0.25. Vì vậy đây là bằng chứng về **hướng và độ lớn ổn định**, chưa phải
  chứng minh thống kê. Cần ít nhất 5 cặp mới có CI bootstrap.
- Hiệu nhỏ nhất (+0.049) vẫn lớn hơn 20 lần độ dao động giữa các seed của base (0.5146–0.5167). Vì vậy tôi
  tin hướng này, chỉ chưa nói được chính xác độ lớn.
- Các kỹ thuật khác (`wsd`, `e60`, `img800`) chỉ có 1 seed. Kết luận về chúng ở mục 4 chỉ là chiều hướng.

Baseline: base
Cấu hình chốt: y26s

| val mAP50-95 theo seed | Đường cong base và y26s, 3 seed |
|---|---|
| ![](figures/seeds_bars.png) | ![](figures/seeds_curves.png) |

## 6. Ngưỡng

- **Chọn trên val** của run sẽ đo test, `y26s_s0`, bằng `tools/calibrate.py`. Precision và recall là trung bình
  12 lớp:

  | Quy tắc (val) | Ngưỡng | Precision | Recall |
  |---|---:|---:|---:|
  | F1 tốt nhất | 0.34 | 0.875 | 0.734 |
  | Mặc định thư viện | 0.25 | 0.827 | 0.754 |
  | **recall ≥ 0.78 (chốt)** | **0.150** | **0.742** | **0.780** |

- **Quy tắc chốt là recall ≥ 0.78.** Người dùng ở mục 1 là giám sát an toàn, nên bỏ sót đắt hơn báo nhầm. So với
  ngưỡng F1, hạ ngưỡng từ 0.34 xuống 0.15 đổi +4.6 điểm recall lấy −13 điểm precision, nhưng vẫn giữ khoảng 3/4
  cảnh báo là đúng. Hạ tiếp xuống 0.05 chỉ thêm recall lên 0.817 trong khi precision tụt còn 0.554, nên tôi dừng ở 0.15.
- **Quy tắc được chốt trước khi chạm test.** Cấu hình, run và ngưỡng đều nằm trong ô 8 của notebook, ghi
  `threshold.json` với `chosen.conf = 0.1502`. Hình `threshold.png` cho thấy precision, recall và F1 theo ngưỡng trên val.

![Ngưỡng trên val của y26s_s0](runs/y26s_s0/threshold.png)

## 7. Test (một lần)

- **Model và ngưỡng đo test:** `y26s_s0` với ngưỡng 0.1502 đã khoá trên val. Tôi đo run seed 0 vì đây chính là run
  đã dùng để chọn cấu hình ở Pha A, không chọn seed theo điểm.
- **Số lượt đo test theo `runs/TEST_LOG.txt`: 1 lần** (`2026-12-04 12:11:50  y26s_s0  threshold=0.1502`).

| `y26s_s0` | mAP50-95 | mAP50 | Precision @0.150 | Recall @0.150 |
|---|---:|---:|---:|---:|
| val | 0.5731 | 0.7866 | 0.742 | 0.780 |
| **test** | **0.5767** | **0.7921** | **0.736** | **0.792** |

- **Test và val gần như bằng nhau** (chênh dưới 0.012 ở mọi metric), test còn hơi cao hơn. Tôi giải thích như sau:
  - Val và test cùng nguồn, cùng phân phối lớp (2 994 và 2 997 box), và được chia ngẫu nhiên.
  - Hiện tượng "người thắng gặp may" (winner's curse) ở đây nhỏ: chỉ so 5 cấu hình, và khoảng cách của cấu hình
    thắng (+0.056) lớn hơn nhiều so với nhiễu giữa các seed.
  - Chênh lệch ±0.01 nằm trong mức dao động của một tập 200 ảnh.
- **Với người dùng:** ở ngưỡng 0.15, model bắt được khoảng 79% đối tượng, và khoảng 74% cảnh báo là đúng.

## 8. Hạn chế và bước tiếp

**Hạn chế:**
- **Ít seed:** chỉ `base` và `y26s` có 3 seed; `wsd`, `e60`, `img800` có 1 seed nên chỉ cho thấy chiều hướng.
  3 seed vẫn chưa đủ để có CI.
- **Val bị dùng nhiều lần:** cùng 200 ảnh val được dùng để chọn kỹ thuật, chọn model và chọn ngưỡng. Test sát val nên
  lần này không thấy độ lệch, nhưng số val không còn là ước lượng độc lập.
- **Recall trung bình che lớp yếu:** recall trung bình 12 lớp ở ngưỡng 0.15 nghe ổn, nhưng `no_goggle` trên val vẫn
  chỉ có recall 0.36 với `y26s` (AP50-95 0.115). Đây đúng là lớp người giám sát cần nhất. Một ngưỡng chung không phù
  hợp cho mọi lớp.
- **Một nguồn dữ liệu, chia theo ảnh:** có 1 ảnh test cùng camera cổng với 2 ảnh train (mục 1). 30 epoch cố định
  cho mọi run.
- **Learning curve không ngẫu nhiên:** `fraction` lấy N ảnh đầu theo thứ tự tên file, không phải mẫu ngẫu nhiên.
- **Phiên Colab 1 bị mất kết nối VS Code giữa run `e60_s0`** (khoảng epoch 6). Run dở không được dùng. Sau sự cố,
  notebook chuyển sang hàng đợi chạy nền: mọi run trong bảng là bản chạy trọn vẹn ở phiên 2. `base_s0` và `wsd_s0`
  của phiên 1 ra số trùng với phiên 2.

**Nếu có thêm 20 giờ GPU:**
1. Ghép `y26s` với `imgsz=800` và 60 epoch, vì cả ba đều cho thấy hướng tốt. Chạy theo kiểu sàng lọc rồi xác nhận,
   với ít nhất 5 seed để có CI bootstrap.
2. Chọn ngưỡng riêng cho từng lớp `no_*` trên val.
3. Thử chia ảnh thành tile để bắt vật nhỏ.

**Nếu có thêm 500 ảnh có nhãn:** ưu tiên ảnh có `no_goggle` và `no_helmet` (lớp hiếm và nhỏ), kèm ảnh có vật dễ
nhầm như ống thép. Đồng thời tách một tập val thứ hai để có ước lượng không bị chọn nhiều lần.

**Bonus, export ONNX** (chỉ đo trên val, cùng ngưỡng 0.150, lưu ở `runs/y26s_s0/eval_val_bench.json`):

| Cấu hình | mAP50-95 | mAP50 | Precision | Recall |
|---|---:|---:|---:|---:|
| ONNX | 0.5723 | 0.7841 | 0.742 | 0.775 |
| PyTorch | 0.5731 | 0.7866 | 0.742 | 0.780 |

- **Độ chính xác giữ nguyên:** ONNX gần như không đổi so với PyTorch (recall −0.005).
- **Tốc độ** (median ms/ảnh, batch 1, gồm tiền và hậu xử lý, 60 ảnh val sau 20 lần chạy khởi động):

  | Backend | Thiết bị | ms/ảnh |
  |---|---|---:|
  | PyTorch | GPU T4 | 11.8 |
  | PyTorch | CPU Colab (2 vCPU Xeon 2.0 GHz) | 191 |
  | ONNX Runtime | cùng CPU đó | 240 |

- **ONNX không nhanh hơn trên máy này.** Tôi chưa thử INT8.

## 9. Cách chạy lại

- **Thiết bị và phiên bản:** Google Colab Tesla T4, Python 3.13.16, torch 2.14.1+cu130, ultralytics 8.4.226,
  repo ở commit `e077e8a` của đề. Hai phiên Colab khác nhau cho cùng một số `base_s0`.
- **Cách 1, notebook:** mở [`notebooks/n20_run_tuong.ipynb`](notebooks/n20_run_tuong.ipynb) bằng kernel Colab T4 và
  bấm Run All. Notebook clone fork, chuẩn bị dữ liệu, chạy hàng đợi nền và in hồ sơ.
- **Cách 2, các lệnh tương đương** từ thư mục gốc của repo sạch:

```bash
pip install -r requirements.txt
python tools/prepare_data.py --source construction-ppe            # 600/200/200, seed 0
D=data/construction-ppe/data.yaml
C="data=$D model=yolo26n.pt epochs=30 imgsz=640 batch=16 optimizer=AdamW lr0=0.002 cache=disk"

# Pha A: baseline và 4 kỹ thuật, seed 0
python tools/train.py --name base_s0   $C seed=0
python tools/train.py --name wsd_s0    --schedule wsd --decay 0.2 $C seed=0
python tools/train.py --name e60_s0    $C epochs=60 seed=0
python tools/train.py --name img800_s0 $C imgsz=800 seed=0
python tools/train.py --name y26s_s0   $C model=yolo26s.pt seed=0

# Pha B: thêm seed và learning curve
for s in 1 2; do
  python tools/train.py --name base_s$s $C seed=$s
  python tools/train.py --name y26s_s$s $C model=yolo26s.pt seed=$s
done
python tools/train.py --name frac25_s0 $C fraction=0.25 seed=0
python tools/train.py --name frac50_s0 $C fraction=0.5 seed=0

# Đo val cho mọi run (base_s0 có thêm ảnh dự đoán trên val)
python tools/evaluate.py runs/base_s0 --data $D --preview
for r in wsd_s0 e60_s0 img800_s0 y26s_s0 base_s1 y26s_s1 base_s2 y26s_s2 frac25_s0 frac50_s0; do
  python tools/evaluate.py runs/$r --data $D
done

# So sánh ghép cặp, hình, ngưỡng trên val, test một lần
for m in map50_95 recall map50; do python tools/compare.py --a "runs/base_s*" --b "runs/y26s_s*" --metric $m; done
python tools/plots.py runs/base_s0
python tools/plots.py runs/base_s0 runs/wsd_s0 runs/e60_s0 runs/img800_s0 runs/y26s_s0 --out figures/phaseA_curves.png
python tools/plots.py runs/base_s0 runs/wsd_s0 runs/e60_s0 runs/img800_s0 runs/y26s_s0 --bars --out runs/val_bars.png
python tools/calibrate.py runs/y26s_s0 --rule recall --target 0.78
python tools/evaluate.py runs/y26s_s0 --data $D --split test --final --reuse
python verify.py
```

- **Phần còn lại trong notebook:** AP từng lớp (`eval_val_perclass.json`), kiểm dHash, learning curve và bonus ONNX
  nằm ở các ô 1b, 5, 7 và 9 của notebook.
