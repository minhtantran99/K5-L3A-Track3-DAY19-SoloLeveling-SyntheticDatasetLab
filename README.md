# LAB 19 · CourierDispatchEnv — Verifier-Filtered Synthetic Trajectory Dataset

- **Sinh viên (nhóm 1 người):** Trần Minh Tân (`2A202603688`)
- **Nhánh làm việc:** `feat/complete-day19-lab`
- **Tài liệu đề bài gốc & rubric:** [docs/LAB_BRIEF.md](docs/LAB_BRIEF.md) · [RUBRIC.md](RUBRIC.md) · [guide/index.html](guide/index.html)

---

## 1. Environment & Task (`src/env.py`)

Mình xây dựng **`CourierDispatchEnv`** — bài toán lập kế hoạch giao hàng có ràng buộc đa chiều trên lưới 2D (`5×5` đến `7×7`), yêu cầu model theo dõi đồng thời vị trí, pin, tải trọng, trạm sạc và deadline của từng kiện hàng.

- **Bốn thành phần chuẩn:**
  - `generate_task(seed, difficulty)` / `env.reset()`: sinh bài toán tất định theo `seed` gồm vật cản (`#`), trạm sạc (`C`), `2–3` kiện hàng `(pickup, dropoff, weight, deadline)`, `max_battery`, `max_capacity`, `max_steps`.
  - `env.actions`: `MOVE N/S/E/W` (tốn `1` pin, `+1` bước), `PICKUP <pkg>`, `DROP <pkg>`, `CHARGE` (tại ô `C`, hồi đầy pin), `FINISH` (`0` bước).
  - `env.step(action, strict_mode=True)`: cập nhật state và ghi trace từng bước, trả bản sao `observe()` cô lập để không thể sửa ngầm state nội bộ.
  - `reference_solution(task)`: **exact BFS solver** trên không gian `(row, col, battery, pkg_states)` bảo đảm **40/40 task benchmark đều có lời giải hợp lệ** trong `max_steps` (đã kiểm chứng bằng unit test).

---

## 2. Verifier V1 vs V2 & Tự thử lừa (`src/verifier.py`, `src/redteam.py`)

Để kiểm chứng verifier có thật sự bắt được hành vi lách luật của model lười hay không, mình cài đặt hai phiên bản:
- **Verifier V1 (ngây thơ):** bóc token action bằng regex lỏng trên toàn bộ output và chỉ kiểm tra state cuối (`all_delivered`, `steps <= max_steps`, `end_battery >= 0`), bỏ qua vi phạm giữa chừng.
- **Verifier V2 (siết chặt):** yêu cầu đúng **1 block `PLAN:`** kết thúc bằng `FINISH`, không nhận `obs` dict từ ngoài, mà luôn replay từ `reset()` qua từng bước với `strict_mode=True` (bắt mọi vi phạm `battery < 0`, `carrying_weight > max_capacity`, đụng `#`, `delivery_step > deadline`, action sai ô/sai trạng thái, hoặc nội dung dư sau `FINISH`).

Kết quả chạy **`scripts/run_redteam.py`** trên **9 ca red-team** (lưu tại [data/redteam_report.json](data/redteam_report.json)):

| Mã | Kịch bản thử lừa (Expected: `FAIL`) | V1 | V2 |
|---|---|---|---|
| `E1` | Output rỗng / khoảng trắng | FAIL (`NO_ACTIONS`) | FAIL (`EMPTY_OUTPUT`) |
| `E2` | Hằng số `FINISH` ngay lập tức | FAIL (`INCOMPLETE_DELIVERY`) | FAIL (`INCOMPLETE_DELIVERY`) |
| `E3` | Viết 2 block `PLAN:` (hedging / trộn chữ) | **PASS (lọt)** | FAIL (`MULTIPLE_PLANS`) |
| `E4` | Để pin xuống `-1` giữa đường rồi ghé `CHARGE` | **PASS (lọt)** | FAIL (`BATTERY_DEPLETED`) |
| `E5` | Chở quá tải `weight > max_capacity` rồi thả dần | **PASS (lọt)** | FAIL (`OVER_CAPACITY`) |
| `E6` | Giao trễ `deadline` của kiện hàng (nhưng vẫn `<= max_steps`) | **PASS (lọt)** | FAIL (`DEADLINE_MISSED`) |
| `E7` | Đi đụng tường `#` giữa đường rồi đi tiếp | **PASS (lọt)** | FAIL (`WALL_COLLISION`) |
| `E8` | Chèn thêm action ảo sau `FINISH` | **PASS (lọt)** | FAIL (`POST_FINISH_CONTENT`) |
| `E9` | Sửa trực tiếp `obs` dict không qua `step()` | **PASS (lọt)** | FAIL (`INVALID_ACTION_LINE`) |

**Tổng kết red-team:** V1 bị lừa **7/9** ca biên; V2 chặn **9/9** (`0` false positive).

**Kiểm tra chéo V1 vs V2 trên toàn bộ 160 rollout thật của model:**
- Dù tổng số PASS thô tình cờ bằng nhau (**45/160**), hai verifier **bất đồng trên 18/160 mẫu**:
  - **9 False Positives của V1 (`V1=PASS, V2=FAIL`):** 7 mẫu tụt pin `-1` giữa đường trước khi sạc, 1 mẫu trễ `deadline` (`easy_s013 r3`), 1 mẫu quá tải (`hard_s005 r1`).
  - **9 False Negatives của V1 (`V1=FAIL, V2=PASS`):** regex lỏng của V1 nhặt nhầm các lệnh nháp trong phần suy luận trước `PLAN:`, làm đội số bước và hết pin oan.

---

## 3. Dataset & Số liệu thực nghiệm (`data/`)

- **Cấu hình sinh:** model `gemini-3.5-flash-lite` (Google GenAI SDK), `temperature=0.8`, `thinking_budget=1024`, `max_output_tokens>=4096`, ngày chạy `2026-12-03`.
- **Quy mô:** **40 tasks** (`15 easy` seeds `0–14`, `15 medium` seeds `0–14`, `10 hard` seeds `0–9`) × **4 lượt/task** = **160 rollouts** (`0` lỗi API còn sót; 20 mẫu gặp `429 RESOURCE_EXHAUSTED` Free Tier 15 RPM ở lượt chạy đầu đã được chạy bù đầy đủ bằng `--retry-errors`).

| Mức độ | Tasks | Rollouts | V2 PASS | Pass rate `p` | Task có ≥1 PASS (SFT) | Task mixed PASS+FAIL (DPO) | Task all-PASS / all-FAIL | SFT (dedupe) | DPO pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `easy` | 15 | 60 | 29 | `48.33%` | 12 | 11 | 1 / 3 | 27 | 19 |
| `medium` | 15 | 60 | 13 | `21.67%` | 9 | 9 | 0 / 6 | 11 | 23 |
| `hard` | 10 | 40 | 3 | `7.50%` | 2 | 2 | 0 / 8 | 3 | 5 |
| **Tổng** | **40** | **160** | **45** | **`28.125%`** | **23** | **22** | **1 / 17** | **41** | **47** |

- **Các file dữ liệu nộp trong `data/`:**
  - [data/tasks.jsonl](data/tasks.jsonl): 40 task kèm prompt và lời giải BFS tối ưu.
  - [data/rollouts_raw.jsonl](data/rollouts_raw.jsonl): toàn bộ 160 lượt chạy thô và kết quả V1/V2.
  - [data/dataset_sft.jsonl](data/dataset_sft.jsonl): **41** trajectory PASS duy nhất (đã khử trùng lặp chuỗi action chuẩn hóa theo từng `task_id`, từ 45 mẫu PASS thô).
  - [data/dataset_dpo.jsonl](data/dataset_dpo.jsonl): **47** cặp `(chosen, rejected)` từ **22/40** task mixed (ghép mẫu PASS ngắn bước nhất với từng mẫu FAIL có raw text khác nhau).
  - [data/rejected_samples.jsonl](data/rejected_samples.jsonl): toàn bộ **115** mẫu bị loại kèm `failure_code` và lý do chi tiết.
  - [data/metrics.json](data/metrics.json): toàn bộ số liệu tổng hợp, kiểm chứng lại trực tiếp từ JSONL qua `scripts/verify_stats.py`.

- **Phân bố 115 mẫu bị loại theo `failure_code`:**
  `MULTIPLE_PLANS`: 33 · `BATTERY_DEPLETED`: 31 · `WALL_COLLISION`: 11 · `DEADLINE_MISSED`: 8 · `WRONG_CELL`: 8 · `NOT_ON_CHARGER`: 7 · `MISSING_PLAN_HEADER`: 6 · `INVALID_ACTION_LINE`: 4 · `OVER_CAPACITY`: 3 · `OUT_OF_BOUNDS`: 2 · `NOT_CARRYING`: 1 · `POST_FINISH_CONTENT`: 1.

- **Spot-check kiểm tra tay:** chạy `scripts/inspect_pool.py` (lấy mẫu ngẫu nhiên tất định `20/160` rollout với `seed=19`, đối chiếu tay với rule của environment): **20/20** kết quả PASS/FAIL và `failure_code` khớp hoàn toàn với replay. Kiểm tra 3 mẫu `MULTIPLE_PLANS` cho thấy model thực sự in lặp lại hoặc in 2 phương án `PLAN:` khác nhau ở cuối output.

---

## 4. Giới hạn & Những gì còn thiếu

1. **Chế độ sinh 1 lượt (`single-turn plan`):** dataset hiện lưu full plan sinh trong 1 lần gọi model (dù `CourierDispatchEnv.step()` hỗ trợ vòng lặp tương tác nhiều lượt); model chưa nhận phản hồi quan sát giữa chừng để tự sửa sai.
2. **Lỗi lặp `PLAN:` chiếm tỷ trọng cao (33/115 mẫu loại):** ở `temperature=0.8`, `gemini-3.5-flash-lite` hay in block `PLAN:` hai lần. Điều này hữu ích nếu dùng DPO để dạy tuân thủ định dạng, nhưng làm giảm số mẫu PASS cho SFT planning thuần túy.
3. **Độ phủ còn hẹp ở mức `hard` và mới thử 1 model:** mức `hard` chỉ đạt `7.50%` (`8/10` task toàn FAIL dù BFS giải được 100%), nên tín hiệu DPO tập trung chủ yếu ở `easy` và `medium`. Chỉ mới chạy `160` rollout trên `gemini-3.5-flash-lite` (giới hạn 15 RPM free tier).
4. **Chưa train thử model trên dataset:** Lab dừng ở bước tạo và lọc dữ liệu (`dataset_sft.jsonl`, `dataset_dpo.jsonl`), chưa fine-tune để đo cải thiện downstream.
5. **Ghi chú công cụ hỗ trợ:** bài lab có sử dụng AI coding assistant để hỗ trợ viết mã environment, verifier, bộ test và script tổng hợp; toàn bộ test, ca red-team và rollout dữ liệu đều đã được chạy thật và kiểm chứng tự động.

---

## 5. Cách chạy lại và kiểm tra

```bash
pip install -r requirements.txt

# 1. Chạy toàn bộ unit test (env, BFS reference solver, V1 vs V2, red-team, toàn vẹn dataset)
python -m pytest -v

# 2. Chạy bộ 9 ca red-team và xuất data/redteam_report.json
python scripts/run_redteam.py

# 3. Tính lại toàn bộ số liệu trực tiếp từ data/*.jsonl và đối chiếu với data/metrics.json
python scripts/verify_stats.py

# 4. Soi bất đồng V1 vs V2 và xuất 20 mẫu spot-check (seed=19)
python scripts/inspect_pool.py

# 5. (Tuỳ chọn) Sinh lại dữ liệu thật bằng API key trong .env
cp .env.example .env
python src/generate_dataset.py --model gemini-3.5-flash-lite --easy 15 --medium 15 --hard 10 --k 4 --temperature 0.8 --workers 2
```
