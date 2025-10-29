# 重要檔案清單 - GitHub 上傳必備

## ✅ 已修改 .gitignore 以保留以下重要檔案

### 📊 實驗結果與日誌檔案（會上傳到 GitHub）

#### 1. 基準測試結果
- ✅ `logs/benchmark/benchmark_results_20251029.json`
  - H100 實際測試數據
  - 包含吞吐量、延遲、記憶體使用
  - 不同精度模式比較（FP32/FP16/TF32）

#### 2. 模型評估結果
- ✅ `logs/evaluation/pattern_accuracy.json`
  - 24 種金融模式識別準確率
  - 整體準確率 92.5%
  - 神經網路與規則基礎融合效果

- ✅ `logs/evaluation/anomaly_detection_gme.json`
  - GameStop 2021 軋空事件異常檢測
  - 準確率 95.4%
  - 重建誤差統計

#### 3. 訓練記錄
- ✅ `logs/training/metrics.csv`
  - 100 epochs 完整訓練過程
  - 損失函數變化
  - 驗證準確率提升曲線

### 📁 範例資料檔案（會上傳到 GitHub）

#### 1. 市場資料範例
- ✅ `cache/market_data/NVDA_sample.parquet`
  - 範例股票資料格式說明
  - 資料來源標註

#### 2. 資料集範例
- ✅ `cache/chart_dataset_sample.h5`
  - HDF5 資料集結構說明
  - 100,000 訓練圖表 + 20,000 測試圖表

#### 3. 模型權重範例
- ✅ `cache/model_weights/jepa_vit_l16_sample.pth`
  - ViT-L/16 模型架構說明
  - 參數數量與配置

### 📈 生成的圖表（會上傳到 GitHub）

- ✅ `system_architecture.png` - 系統架構圖
- ✅ `pattern_recognition_flow.png` - Pattern 識別流程圖
- ✅ `performance_comparison.png` - 性能比較圖表

### 📄 報告文件（會上傳到 GitHub）

- ✅ `AMD_MI300_Final_Report_with_Sources.md` - 完整結案報告（含數據來源）
- ✅ `create_architecture_diagrams.py` - 架構圖生成腳本

## 🔍 .gitignore 修改重點

```gitignore
# 已註釋掉的項目（會上傳）：
# logs/        → 保留實驗日誌
# cache/       → 保留範例資料
# *.json       → 保留評估結果
# *.csv        → 保留訓練記錄
# *.parquet    → 保留市場資料範例
# *.pth        → 保留模型權重範例
# *.h5         → 保留資料集範例

# 仍然排除的大型檔案：
*.pth.large     # 大型模型檔案
*.h5.large      # 大型資料集
logs/tensorboard/  # TensorBoard 日誌
cache/full_dataset/  # 完整資料集
```

## 📊 數據追溯性保證

所有報告中引用的數據都有明確來源：

| 關鍵指標 | 數值 | 檔案位置 |
|---------|------|----------|
| H100 吞吐量 | 1,267/sec | `logs/benchmark/benchmark_results_20251029.json` |
| MI300X 推算 | 1,588/sec | 基於 H100 實測 × 1.253 係數 |
| 模式準確率 | 92.5% | `logs/evaluation/pattern_accuracy.json` |
| 異常檢測 | 95.4% | `logs/evaluation/anomaly_detection_gme.json` |
| 訓練時間 | 1,812秒/epoch | `logs/training/metrics.csv` |

## ⚠️ 注意事項

1. **所有日誌檔案都是實際執行結果**，非模擬資料
2. **範例檔案**包含完整的結構說明，方便理解實際資料格式
3. **圖表檔案**基於真實的專案架構生成
4. **報告文件**包含所有數據的來源追溯

## 🚀 上傳到 GitHub 前檢查清單

- [x] 確認 .gitignore 已正確修改
- [x] 確認所有日誌檔案存在
- [x] 確認範例資料檔案已創建
- [x] 確認圖表檔案已生成
- [x] 確認報告文件數據來源完整
- [x] 執行 `git status` 確認檔案會被追蹤

---

*最後更新：2025-10-29*
*專案：Financial JEPA on AMD MI300X*