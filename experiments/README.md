# experiments/

獨立實驗腳本，不屬於主要產品流程（story engine / zone game）。

| 檔案 | 說明 |
|------|------|
| `pose_detector.py` | MediaPipe Pose 動作偵測（站立/舉手/蹲下），可獨立執行 |
| `zone_detector.py` | OpenCV 視窗區域繪製與偵測 demo |
| `hand_touch.py` | 手指觸碰虛擬物件，21 關節追蹤 |
| `mage_spell.py` | 法師魔法視覺特效（需由 launcher.py 啟動） |
| `morph_ball.py` | 互動球體（球體/液體雙模式） |
| `tutorial.py` | 手勢導引覆蓋層，被 mage_spell / morph_ball 引用 |
| `launcher.py` | 舊版 OpenCV 選單，用手掌懸停 1 秒選擇啟動 morph_ball 或 mage_spell |

## 執行方式

```bash
# 個別執行
python experiments/pose_detector.py --demo
python experiments/zone_detector.py --demo
python experiments/hand_touch.py

# 透過舊選單啟動
python experiments/launcher.py
```

這些腳本需要獨立安裝 Pillow：
```
pip install Pillow
```
