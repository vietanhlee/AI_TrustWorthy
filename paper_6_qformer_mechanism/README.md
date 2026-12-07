# Paper 6 (Hướng 3A): ViT Memory Distortion vs. Q-Former Query Collapse (BLIP-2 & InstructBLIP)

Thư mục nghiên cứu độc lập 100% (*self-contained*), phân tích cơ chế nút cổ chai 32-Query Q-Former:
- **Phẫu thuật nhân quả $2\times 2$** tại toàn bộ lớp cross-attention Q-Former ($M_{\text{ViT}} \times A_{\text{QF}}$, sai số tái tạo $< 10^{-4}$).
- **Động lực học Query**: Effective Rank / Query Rank Collapse, Winning-Query Turnover ở phép `max_q` ITC, Cross-Attention Spatial Hit Rate.
- **Cross-Task Telemetry Inversion (ITC vs. ITM vs. ITG/POPE/CHAIR)** + đối chứng BLIP-1 (không Q-Former) và InstructBLIP.

```powershell
.\paper_6_qformer_mechanism\run_all.ps1
g:\Edge_Sec\.venv\Scripts\python.exe -m pytest paper_6_qformer_mechanism\tests -v
```
