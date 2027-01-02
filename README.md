

## Empirical Answers to Thesis Research Questions (RQ1–RQ6)

| Research Question | Empirical Finding & Evidence |
| :--- | :--- |
| **RQ1: Strongest Individual Model** | **TF-IDF Content-Based** outperforms all other individual models, reaching **`NDCG@10 ≈ 0.0139`** on returning shoppers (**10× higher** than SVD Collaborative Filtering at `0.0013`) and **17× wider catalog coverage** than Popularity (`0.000856` vs. `0.000050`). |
| **RQ2: Hybrid vs. Individual Models** | **Tier-Aware Weighted Hybrid** delivers the strongest overall balance—matching top accuracy (`NDCG@10 = 0.006985` overall, `0.0139` warm) and coverage while serving **2.7× faster** than standalone Content-Based (`15.95 ms` vs. `43.04 ms`) and achieving **+50.3% validation lift** over Popularity/CF. |
| **RQ3: Interaction-Weighting Strategies** | Intent-tiered implicit weighting (`view = 1.0`, `addtocart = 3.0`, `transaction = 5.0` with temporal decay) prioritizes high-intent purchase and cart signals over passive browsing noise. |
| **RQ4: Limited-History & Cold-Start Users** | Under **99.9996% sparsity (~95% cold-start)**, all models tie at `0` events (`Popularity fallback`), while **low-history shoppers (`1–5` events)** jump **14×–20× in accuracy** (`NDCG@10 ≈ 0.0104–0.0139`) under TF-IDF Content-Based and Weighted Hybrid. |
| **RQ5: Accuracy vs. Coverage, Diversity & Latency** | Popularity is fastest (`13.0 ms`) but locks users into bestsellers (`0%` long-tail share); Weighted Hybrid achieves the optimal trade-off (**top accuracy, `36.76%` long-tail share across `648` niche items, `15.95 ms` latency**). |
| **RQ6: LightGBM LTR vs. Weighted Blending** | Heuristic **RRF + Dynamic Tier Routing** outperforms LightGBM Learning-to-Rank by **~7× on held-out test `NDCG@10`** (`0.006985` vs. `0.00100`) and runs **24× faster** (`15.95 ms` vs. `385.5 ms`), as supervised trees overfit when ~95% of test visitors lack historical interaction features. |

