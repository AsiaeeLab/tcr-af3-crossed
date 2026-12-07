# Crossed comparisons reveal the strengths and limits of AlphaFold 3 for T-cell receptor specificity

| Analysis | Result |
|---|---|
| Repertoire | 153,711 same-HLA discordant tetrads. IMMREP23 corner-preserving refit P = 0.0625. |
| Functional CD69 | Two-way seq+global3 gain over seq3, +1.293 bits in Wang and +0.344 in Yang. |
| Yeast | 448 tetrads. Motif-holdout AUROC, 0.542 for seq3 and 0.698 for seq+F. |
| HLA-A*02:01 T-RAP | 120 corners, 60 paired receptors and 900 crossed tetrads. Top-ranked −PAE symmetrized AUROC 0.802 (95% CI 0.632–0.916). |
| Solution energetics | 46 cycles. System-holdout RMSE, 1.058 for the training mean and 0.997 kcal/mol for seq+local. |
| Paired coordinates | 24 pairs. Templates-OFF crystal and AF3 shifts minus their own wild-type shams, -0.761 and +0.116 Å. |
| Coordinate audits | 269 PDBs with IMGT alignments and 242 common PDBs across 6 predictors. |
