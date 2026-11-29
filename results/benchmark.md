# Injection-recovery benchmark (synthetic data)

Train fields: 400, test fields: 150, frames per field: 8, field size: 128 px.

Completeness is binned by the mover's expected stacked SNR (per-frame SNR x sqrt(T)).
Movers below about 5 are invisible in single frames and marginal even when stacked.

| Method | FP / field | Overall | SNR 0-4 | SNR 4-6 | SNR 6-8 | SNR 8-10 | SNR 10-14 | SNR 14-100 |
|---|---|---|---|---|---|---|---|---|
| SNR >= 5 (no CNN) | 7.68 | 0.72 | 0.04 | 0.41 | 0.74 | 0.91 | 0.83 | 0.90 |
| SNR >= 6 (no CNN) | 0.67 | 0.67 | 0.00 | 0.20 | 0.67 | 0.90 | 0.82 | 0.90 |
| SNR >= 7 (no CNN) | 0.05 | 0.60 | 0.00 | 0.07 | 0.43 | 0.86 | 0.82 | 0.90 |
| SNR >= 4 + CNN p >= 0.5 | 2.99 | 0.72 | 0.02 | 0.43 | 0.74 | 0.91 | 0.83 | 0.90 |
| SNR >= 4 + CNN p >= 0.9 | 0.28 | 0.68 | 0.00 | 0.26 | 0.68 | 0.90 | 0.83 | 0.90 |
| SNR >= 4 + CNN p >= 0.98 | 0.03 | 0.61 | 0.00 | 0.07 | 0.45 | 0.86 | 0.82 | 0.90 |

Injected movers per bin: [47, 88, 93, 77, 169, 126]
