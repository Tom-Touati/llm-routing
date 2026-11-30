# Fresh test 3 (more training data)

Pre-registered in reports/prereg_scale.md. Train 15628, test 5731, B=2000.

**Primary (fine_resid_knn vs topic_trained): +0.0085 [+0.0053, +0.0117] -> beats topic routing.**

| family | vs topic_trained | vs topic + kNN lengths | vs no routing |
|---|---|---|---|
| no_routing | -0.0029 [-0.0053, -0.0002] | -0.0043 [-0.0070, -0.0012] | +0.0000 [+0.0000, +0.0000] |
| topic_trained | +0.0000 [+0.0000, +0.0000] | -0.0014 [-0.0028, +0.0000] | +0.0029 [+0.0002, +0.0053] |
| topic_trained_knnlen | +0.0014 [-0.0000, +0.0028] | +0.0000 [+0.0000, +0.0000] | +0.0043 [+0.0012, +0.0070] |
| topic_trained_ridgelen | +0.0044 [+0.0029, +0.0060] | +0.0030 [+0.0019, +0.0041] | +0.0073 [+0.0043, +0.0101] |
| fine_topic | +0.0043 [+0.0020, +0.0066] | +0.0029 [+0.0001, +0.0056] | +0.0072 [+0.0047, +0.0094] |
| fine_resid_knn | +0.0085 [+0.0053, +0.0117] | +0.0071 [+0.0040, +0.0104] | +0.0114 [+0.0080, +0.0143] |
| fine_resid_knn_ridgelen | +0.0109 [+0.0077, +0.0142] | +0.0095 [+0.0062, +0.0129] | +0.0138 [+0.0104, +0.0168] |
| cluster | +0.0049 [+0.0026, +0.0071] | +0.0035 [+0.0014, +0.0055] | +0.0078 [+0.0054, +0.0097] |
| qa_resid_aw1_dens | +0.0058 [+0.0034, +0.0083] | +0.0044 [+0.0020, +0.0069] | +0.0087 [+0.0062, +0.0110] |

Learning curve (gain vs topic_trained on fresh test 3):

- wave 1 (n=2886): fine_resid_knn -0.0056, fine_resid_knn_ridgelen -0.0050
- + wave 2 (n=6886): fine_resid_knn +0.0062, fine_resid_knn_ridgelen +0.0083
- + wave-3 train (n=15628): fine_resid_knn +0.0085, fine_resid_knn_ridgelen +0.0109

| family | Gain@Best | CostSave | APGR | CPT(80%) | R1 vs heaviest | R2 vs cheapest satisfactory | R3 latency vs it |
|---|---|---|---|---|---|---|---|
| no_routing | +0.3% | 2.0% | 0.686 | 0.55 | 1.000 | 0.845 | 2.970 |
| topic_trained | +0.2% | 4.3% | 0.712 | 0.56 | 0.995 | 0.840 | 2.900 |
| topic_trained_knnlen | +0.2% | 8.9% | 0.721 | 0.53 | 0.995 | 0.840 | 2.900 |
| topic_trained_ridgelen | +0.3% | 10.5% | 0.739 | 0.50 | 0.995 | 0.840 | 2.900 |
| fine_topic | +1.2% | 12.0% | 0.727 | 0.52 | 1.002 | 0.846 | 2.913 |
| fine_resid_knn | +2.1% | 10.6% | 0.751 | 0.45 | 1.003 | 0.847 | 2.887 |
| fine_resid_knn_ridgelen | +2.1% | 12.9% | 0.766 | 0.43 | 1.003 | 0.847 | 2.887 |
| cluster | +0.6% | 6.1% | 0.731 | 0.52 | 1.000 | 0.845 | 2.964 |
| qa_resid_aw1_dens | +0.5% | 9.3% | 0.730 | 0.51 | 1.000 | 0.845 | 2.953 |
| oracle | +21.8% | 77.8% | 1.226 | 0.03 |  | |  |
