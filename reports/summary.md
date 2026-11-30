# Held-out evidence at a glance

* p < 0.05, ** p < 0.01 (two-sided). Gains are path AUC differences unless stated.

## Fresh test 3: new questions of known kinds (pre-registered, reports/prereg_scale.md)

not run: the third-wave labels were lost with the reclaimed GPU box before this test finished

## Seven public datasets never used (pre-registered, reports/prereg_ood.md)

train 6,886 questions, test 3,355; decision: **hurts**

| router | path AUC | vs topic routing | vs no routing |
|---|---|---|---|
| no_routing | 0.7634 | -0.0039** [-0.0057, -0.0023] |  |
| topic_trained | 0.7673 |  | +0.0039** [+0.0023, +0.0057] |
| topic_trained_knnlen | 0.7479 | -0.0194** [-0.0244, -0.0145] | -0.0154** [-0.0205, -0.0105] |
| topic_trained_ridgelen | 0.7511 | -0.0162** [-0.0214, -0.0110] | -0.0122** [-0.0174, -0.0071] |
| fine_topic | 0.7526 | -0.0147** [-0.0188, -0.0109] | -0.0107** [-0.0150, -0.0067] |
| fine_resid_knn | 0.7401 | -0.0272** [-0.0339, -0.0215] | -0.0232** [-0.0300, -0.0173] |
| fine_resid_knn_ridgelen | 0.7447 | -0.0226** [-0.0287, -0.0167] | -0.0187** [-0.0250, -0.0125] |
| cluster | 0.7400 | -0.0273** [-0.0342, -0.0218] | -0.0234** [-0.0304, -0.0177] |
| qa_resid_aw1_dens | 0.7437 | -0.0236** [-0.0295, -0.0181] | -0.0197** [-0.0258, -0.0139] |

## Shipped system, ablations and baselines on the second-wave fresh test (reports/ablations/results.md)

| group | variant | path AUC | vs shipped |
|---|---|---|---|
| shipped | **shipped system** | 0.6077 |  |
| ablation | topic table instead of clusters | 0.6048 | -0.0030* [-0.0056, -0.0005] |
| ablation | 16 clusters instead of 32 | 0.6099 | +0.0022 [-0.0008, +0.0053] |
| ablation | no shrinkage toward the topic table | 0.6078 | +0.0000 [-0.0006, +0.0007] |
| ablation | no out-of-distribution guard | 0.6078 | +0.0001 [-0.0005, +0.0008] |
| ablation | lengths: per-model median (no kNN) | 0.6057 | -0.0021* [-0.0042, -0.0001] |
| ablation | lengths: ridge regression | 0.6100 | +0.0023* [+0.0005, +0.0040] |
| ablation | no hallucination penalty | 0.6082 | +0.0004 [-0.0023, +0.0032] |
| ablation | no unfamiliar-question gate | 0.6071 | -0.0006 [-0.0024, +0.0008] |
| ablation | gate fallback: topic without difficulty | 0.6080 | +0.0002 [-0.0001, +0.0005] |
| ablation | gate: no caution premium (x1.0) | 0.6076 | -0.0001 [-0.0013, +0.0010] |
| ablation | gate: caution premium x1.5 | 0.6073 | -0.0005 [-0.0015, +0.0005] |
| ablation | gate: send flagged questions to Qwen3-4B | 0.6052 | -0.0026* [-0.0053, -0.0001] |
| ablation | gate flags 20% of familiar questions | 0.6089 | +0.0011 [-0.0005, +0.0032] |
| ablation | router trained on wave 1 only | 0.6068 | -0.0010 [-0.0031, +0.0012] |
| baseline | topic routing (basic router) | 0.6029 | -0.0048 [-0.0101, +0.0002] |
| baseline | no routing (best single model per budget) | 0.6043 | -0.0034 [-0.0095, +0.0025] |
| reference | oracle (hindsight) | 0.7779 | +0.1702** [+0.1549, +0.1838] |

## Shipped system, ablations and baselines on the seven never-used datasets (reports/ablations_ood/results.md)

| group | variant | path AUC | vs shipped |
|---|---|---|---|
| shipped | **shipped system** | 0.7537 |  |
| ablation | topic table instead of clusters | 0.7504 | -0.0033** [-0.0059, -0.0016] |
| ablation | 16 clusters instead of 32 | 0.7535 | -0.0002 [-0.0015, +0.0014] |
| ablation | no shrinkage toward the topic table | 0.7538 | +0.0001 [-0.0002, +0.0002] |
| ablation | no out-of-distribution guard | 0.7532 | -0.0005* [-0.0012, -0.0001] |
| ablation | lengths: per-model median (no kNN) | 0.7561 | +0.0023** [+0.0007, +0.0040] |
| ablation | lengths: ridge regression | 0.7544 | +0.0006 [-0.0009, +0.0022] |
| ablation | no hallucination penalty | 0.7552 | +0.0015* [+0.0005, +0.0026] |
| ablation | no unfamiliar-question gate | 0.7216 | -0.0321** [-0.0383, -0.0242] |
| ablation | gate fallback: topic without difficulty | 0.7539 | +0.0002 [-0.0002, +0.0006] |
| ablation | gate: no caution premium (x1.0) | 0.7532 | -0.0005 [-0.0019, +0.0018] |
| ablation | gate: caution premium x1.5 | 0.7519 | -0.0018** [-0.0032, -0.0005] |
| ablation | gate: send flagged questions to Qwen3-4B | 0.7561 | +0.0024 [-0.0012, +0.0057] |
| ablation | gate flags 20% of familiar questions | 0.7613 | +0.0076** [+0.0043, +0.0112] |
| ablation | router trained on wave 1 only | 0.7523 | -0.0015 [-0.0032, +0.0002] |
| baseline | topic routing (basic router) | 0.7677 | +0.0139** [+0.0091, +0.0191] |
| baseline | no routing (best single model per budget) | 0.7646 | +0.0109** [+0.0059, +0.0163] |
| reference | oracle (hindsight) | 0.9021 | +0.1484** [+0.1389, +0.1577] |

