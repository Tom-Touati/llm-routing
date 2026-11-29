# Which pool is worth routing over? (development, first wave, 7 arms)

AUC over one latency range for all subsets; a budget a pool cannot meet scores 0. 'task router' = cross-fitted best model per dataset (learnable). q@Ns = the task router's quality at a mean latency of N seconds ('-' = cannot meet it).

| pool | n | best single | task router | router - single | oracle | q@5s | q@10s | q@15s | q@25s | q@40s |
|---|---|---|---|---|---|---|---|---|---|---|
| qwen3-0.6b, qwen3-1.7b, qwen3-4b, qwen2.5-coder-1.5b, granite-4.2-3b, phi-4-mini | 6 | 0.5894 | 0.6160 | +0.0266 | 0.7891 | 0.396 | 0.571 | 0.611 | 0.656 | 0.659 |
| qwen3-0.6b, qwen3-1.7b, qwen3-4b, qwen2.5-coder-1.5b, granite-4.2-3b, llama-3.2-1b, phi-4-mini | 7 | 0.5891 | 0.6154 | +0.0263 | 0.7977 | 0.400 | 0.572 | 0.608 | 0.656 | 0.659 |
| qwen3-0.6b, qwen3-1.7b, qwen3-4b, granite-4.2-3b, phi-4-mini | 5 | 0.5897 | 0.6114 | +0.0217 | 0.7742 | 0.402 | 0.551 | 0.603 | 0.658 | 0.659 |
| qwen3-0.6b, qwen3-1.7b, qwen3-4b, granite-4.2-3b, llama-3.2-1b, phi-4-mini | 6 | 0.5891 | 0.6112 | +0.0221 | 0.7857 | 0.407 | 0.553 | 0.603 | 0.658 | 0.659 |
| qwen3-0.6b, qwen3-1.7b, qwen3-4b, qwen2.5-coder-1.5b, phi-4-mini | 5 | 0.5894 | 0.6110 | +0.0216 | 0.7720 | 0.396 | 0.566 | 0.605 | 0.649 | 0.654 |
| qwen3-0.6b, qwen3-4b, qwen2.5-coder-1.5b, granite-4.2-3b, llama-3.2-1b, phi-4-mini | 6 | 0.5887 | 0.6106 | +0.0218 | 0.7889 | 0.400 | 0.564 | 0.601 | 0.649 | 0.660 |
| qwen3-0.6b, qwen3-1.7b, qwen3-4b, qwen2.5-coder-1.5b, llama-3.2-1b, phi-4-mini | 6 | 0.5891 | 0.6105 | +0.0213 | 0.7830 | 0.400 | 0.566 | 0.603 | 0.649 | 0.654 |
| qwen3-0.6b, qwen3-4b, qwen2.5-coder-1.5b, granite-4.2-3b, phi-4-mini | 5 | 0.5890 | 0.6100 | +0.0210 | 0.7760 | 0.391 | 0.560 | 0.601 | 0.649 | 0.660 |
| qwen3-0.6b, qwen3-1.7b, qwen3-4b, qwen2.5-coder-1.5b, granite-4.2-3b, llama-3.2-1b | 6 | 0.5892 | 0.6097 | +0.0205 | 0.7831 | 0.400 | 0.554 | 0.606 | 0.653 | 0.658 |
| qwen3-0.6b, qwen3-1.7b, qwen3-4b, qwen2.5-coder-1.5b, granite-4.2-3b (default) | 5 | 0.5895 | 0.6086 | +0.0190 | 0.7728 | 0.396 | 0.553 | 0.605 | 0.652 | 0.656 |
| qwen3-0.6b, qwen3-1.7b, qwen3-4b, phi-4-mini | 4 | 0.5897 | 0.6071 | +0.0174 | 0.7542 | 0.402 | 0.545 | 0.600 | 0.651 | 0.654 |
| qwen3-0.6b, qwen3-1.7b, qwen3-4b, llama-3.2-1b, phi-4-mini | 5 | 0.5891 | 0.6070 | +0.0179 | 0.7688 | 0.407 | 0.547 | 0.600 | 0.651 | 0.654 |
| qwen3-0.6b, qwen3-4b, qwen2.5-coder-1.5b, llama-3.2-1b, phi-4-mini | 5 | 0.5887 | 0.6064 | +0.0177 | 0.7713 | 0.400 | 0.558 | 0.596 | 0.647 | 0.657 |
| qwen3-0.6b, qwen3-1.7b, qwen3-4b, granite-4.2-3b, llama-3.2-1b | 5 | 0.5893 | 0.6064 | +0.0171 | 0.7674 | 0.402 | 0.543 | 0.592 | 0.655 | 0.658 |
| qwen3-0.6b, qwen3-4b, qwen2.5-coder-1.5b, phi-4-mini | 4 | 0.5890 | 0.6058 | +0.0168 | 0.7561 | 0.391 | 0.555 | 0.596 | 0.647 | 0.657 |
| qwen3-0.6b, qwen3-1.7b, qwen3-4b, qwen2.5-coder-1.5b, granite-4.2-3b (default) | 5 | 0.5895 | 0.6086 | +0.0190 | 0.7728 | 0.396 | 0.553 | 0.605 | 0.652 | 0.656 |

Best task-router AUC by pool size: 2: 0.5876, 3: 0.5990, 4: 0.6071, 5: 0.6114, 6: 0.6160, 7: 0.6154
