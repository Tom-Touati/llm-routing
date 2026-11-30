# Short-prompt rule: do the shortest prompts go to the smallest model?

Rule: a prompt of at most N words (or about M tokens) is answered by Qwen3-0.6B. On the prompts each threshold covers: the 0.6B's quality, the router's balanced choice, Qwen3-4B, the 0.6B minus balanced (95% paired bootstrap by dataset; * p < 0.05, ** p < 0.01), how often balanced already picks the 0.6B, and the seconds saved per covered prompt (reference CPU profile).

Requirement, stated before looking: 0.6B at most 0.02 below balanced, interval above -0.05, at least 30 prompts, in both sets. **Chosen: max_words = None, max_tokens = None.**

None means no threshold meets it: the rule ships switched off (router.json has no "rules.short_prompt"). To turn it on anyway, add "rules": {"short_prompt": {"max_words": 2, "arm": "qwen3-0.6b", "applies_to": ["fast", "balanced"]}} to artifacts/router/router.json. Short is not the same as easy: most short benchmark prompts are tool commands and trivia questions, and on short trivia the 0.6B is far behind (it lacks the facts); on short xlam function calls it is level.

## benchmark (waves 1-3, cross-fitted), by words (n = 24,879)

| at most | share | n | 0.6B | balanced | 4B | 0.6B - balanced | balanced already 0.6B | s saved | 0.6B - fast | meets |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.1% | 13 | 0.154 | 0.231 | 0.308 | -0.077 [-0.385, +0.154] | 31% | 3.3 | -0.154 | no |
| 2 | 0.1% | 17 | 0.118 | 0.235 | 0.294 | -0.118 [-0.353, +0.118] | 41% | 2.8 | -0.118 | no |
| 3 | 0.1% | 25 | 0.160 | 0.360 | 0.400 | -0.200 [-0.400, +0.000] | 28% | 3.4 | -0.040 | no |
| 4 | 0.2% | 47 | 0.255 | 0.404 | 0.404 | -0.149* [-0.277, -0.043] | 47% | 2.7 | -0.021 | no |
| 5 | 0.4% | 97 | 0.299 | 0.443 | 0.443 | -0.144** [-0.227, -0.062] | 38% | 2.4 | -0.093** | no |
| 6 | 0.7% | 181 | 0.354 | 0.508 | 0.547 | -0.155** [-0.215, -0.099] | 31% | 2.2 | -0.122** | no |
| 7 | 1.5% | 367 | 0.395 | 0.534 | 0.591 | -0.139** [-0.177, -0.098] | 28% | 2.0 | -0.120** | no |
| 8 | 2.5% | 612 | 0.371 | 0.526 | 0.574 | -0.155** [-0.191, -0.121] | 23% | 2.0 | -0.127** | no |
| 9 | 3.7% | 930 | 0.368 | 0.519 | 0.571 | -0.152** [-0.179, -0.120] | 22% | 2.1 | -0.125** | no |
| 10 | 5.3% | 1,307 | 0.368 | 0.505 | 0.564 | -0.138** [-0.161, -0.116] | 21% | 2.2 | -0.116** | no |
| 11 | 6.8% | 1,693 | 0.363 | 0.484 | 0.547 | -0.121** [-0.142, -0.101] | 21% | 2.2 | -0.104** | no |
| 12 | 8.4% | 2,095 | 0.364 | 0.476 | 0.538 | -0.113** [-0.132, -0.095] | 22% | 2.4 | -0.099** | no |

## benchmark (waves 1-3, cross-fitted), by tokens (n = 24,879)

| at most | share | n | 0.6B | balanced | 4B | 0.6B - balanced | balanced already 0.6B | s saved | 0.6B - fast | meets |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.1% | 18 | 0.167 | 0.333 | 0.333 | -0.167 [-0.333, +0.000] | 44% | 2.5 | -0.056 | no |
| 6 | 0.2% | 49 | 0.265 | 0.429 | 0.429 | -0.163** [-0.265, -0.082] | 51% | 2.4 | -0.041 | no |
| 8 | 0.5% | 130 | 0.354 | 0.523 | 0.562 | -0.169** [-0.238, -0.100] | 32% | 2.3 | -0.123** | no |
| 10 | 1.1% | 281 | 0.349 | 0.520 | 0.555 | -0.171** [-0.221, -0.125] | 28% | 2.1 | -0.139** | no |
| 12 | 2.1% | 522 | 0.349 | 0.521 | 0.567 | -0.172** [-0.209, -0.134] | 24% | 2.1 | -0.136** | no |
| 16 | 5.8% | 1,431 | 0.359 | 0.489 | 0.548 | -0.130** [-0.152, -0.108] | 22% | 2.2 | -0.113** | no |
| 20 | 9.6% | 2,395 | 0.367 | 0.483 | 0.543 | -0.116** [-0.133, -0.100] | 23% | 2.3 | -0.095** | no |
| 24 | 14.2% | 3,531 | 0.364 | 0.487 | 0.555 | -0.123** [-0.137, -0.110] | 23% | 3.3 | -0.084** | no |
| 32 | 25.6% | 6,365 | 0.360 | 0.506 | 0.571 | -0.146** [-0.157, -0.135] | 20% | 5.5 | -0.060** | no |
| 40 | 32.4% | 8,073 | 0.364 | 0.517 | 0.580 | -0.153** [-0.163, -0.143] | 19% | 5.7 | -0.065** | no |

Exploratory, after the requirement was applied: prompts of at most 10 words by dataset (benchmark (waves 1-3, cross-fitted), datasets with at least 10 such prompts)

| dataset | n | 0.6B | balanced | 0.6B - balanced | balanced already 0.6B |
|---|---|---|---|---|---|
| xlam_function_calling | 281 | 0.808 | 0.769 | +0.039 [-0.007, +0.082] | 37% |
| bfcl_v3_ast | 377 | 0.350 | 0.424 | -0.074** [-0.109, -0.045] | 45% |
| triviaqa_nocontext | 629 | 0.183 | 0.434 | -0.251** [-0.292, -0.210] | 0% |
| coedit_rewriting | 16 | 0.227 | 0.539 | -0.312* [-0.610, -0.016] | 0% |

Short prompts (at most 4 words) the 0.6B fails while balanced's choice succeeds (benchmark (waves 1-3, cross-fitted)):

- `获取阿迪达斯的工单` (bfcl_v3_ast, balanced sent it to qwen3-1.7b)
- `Set columnCount to 8` (bfcl_v3_ast, balanced sent it to qwen3-1.7b)
- `Ändere columnCount zu 12` (bfcl_v3_ast, balanced sent it to qwen3-1.7b)
- `interviewers for python` (bfcl_v3_ast, balanced sent it to qwen3-1.7b)
- `play baby Shark` (bfcl_v3_ast, balanced sent it to qwen3-1.7b)
- `ฉันต้องการรหัสบริการสำหรับบริการรีดผ้า, คุณช่วยหามาให้ฉันได้ไหม?` (bfcl_v3_ast, balanced sent it to qwen3-1.7b)
- `ช่วยหาคุณแม่บ้านที่ให้บริการรีดผ้า.` (bfcl_v3_ast, balanced sent it to qwen3-1.7b)
- `Order me pizza` (bfcl_v3_ast, balanced sent it to qwen3-1.7b)

Short prompts the 0.6B answers right:

- `play Baby Shark` (bfcl_v3_ast)
- `compute 443 * 349` (bfcl_v3_ast)
- `Set 'roomHeight' to 4.2` (bfcl_v3_ast)
- `Play "With You" song` (bfcl_v3_ast)
- `Make the volume 20` (bfcl_v3_ast)
- `Move 'pointA' to 2,3,4` (bfcl_v3_ast)
- `我可以创建一个名为'DevelopmentEnv'的workspace，基于'feature-branch'吗？` (bfcl_v3_ast)
- `play baby shark song` (bfcl_v3_ast)
- `Reverse say hi` (bfcl_v3_ast)
- `我想知道上海目前的天气状况，可以帮我查询吗？顺便使用摄氏度来显示温度。` (bfcl_v3_ast)
- `list movies in Mumbai?` (bfcl_v3_ast)
- `Is 'racecar' a palindrome?` (xlam_function_calling)

## never-used datasets, by words (n = 3,335)

| at most | share | n | 0.6B | balanced | 4B | 0.6B - balanced | balanced already 0.6B | s saved | 0.6B - fast | meets |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 0.0% | 0 | | | | | | | | |
| 2 | 0.0% | 0 | | | | | | | | |
| 3 | 0.0% | 0 | | | | | | | | |
| 4 | 0.0% | 0 | | | | | | | | |
| 5 | 0.0% | 0 | | | | | | | | |
| 6 | 0.0% | 0 | | | | | | | | |
| 7 | 0.0% | 0 | | | | | | | | |
| 8 | 0.1% | 3 | 0.000 | 0.000 | 0.000 | +0.000 [+0.000, +0.000] | 0% | 72.2 | +0.000 | no |
| 9 | 0.2% | 6 | 0.333 | 0.333 | 0.167 | +0.000 [+0.000, +0.000] | 0% | 38.6 | +0.000 | no |
| 10 | 0.5% | 16 | 0.375 | 0.500 | 0.562 | -0.125 [-0.312, +0.000] | 0% | 21.4 | +0.000 | no |
| 11 | 1.4% | 46 | 0.261 | 0.478 | 0.609 | -0.217** [-0.348, -0.109] | 2% | 19.0 | -0.022 | no |
| 12 | 3.1% | 104 | 0.346 | 0.500 | 0.654 | -0.154** [-0.241, -0.067] | 1% | 21.9 | -0.048** | no |

## never-used datasets, by tokens (n = 3,335)

| at most | share | n | 0.6B | balanced | 4B | 0.6B - balanced | balanced already 0.6B | s saved | 0.6B - fast | meets |
|---|---|---|---|---|---|---|---|---|---|---|
| 4 | 0.0% | 0 | | | | | | | | |
| 6 | 0.0% | 0 | | | | | | | | |
| 8 | 0.0% | 0 | | | | | | | | |
| 10 | 0.0% | 0 | | | | | | | | |
| 12 | 0.0% | 0 | | | | | | | | |
| 16 | 0.8% | 26 | 0.308 | 0.615 | 0.654 | -0.308** [-0.462, -0.154] | 0% | 18.0 | -0.115** | no |
| 20 | 6.7% | 224 | 0.339 | 0.571 | 0.683 | -0.232** [-0.299, -0.170] | 0% | 18.1 | -0.076** | no |
| 24 | 17.0% | 568 | 0.359 | 0.562 | 0.669 | -0.202** [-0.245, -0.162] | 0% | 16.3 | -0.069** | no |
| 32 | 38.2% | 1,273 | 0.441 | 0.639 | 0.721 | -0.198** [-0.222, -0.171] | 0% | 12.0 | -0.114** | no |
| 40 | 56.6% | 1,888 | 0.496 | 0.691 | 0.763 | -0.194** [-0.217, -0.174] | 0% | 10.5 | -0.131** | no |

Exploratory, after the requirement was applied: prompts of at most 10 words by dataset (never-used datasets, datasets with at least 10 such prompts)

| dataset | n | 0.6B | balanced | 0.6B - balanced | balanced already 0.6B |
|---|---|---|---|---|---|
| ood_clinc150 | 15 | 0.400 | 0.533 | -0.133 [-0.333, +0.000] | 0% |

Short prompts (at most 4 words) the 0.6B fails while balanced's choice succeeds (never-used datasets):

- none

Short prompts the 0.6B answers right:

- none

