#!/usr/bin/env bash
# CPU experiments on box B while its GPU labels wave 3 (first-wave development CV only; never reads wave 2/3 labels).
cd ~/llm_routing
export OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=6 MKL_NUM_THREADS=6
PY=.venv/bin/python
$PY scripts/answer_space_lab.py --tag spaces --families topic_trained_knnlen topic_trained_ridgelen fine_resid_knn_ridgelen \
    success_add_asym success_add_sym success_concat_asym success_concat_sym profile_metric_b1
echo SPACES_DONE
for EMB in "BAAI/bge-large-en-v1.5" "mixedbread-ai/mxbai-embed-large-v1"; do
  TAG=emb_$(echo "$EMB" | tr '/.' '__')
  $PY scripts/answer_space_lab.py --embedder "$EMB" fastembed --tag $TAG --families knn fine_resid_knn_ridgelen topic_trained_knnlen
  echo "EMB_DONE $EMB"
done
echo CPU_QUEUE_DONE
