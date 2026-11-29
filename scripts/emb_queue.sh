#!/usr/bin/env bash
# Gap 11 queue on a server (CPU work; runs beside GPU labelling): richer embedder CV + success-space CV.
cd ~/llm_routing; PY=.venv/bin/python
until grep -q BOOTSTRAP_OK runs/logs/bootstrap.log 2>/dev/null; do sleep 30; done
export OMP_NUM_THREADS=6
EMB="mixedbread-ai/mxbai-embed-large-v1"; TAG=emb_$(echo "$EMB" | tr '/.-' '___')
$PY scripts/answer_space_lab.py --embedder "$EMB" fastembed --tag $TAG --families knn fine_resid_knn_ridgelen topic_trained_knnlen > runs/logs/$TAG.log 2>&1
$PY scripts/answer_space_lab.py --tag spaces --families topic_trained_knnlen topic_trained_ridgelen fine_resid_knn_ridgelen success_add_asym success_add_sym success_concat_asym success_concat_sym profile_metric_b1 > runs/logs/spaces.log 2>&1
echo EMB_QUEUE_DONE >> runs/logs/emb_queue.log
