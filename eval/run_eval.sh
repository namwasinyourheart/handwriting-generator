python eval/eval.py \
  --images data/kalapa_vietnam_htr_2023/raw/OCR/training_data/training_data/images/100 \
  --labels data/kalapa_vietnam_htr_2023/raw/OCR/training_data/training_data/annotations/100.txt \
  --subset -1 \
  --api_url https://ybxbdnsndnnxnnxnxns--datalab-to--chandra-ocr-2-serve.modal.run/v1/chat/completions \
  --max_workers 32


python eval/eval.py \
  --hf_dataset 5CD-AI/Viet-Wiki-Handwriting \
  --subset 100 \
  --hf_split train \
  --api_url https://ybxbdnsndnnxnnxnxns--datalab-to--chandra-ocr-2-serve.modal.run/v1/chat/completions \
  --max_workers 32


# https://kotvhrrggfscfrjndvgy--google--gemma-4-26b-a4b-it-serve.modal.run/v1/chat/completions
# https://kotvhrrggfscfrjndvgy--allenai--olmocr-2-7b-1025-fp8-serve.modal.run/v1/chat/completions
# https://kotvhrrggfscfrjndvgy--5cd-ai--vintern-1b-v3-5-serve.modal.run/v1/chat/completions
# https://kotvhrrggfscfrjndvgy--baidu--qianfan-ocr-serve.modal.run/v1/chat/completions
# https://ybxbdnsndnnxnnxnxns--tencent--hunyuanocr-serve.modal.run/v1/chat/completions
# https://ybxbdnsndnnxnnxnxns--qwen--qwen3-5-0-8b-serve.modal.run/v1/chat/completions
# https://ybxbdnsndnnxnnxnxns--rednote-hilab--dots-mocr-serve.modal.run/v1/chat/completions
# https://ybxbdnsndnnxnnxnxns--datalab-to--chandra-ocr-2-serve.modal.run/v1/chat/completions