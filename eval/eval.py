import os
import argparse
import evaluate
import tempfile
from tqdm import tqdm
from datasets import load_dataset
from concurrent.futures import ThreadPoolExecutor, as_completed
from utils import get_ocr_prediction, preprocess_text, load_labels, strip_html_tags

def main():
    parser = argparse.ArgumentParser(description="OCR Evaluation Script (WER, CER)")
    
    parser.add_argument("--images", type=str, help="Directory containing images (required for local mode)")
    parser.add_argument("--labels", type=str, help="Path to labels.txt (required for local mode)")
    parser.add_argument("--hf_dataset", type=str, help="Hugging Face dataset name (e.g., 5CD-AI/Viet-Wiki-Handwriting)")
    parser.add_argument("--hf_split", type=str, default="test", help="Dataset split to use")
    
    parser.add_argument("--subset", type=float, default=-1, help="Take a subset of the dataset. If < 1, it's a ratio. If >= 1, it's a fixed number. -1 for full.")
    parser.add_argument("--api_url", type=str, default="https://lourenaud091001--lightonai--lightonocr-2-1b-serve.modal.run/v1/chat/completions", help="OCR API endpoint")
    parser.add_argument("--output", type=str, default="eval/eval_results.txt", help="Path to save evaluation results")
    parser.add_argument("--model", type=str, default=None, help="Model name")
    parser.add_argument("--max_workers", type=int, default=10, help="Max parallel workers for API calls (default: 10)")
    
    args = parser.parse_args()

    # Clean paths from quotes (common issue on Windows CMD/PowerShell)
    if args.images:
        args.images = args.images.strip("'\"")
    if args.labels:
        args.labels = args.labels.strip("'\"")

    # Validate mode
    if args.hf_dataset:
        if args.images or args.labels:
            parser.error("When using --hf_dataset, do not provide --images or --labels.")
        mode = "hf"
    else:
        if not args.images or not args.labels:
            parser.error("Local mode requires both --images and --labels (or use --hf_dataset).")
        mode = "local"

    dataset = []
    if mode == "hf":
        print(f"Loading Hugging Face dataset: {args.hf_dataset} ({args.hf_split})...")
        hf_data = load_dataset(args.hf_dataset, split=args.hf_split)
        
        # Handle subset selection
        total = len(hf_data)
        if args.subset > 0:
            if args.subset < 1:
                num_samples = int(total * args.subset)
            else:
                num_samples = int(args.subset)
            num_samples = min(num_samples, total)
            hf_data = hf_data.select(range(num_samples))
            print(f"Using subset of {num_samples} samples (ratio: {args.subset if args.subset < 1 else 'N/A'}).")

        for item in hf_data:
            dataset.append({
                "image": item["image"], # PIL Image object
                "label": item["label"],
                "source": "hf"
            })
    else:
        print(f"Loading local labels from {args.labels} and images from {args.images}...")
        local_data = load_labels(args.labels)
        
        # Handle subset selection
        total = len(local_data)
        if args.subset > 0:
            if args.subset < 1:
                num_samples = int(total * args.subset)
            else:
                num_samples = int(args.subset)
            num_samples = min(num_samples, total)
            import random
            local_data = random.sample(local_data, num_samples)
            print(f"Using subset of {num_samples} samples (ratio: {args.subset if args.subset < 1 else 'N/A'}).")

        for item in local_data:
            img_path = item["image_path"]
            # 1. Thử nối trực tiếp
            full_img_path = os.path.join(args.images, img_path) if not os.path.isabs(img_path) else img_path
            
            # 2. Nếu không tồn tại, thử tìm trực tiếp trong args.images (bỏ qua thư mục cha trong nhãn)
            if not os.path.exists(full_img_path):
                alt_path = os.path.join(args.images, os.path.basename(img_path))
                if os.path.exists(alt_path):
                    full_img_path = alt_path
            
            if os.path.exists(full_img_path):
                dataset.append({
                    "image_path": full_img_path,
                    "label": item["label"],
                    "source": "local"
                })
            else:
                print(f"Warning: Image not found at {full_img_path}")

    if not dataset:
        print("No data found.")
        return

    # Initialize metrics
    wer_metric = evaluate.load("wer")
    cer_metric = evaluate.load("cer")

    predictions = []
    references = []

    # Open output file incrementally so results are preserved even if the script crashes
    out_file = open(args.output, "w", encoding="utf-8")
    out_file.write(f"Evaluation Results\n")
    out_file.write(f"Model: {args.model}\n")
    out_file.write("="*50 + "\n\n")
    out_file.flush()

    def _prepare_and_predict(idx_item):
        """Worker function: prepare temp file and call API. Returns (idx, result_dict)."""
        idx, item = idx_item
        ground_truth = item["label"]
        temp_path = None
        
        if item["source"] == "hf":
            # For HF datasets, 'image' is often a PIL object.
            # Save to a temp file for API call.
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                item["image"].convert("RGB").save(tmp.name)
                temp_path = tmp.name
                img_display_name = f"hf_sample_{idx}"
        else:
            temp_path = item["image_path"]
            img_display_name = os.path.basename(temp_path)
        
        try:
            # Call API
            pred_text = get_ocr_prediction(temp_path, args.api_url, args.model)
        finally:
            # Cleanup temp file if it was created
            if item["source"] == "hf" and temp_path and os.path.exists(temp_path):
                os.remove(temp_path)
        
        # Preprocess for metrics (strip HTML + normalize)
        cleaned_pred = strip_html_tags(pred_text)
        norm_pred = preprocess_text(cleaned_pred)
        norm_gt = preprocess_text(ground_truth)
        
        return {
            "idx": idx,
            "img_display_name": img_display_name,
            "ground_truth": ground_truth,
            "pred_text": pred_text,
            "norm_gt": norm_gt,
            "norm_pred": norm_pred
        }

    print(f"Starting evaluation on {len(dataset)} samples...")
    
    # Use ThreadPoolExecutor for parallel API calls
    # Default max_workers is min(32, os.cpu_count() + 4)
    results = []
    with ThreadPoolExecutor(max_workers=args.max_workers) as executor:
        # Submit all tasks
        future_to_idx = {executor.submit(_prepare_and_predict, (idx, item)): idx 
                        for idx, item in enumerate(dataset)}
        
        # Collect results as they complete, with progress bar
        for future in tqdm(as_completed(future_to_idx), total=len(dataset), desc="API calls"):
            try:
                result = future.result()
                results.append(result)
            except Exception as e:
                idx = future_to_idx[future]
                print(f"Error processing sample {idx}: {e}")
    
    # Sort results by original index to maintain order
    results.sort(key=lambda x: x["idx"])
    
    # Write results sequentially (to maintain order in output file)
    for r in results:
        predictions.append(r["norm_pred"])
        references.append(r["norm_gt"])
        
        out_file.write(
            f"IMG: {r['img_display_name']}\n"
            f"GT:  {r['ground_truth']}\n"
            f"PRED: {r['pred_text']}\n"
            f"GT_NORM:  {r['norm_gt']}\n"
            f"PRED_NORM: {r['norm_pred']}\n"
            f"{'-'*30}\n"
        )
        out_file.flush()

    out_file.close()

    # Calculate metrics
    print("Calculating metrics...")
    wer_score = wer_metric.compute(predictions=predictions, references=references)
    cer_score = cer_metric.compute(predictions=predictions, references=references)

    print(f"\nResults:")
    print(f"WER: {wer_score:.4f}")
    print(f"CER: {cer_score:.4f}")

    # Append overall metrics at the end of the file
    with open(args.output, "a", encoding="utf-8") as f:
        f.write("\n")
        f.write("="*50 + "\n")
        f.write(f"Overall WER: {wer_score:.4f}\n")
        f.write(f"Overall CER: {cer_score:.4f}\n")

    print(f"Evaluation finished. Detailed results saved to {args.output}")

if __name__ == "__main__":
    main()


# python eval/eval.py --hf_dataset 5CD-AI/Viet-Wiki-Handwriting --subset 3 --hf_split train
# python eval/eval.py --images output/1 --labels output/1/labels.txt --subset -1
# python eval/eval.py --hf_dataset 5CD-AI/Viet-Wiki-Handwriting --subset 100 --hf_split train --output eval/eval_results_hf_100.txt --max_workers 16
# python eval/eval.py --hf_dataset 5CD-AI/Viet-Wiki-Handwriting --subset 48 --hf_split train --output eval/eval_results_hf_48_olmocr.txt --max_workers 1 --api_url https://kotvhrrggfscfrjndvgy--allenai--olmocr-2-7b-1025-fp8-serve.modal.run/v1/chat/completions --model allenai/olmOCR-2-7B-1025-FP8 
# python eval/eval.py --hf_dataset 5CD-AI/Viet-Wiki-Handwriting --subset 48 --hf_split train --output eval/eval_results_hf_48_vintern.txt --max_workers 32 --api_url https://kotvhrrggfscfrjndvgy--5cd-ai--vintern-1b-v3-5-serve.modal.run/v1/chat/completions --model 5CD-AI/Vintern-1B-v3_5
# https://kotvhrrggfscfrjndvgy--google--gemma-4-26b-a4b-it-serve.modal.run/v1/chat/completions

