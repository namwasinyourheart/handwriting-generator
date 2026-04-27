import argparse
import re
import unicodedata
from collections import Counter, defaultdict
from typing import List, Dict, Tuple
from tqdm import tqdm


def parse_eval_results(path: str) -> List[Dict[str, str]]:
    """Parse eval_results.txt into list of samples."""
    samples = []
    with open(path, "r", encoding="utf-8") as f:
        content = f.read()

    # Split by separator line
    blocks = content.split("-" * 30)
    for block in blocks:
        lines = block.strip().split("\n")
        entry = {}
        current_key = None
        current_value = []

        for line in lines:
            if line.startswith("IMG: "):
                if current_key:
                    entry[current_key] = "\n".join(current_value)
                entry = {"img": line.replace("IMG: ", "").strip()}
                current_key = None
                current_value = []
            elif line.startswith("GT_NORM:  "):
                if current_key:
                    entry[current_key] = "\n".join(current_value)
                current_key = "gt_norm"
                current_value = [line.replace("GT_NORM:  ", "")]
            elif line.startswith("PRED_NORM: "):
                if current_key:
                    entry[current_key] = "\n".join(current_value)
                current_key = "pred_norm"
                current_value = [line.replace("PRED_NORM: ", "")]
            elif current_key and line.startswith("  "):
                # Continuation lines might be indented in older formats
                current_value.append(line)
            elif current_key and not line.startswith("=") and not line.startswith("Model:"):
                current_value.append(line)

        if current_key:
            entry[current_key] = "\n".join(current_value)

        if "gt_norm" in entry and "pred_norm" in entry:
            samples.append(entry)

    return samples


def levenshtein_matrix(s1: str, s2: str) -> List[List[int]]:
    """Build full Levenshtein DP matrix."""
    m, n = len(s1), len(s2)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            dp[i][j] = min(
                dp[i - 1][j] + 1,      # deletion
                dp[i][j - 1] + 1,      # insertion
                dp[i - 1][j - 1] + cost  # substitution/match
            )
    return dp


def backtrace_edits(s1: str, s2: str, dp: List[List[int]]) -> List[Tuple[str, str, str]]:
    """
    Backtrace to get list of edit operations.
    Returns list of tuples: (operation, char_from_gt, char_from_pred)
    operations: 'M' (match), 'S' (substitution), 'D' (deletion), 'I' (insertion)
    """
    i, j = len(s1), len(s2)
    ops = []
    while i > 0 or j > 0:
        if i == 0:
            ops.append(('I', '', s2[j - 1]))
            j -= 1
        elif j == 0:
            ops.append(('D', s1[i - 1], ''))
            i -= 1
        else:
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if cost == 0:
                    ops.append(('M', s1[i - 1], s2[j - 1]))
                else:
                    ops.append(('S', s1[i - 1], s2[j - 1]))
                i -= 1
                j -= 1
            elif dp[i][j] == dp[i - 1][j] + 1:
                ops.append(('D', s1[i - 1], ''))
                i -= 1
            else:
                ops.append(('I', '', s2[j - 1]))
                j -= 1
    ops.reverse()
    return ops


def compute_cer(gt: str, pred: str) -> float:
    if len(gt) == 0:
        return 0.0 if len(pred) == 0 else 1.0
    dp = levenshtein_matrix(gt, pred)
    return dp[-1][-1] / len(gt)


def compute_wer(gt: str, pred: str) -> float:
    """Compute Word Error Rate using edit distance on word tokens."""
    gt_words = gt.split()
    pred_words = pred.split()
    if len(gt_words) == 0:
        return 0.0 if len(pred_words) == 0 else 1.0
    dp = levenshtein_matrix(gt_words, pred_words)
    return dp[-1][-1] / len(gt_words)


def word_level_backtrace(gt_words: List[str], pred_words: List[str], dp: List[List[int]]) -> List[Tuple[str, str, str]]:
    """Backtrace word-level edit operations."""
    i, j = len(gt_words), len(pred_words)
    ops = []
    while i > 0 or j > 0:
        if i == 0:
            ops.append(('I', '', pred_words[j - 1]))
            j -= 1
        elif j == 0:
            ops.append(('D', gt_words[i - 1], ''))
            i -= 1
        else:
            cost = 0 if gt_words[i - 1] == pred_words[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if cost == 0:
                    ops.append(('M', gt_words[i - 1], pred_words[j - 1]))
                else:
                    ops.append(('S', gt_words[i - 1], pred_words[j - 1]))
                i -= 1
                j -= 1
            elif dp[i][j] == dp[i - 1][j] + 1:
                ops.append(('D', gt_words[i - 1], ''))
                i -= 1
            else:
                ops.append(('I', '', pred_words[j - 1]))
                j -= 1
    ops.reverse()
    return ops


def backtrace_with_positions(gt: str, pred: str, dp: List[List[int]]) -> List[Tuple[str, str, str, int, int]]:
    """Backtrace edit operations with GT and PRED character indices."""
    i, j = len(gt), len(pred)
    ops = []
    while i > 0 or j > 0:
        if i == 0:
            ops.append(('I', '', pred[j - 1], -1, j - 1))
            j -= 1
        elif j == 0:
            ops.append(('D', gt[i - 1], '', i - 1, -1))
            i -= 1
        else:
            cost = 0 if gt[i - 1] == pred[j - 1] else 1
            if dp[i][j] == dp[i - 1][j - 1] + cost:
                if cost == 0:
                    ops.append(('M', gt[i - 1], pred[j - 1], i - 1, j - 1))
                else:
                    ops.append(('S', gt[i - 1], pred[j - 1], i - 1, j - 1))
                i -= 1
                j -= 1
            elif dp[i][j] == dp[i - 1][j] + 1:
                ops.append(('D', gt[i - 1], '', i - 1, -1))
                i -= 1
            else:
                ops.append(('I', '', pred[j - 1], -1, j - 1))
                j -= 1
    ops.reverse()
    return ops


def _word_at_index(text: str, idx: int) -> str:
    """Return the word containing character at index idx."""
    if idx < 0 or idx >= len(text):
        return ""
    start = text.rfind(' ', 0, idx)
    start = 0 if start == -1 else start + 1
    end = text.find(' ', idx)
    end = len(text) if end == -1 else end
    return text[start:end]


def analyze_diacritics(gt: str, pred: str, img: str = "") -> Dict[str, any]:
    """Analyze diacritic errors for Vietnamese text using NFD normalization."""
    def decompose_vietnamese_char(c: str):
        """Decompose a character into base + diacritic marks."""
        nfd = unicodedata.normalize('NFD', c)
        base = nfd[0] if nfd else c
        marks = nfd[1:] if len(nfd) > 1 else ''
        return base, marks

    gt_chars = list(gt)
    pred_chars = list(pred)

    # Character-level alignment via edit distance on characters
    dp = levenshtein_matrix(gt, pred)
    ops = backtrace_with_positions(gt, pred, dp)

    total_chars_with_diacritics = 0
    diacritic_errors = 0
    tone_errors = 0
    base_errors = 0
    confusion_pairs = Counter()
    confusion_word_context: Dict[Tuple[str, str], Counter] = defaultdict(Counter)

    for op, g_char, p_char, g_idx, p_idx in ops:
        if op == 'M':
            g_base, g_marks = decompose_vietnamese_char(g_char)
            p_base, p_marks = decompose_vietnamese_char(p_char)
            if g_marks:
                total_chars_with_diacritics += 1
                if g_base != p_base:
                    base_errors += 1
                elif g_marks != p_marks:
                    diacritic_errors += 1
                    # Try to separate tone vs other diacritics
                    # Vietnamese marks: combining acute(0301), grave(0300), hook above(0309), tilde(0303), dot below(0323)
                    # Breve(0306), circumflex(0302), horn(031B)
                    g_marks_set = set(g_marks)
                    p_marks_set = set(p_marks)
                    # Check if tone mark differs
                    tone_marks = {'\u0301', '\u0300', '\u0309', '\u0303', '\u0323'}
                    if (g_marks_set & tone_marks) != (p_marks_set & tone_marks):
                        tone_errors += 1
                    confusion_pairs[(g_char, p_char)] += 1
                    gt_word = _word_at_index(gt, g_idx)
                    pred_word = _word_at_index(pred, p_idx)
                    if gt_word or pred_word:
                        confusion_word_context[(g_char, p_char)][(img, gt_word, pred_word)] += 1
        elif op == 'S':
            g_base, g_marks = decompose_vietnamese_char(g_char)
            p_base, p_marks = decompose_vietnamese_char(p_char)
            if g_marks or p_marks:
                if g_base == p_base and g_marks != p_marks:
                    diacritic_errors += 1
                    tone_marks = {'\u0301', '\u0300', '\u0309', '\u0303', '\u0323'}
                    g_marks_set = set(g_marks)
                    p_marks_set = set(p_marks)
                    if (g_marks_set & tone_marks) != (p_marks_set & tone_marks):
                        tone_errors += 1
                    confusion_pairs[(g_char, p_char)] += 1
                    gt_word = _word_at_index(gt, g_idx)
                    pred_word = _word_at_index(pred, p_idx)
                    if gt_word or pred_word:
                        confusion_word_context[(g_char, p_char)][(img, gt_word, pred_word)] += 1
                elif g_base != p_base:
                    base_errors += 1

    return {
        "total_diacritic_chars": total_chars_with_diacritics,
        "diacritic_errors": diacritic_errors,
        "tone_errors": tone_errors,
        "base_errors": base_errors,
        "diacritic_accuracy": 1.0 - (diacritic_errors / total_chars_with_diacritics) if total_chars_with_diacritics > 0 else 1.0,
        "confusion_pairs": confusion_pairs.most_common(10),
        "confusion_word_context": confusion_word_context
    }


def analyze_case_and_punctuation(gt: str, pred: str, img: str = "") -> Dict[str, any]:
    """Analyze case sensitivity and punctuation errors."""
    gt_lower = gt.lower()
    pred_lower = pred.lower()

    # CER on lowercase (to see errors excluding case)
    dp_lower = levenshtein_matrix(gt_lower, pred_lower)
    cer_lower = dp_lower[-1][-1] / len(gt) if len(gt) > 0 else 0.0

    # Count case-only mismatches on aligned positions
    dp = levenshtein_matrix(gt, pred)
    ops = backtrace_with_positions(gt, pred, dp)
    case_errors = 0
    punct_errors = 0
    total_punct = 0
    punct_confusion = Counter()
    punct_word_context: Dict[Tuple[str, str], Counter] = defaultdict(Counter)

    punct_chars = set(".,;:!?\"'()-–—[]{}«»/\\&@#$%^*+=~`|<>…")

    for op, g_char, p_char, g_idx, p_idx in ops:
        if op in ('M', 'S'):
            if g_char in punct_chars or p_char in punct_chars:
                total_punct += 1 if g_char in punct_chars else 0
                if g_char != p_char:
                    punct_errors += 1
                    punct_confusion[(g_char, p_char)] += 1
                    gt_word = _word_at_index(gt, g_idx)
                    pred_word = _word_at_index(pred, p_idx)
                    if gt_word or pred_word:
                        punct_word_context[(g_char, p_char)][(img, gt_word, pred_word)] += 1
            elif g_char.lower() == p_char.lower() and g_char != p_char:
                case_errors += 1

    return {
        "case_errors": case_errors,
        "cer_lower": cer_lower,
        "punctuation_errors": punct_errors,
        "total_punctuation_chars": total_punct,
        "punctuation_accuracy": 1.0 - (punct_errors / total_punct) if total_punct > 0 else 1.0,
        "punct_confusion": punct_confusion,
        "punct_word_context": punct_word_context
    }


def build_confusion_matrix(samples: List[Dict[str, str]]) -> Tuple[Counter, Dict[Tuple[str, str], Counter]]:
    """Build character confusion matrix from all samples, tracking (img, gt_word, pred_word) context."""
    confusion = Counter()
    words_by_pair: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for sample in samples:
        gt = sample["gt_norm"]
        pred = sample["pred_norm"]
        dp = levenshtein_matrix(gt, pred)
        ops = backtrace_with_positions(gt, pred, dp)
        for op, g_char, p_char, g_idx, p_idx in ops:
            if op == 'S':
                pair = (g_char, p_char)
                confusion[pair] += 1
                gt_word = _word_at_index(gt, g_idx)
                pred_word = _word_at_index(pred, p_idx)
                if gt_word or pred_word:
                    words_by_pair[pair][(sample["img"], gt_word, pred_word)] += 1
    return confusion, words_by_pair


def analyze_edit_operations(samples: List[Dict[str, str]]) -> Dict[str, int]:
    """Count insertions, deletions, substitutions across all samples."""
    totals = {"insertions": 0, "deletions": 0, "substitutions": 0, "matches": 0}
    for sample in samples:
        gt = sample["gt_norm"]
        pred = sample["pred_norm"]
        dp = levenshtein_matrix(gt, pred)
        ops = backtrace_edits(gt, pred, dp)
        for op, _, _ in ops:
            if op == 'I':
                totals["insertions"] += 1
            elif op == 'D':
                totals["deletions"] += 1
            elif op == 'S':
                totals["substitutions"] += 1
            elif op == 'M':
                totals["matches"] += 1
    return totals


def analyze_by_length(samples: List[Dict[str, any]], metric_key: str = "cer") -> Dict[str, Dict]:
    """Group CER or WER by text length buckets, also tracking actual length ranges."""
    buckets = {
        "very_short": {"max": 50, "samples": [], "lengths": []},
        "short": {"min": 50, "max": 150, "samples": [], "lengths": []},
        "medium": {"min": 150, "max": 300, "samples": [], "lengths": []},
        "long": {"min": 300, "max": float('inf'), "samples": [], "lengths": []}
    }

    for s in samples:
        length = len(s["gt_norm"])
        val = s.get(metric_key, 0)
        if length < 50:
            buckets["very_short"]["samples"].append(val)
            buckets["very_short"]["lengths"].append(length)
        elif length < 150:
            buckets["short"]["samples"].append(val)
            buckets["short"]["lengths"].append(length)
        elif length < 300:
            buckets["medium"]["samples"].append(val)
            buckets["medium"]["lengths"].append(length)
        else:
            buckets["long"]["samples"].append(val)
            buckets["long"]["lengths"].append(length)

    results = {}
    for name, data in buckets.items():
        arr = data["samples"]
        lens = data["lengths"]
        if arr:
            results[name] = {
                "count": len(arr),
                f"avg_{metric_key}": sum(arr) / len(arr),
                f"min_{metric_key}": min(arr),
                f"max_{metric_key}": max(arr),
                "min_len": min(lens),
                "max_len": max(lens)
            }
        else:
            results[name] = {
                "count": 0,
                f"avg_{metric_key}": 0,
                f"min_{metric_key}": 0,
                f"max_{metric_key}": 0,
                "min_len": 0,
                "max_len": 0
            }
    return results


def analyze_word_confusion(samples: List[Dict[str, str]], top_n: int = 20) -> Tuple[Counter, Dict[Tuple[str, str], List[str]]]:
    """Build word-level confusion matrix from substitution errors, tracking sample ids."""
    confusion = Counter()
    samples_by_pair: Dict[Tuple[str, str], List[str]] = defaultdict(list)
    for sample in samples:
        gt_words = sample["gt_norm"].split()
        pred_words = sample["pred_norm"].split()
        if not gt_words or not pred_words:
            continue
        dp = levenshtein_matrix(gt_words, pred_words)
        ops = word_level_backtrace(gt_words, pred_words, dp)
        for op, g_word, p_word in ops:
            if op == 'S':
                pair = (g_word, p_word)
                confusion[pair] += 1
                samples_by_pair[pair].append(sample["img"])
    return confusion, samples_by_pair


def analyze_word_edit_ops(samples: List[Dict[str, str]]) -> Dict[str, int]:
    """Count word-level insertions, deletions, substitutions, matches."""
    totals = {"insertions": 0, "deletions": 0, "substitutions": 0, "matches": 0}
    for sample in samples:
        gt_words = sample["gt_norm"].split()
        pred_words = sample["pred_norm"].split()
        if not gt_words and not pred_words:
            continue
        dp = levenshtein_matrix(gt_words, pred_words)
        ops = word_level_backtrace(gt_words, pred_words, dp)
        for op, _, _ in ops:
            if op == 'I':
                totals["insertions"] += 1
            elif op == 'D':
                totals["deletions"] += 1
            elif op == 'S':
                totals["substitutions"] += 1
            elif op == 'M':
                totals["matches"] += 1
    return totals


def analyze_whitespace(samples: List[Dict[str, any]]) -> Dict[str, any]:
    """Analyze whitespace/word segmentation issues."""
    total_gt_words = 0
    total_pred_words = 0
    extra_spaces = 0   # spaces in pred that shouldn't be there
    missing_spaces = 0 # missing spaces in pred

    for sample in samples:
        gt = sample["gt_norm"]
        pred = sample["pred_norm"]

        gt_words = gt.split()
        pred_words = pred.split()

        total_gt_words += len(gt_words)
        total_pred_words += len(pred_words)

        # Heuristic: count runs of spaces
        gt_spaces = len(re.findall(r' {2,}', gt))
        pred_spaces = len(re.findall(r' {2,}', pred))
        extra_spaces += max(0, pred_spaces - gt_spaces)

    return {
        "avg_gt_words": total_gt_words / len(samples) if samples else 0,
        "avg_pred_words": total_pred_words / len(samples) if samples else 0,
        "extra_spaces": extra_spaces
    }


def get_top_samples(samples: List[Dict[str, any]], n: int = 5, worst: bool = True) -> List[Dict]:
    sorted_samples = sorted(samples, key=lambda x: x["cer"], reverse=worst)
    return sorted_samples[:n]


def main():
    parser = argparse.ArgumentParser(description="Detailed OCR Error Analysis")
    parser.add_argument("input", type=str, help="Path to eval_results.txt")
    parser.add_argument("--top_n", type=int, default=5, help="Number of top best/worst samples to show")
    parser.add_argument("--output", type=str, default="eval/error_analysis.txt", help="Output analysis file")
    args = parser.parse_args()

    print(f"Parsing {args.input}...")
    raw_samples = parse_eval_results(args.input)
    print(f"Found {len(raw_samples)} samples.")

    def _sample_char_ops(gt, pred):
        dp = levenshtein_matrix(gt, pred)
        ops = backtrace_edits(gt, pred, dp)
        t = {"insertions": 0, "deletions": 0, "substitutions": 0, "matches": 0}
        for op, _, _ in ops:
            if op == 'I': t["insertions"] += 1
            elif op == 'D': t["deletions"] += 1
            elif op == 'S': t["substitutions"] += 1
            elif op == 'M': t["matches"] += 1
        return t

    def _sample_word_ops(gt, pred):
        gw, pw = gt.split(), pred.split()
        if not gw and not pw:
            return {"insertions": 0, "deletions": 0, "substitutions": 0, "matches": 0}
        dp = levenshtein_matrix(gw, pw)
        ops = word_level_backtrace(gw, pw, dp)
        t = {"insertions": 0, "deletions": 0, "substitutions": 0, "matches": 0}
        for op, _, _ in ops:
            if op == 'I': t["insertions"] += 1
            elif op == 'D': t["deletions"] += 1
            elif op == 'S': t["substitutions"] += 1
            elif op == 'M': t["matches"] += 1
        return t

    def _sample_char_errors(gt, pred):
        dp = levenshtein_matrix(gt, pred)
        ops = backtrace_edits(gt, pred, dp)
        return [(op, g if g else '-', p if p else '-') for op, g, p in ops if op != 'M']

    def _sample_word_errors(gt, pred):
        gw, pw = gt.split(), pred.split()
        if not gw and not pw:
            return []
        dp = levenshtein_matrix(gw, pw)
        ops = word_level_backtrace(gw, pw, dp)
        return [(op, g if g else '-', p if p else '-') for op, g, p in ops if op != 'M']

    # Enrich with CER, WER, per-sample edit ops, and detailed errors
    print("Computing per-sample metrics...")
    for s in tqdm(raw_samples, desc="Enriching samples"):
        s["cer"] = compute_cer(s["gt_norm"], s["pred_norm"])
        s["wer"] = compute_wer(s["gt_norm"], s["pred_norm"])
        s["char_ops"] = _sample_char_ops(s["gt_norm"], s["pred_norm"])
        s["word_ops"] = _sample_word_ops(s["gt_norm"], s["pred_norm"])
        s["char_errors"] = _sample_char_errors(s["gt_norm"], s["pred_norm"])
        s["word_errors"] = _sample_word_errors(s["gt_norm"], s["pred_norm"])

    # Global character edit ops
    char_edit_ops = analyze_edit_operations(raw_samples)
    total_char_ops = sum(char_edit_ops.values())

    # Global word edit ops
    word_edit_ops = analyze_word_edit_ops(raw_samples)
    total_word_ops = sum(word_edit_ops.values())

    # Per-sample detailed stats
    print("Analyzing diacritics and punctuation...")
    all_diacritics = []
    all_case_punct = []
    for s in tqdm(raw_samples, desc="Diacritic/Case/Punct analysis"):
        all_diacritics.append(analyze_diacritics(s["gt_norm"], s["pred_norm"], img=s["img"]))
        all_case_punct.append(analyze_case_and_punctuation(s["gt_norm"], s["pred_norm"], img=s["img"]))

    # Aggregate diacritics
    total_dia_chars = sum(d["total_diacritic_chars"] for d in all_diacritics)
    total_dia_errors = sum(d["diacritic_errors"] for d in all_diacritics)
    total_tone_errors = sum(d["tone_errors"] for d in all_diacritics)
    total_base_errors = sum(d["base_errors"] for d in all_diacritics)
    all_confusion = Counter()
    dia_word_context: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for d in all_diacritics:
        all_confusion.update(d["confusion_pairs"])
        for pair, wc in d["confusion_word_context"].items():
            dia_word_context[pair].update(wc)

    # Aggregate case/punct
    total_case_errors = sum(c["case_errors"] for c in all_case_punct)
    total_punct_errors = sum(c["punctuation_errors"] for c in all_case_punct)
    total_punct_chars = sum(c["total_punctuation_chars"] for c in all_case_punct)
    global_punct_confusion = Counter()
    punct_word_context: Dict[Tuple[str, str], Counter] = defaultdict(Counter)
    for c in all_case_punct:
        global_punct_confusion.update(c["punct_confusion"])
        for pair, wc in c["punct_word_context"].items():
            punct_word_context[pair].update(wc)

    # Global confusion matrix (top 20)
    print("Building confusion matrices...")
    global_confusion, global_confusion_words = build_confusion_matrix(raw_samples)

    # Length analysis (CER + WER)
    length_stats_cer = analyze_by_length(raw_samples, metric_key="cer")
    length_stats_wer = analyze_by_length(raw_samples, metric_key="wer")

    # Whitespace
    ws_stats = analyze_whitespace(raw_samples)

    # Word-level confusion
    word_confusion, word_confusion_samples = analyze_word_confusion(raw_samples, top_n=20)

    # Top samples by CER
    worst_cer = get_top_samples(raw_samples, n=args.top_n, worst=True)
    best_cer = get_top_samples(raw_samples, n=args.top_n, worst=False)

    # Top samples by WER
    worst_wer = sorted(raw_samples, key=lambda x: x["wer"], reverse=True)[:args.top_n]
    best_wer = sorted(raw_samples, key=lambda x: x["wer"], reverse=False)[:args.top_n]

    # Write report
    lines = []
    lines.append("=" * 60)
    lines.append("DETAILED OCR ERROR ANALYSIS")
    lines.append("=" * 60)
    lines.append("")

    lines.append("--- 1. Edit Operation Breakdown ---")
    lines.append("--- 1a. Character-Level ---")
    for k, v in char_edit_ops.items():
        pct = (v / total_char_ops * 100) if total_char_ops else 0
        lines.append(f"  {k.capitalize():15s}: {v:6d} ({pct:5.2f}%)")
    lines.append("--- 1b. Word-Level ---")
    for k, v in word_edit_ops.items():
        pct = (v / total_word_ops * 100) if total_word_ops else 0
        lines.append(f"  {k.capitalize():15s}: {v:6d} ({pct:5.2f}%)")
    lines.append("")

    lines.append("--- 2. Diacritic / Tone Analysis (Vietnamese) ---")
    lines.append(f"  Total chars with diacritics: {total_dia_chars}")
    lines.append(f"  Diacritic errors:            {total_dia_errors}")
    lines.append(f"  Tone mark errors:            {total_tone_errors}")
    lines.append(f"  Base letter errors:          {total_base_errors}")
    lines.append(f"  Diacritic accuracy:          {1.0 - total_dia_errors/total_dia_chars:.4f}" if total_dia_chars else "  N/A")
    lines.append("  Top diacritic confusion pairs:")
    for pair, count in all_confusion.most_common(10):
        wc = dia_word_context.get(pair)
        ctx_str = ""
        if wc:
            ctx_str = ", ".join(
                f"{img}:'{gw}'->'{pw}'({c})" for (img, gw, pw), c in wc.most_common(8)
            )
        lines.append(f"    '{pair[0]}' -> '{pair[1]}': {count}  [{ctx_str}]")
    lines.append("")

    lines.append("--- 3. Case Sensitivity & Punctuation ---")
    lines.append(f"  Case-only errors:            {total_case_errors}")
    lines.append(f"  Punctuation errors:          {total_punct_errors}")
    lines.append(f"  Punctuation accuracy:        {1.0 - total_punct_errors/total_punct_chars:.4f}" if total_punct_chars else "  N/A")
    lines.append("--- 3b. Punctuation Confusion Pairs ---")
    for (g, p), count in global_punct_confusion.most_common(20):
        wc = punct_word_context.get((g, p))
        ctx_str = ""
        if wc:
            ctx_str = ", ".join(
                f"{img}:'{gw}'->'{pw}'({c})" for (img, gw, pw), c in wc.most_common(8)
            )
        lines.append(f"    '{g}' -> '{p}': {count}  [{ctx_str}]")
    lines.append("")

    lines.append("--- 4. Character & Word Confusion Matrix (Top 20) ---")
    lines.append("--- 4a. Character ---")
    for (g, p), count in global_confusion.most_common(20):
        wc = global_confusion_words.get((g, p))
        ctx_str = ""
        if wc:
            ctx_str = ", ".join(
                f"{img}:'{gw}'->'{pw}'({c})" for (img, gw, pw), c in wc.most_common(8)
            )
        lines.append(f"    '{g}' -> '{p}': {count}  [{ctx_str}]")
    lines.append("--- 4b. Word ---")
    for (g, p), count in word_confusion.most_common(20):
        imgs = word_confusion_samples.get((g, p), [])
        img_str = ", ".join(set(imgs)) if imgs else ""
        lines.append(f"    '{g}' -> '{p}': {count}  [{img_str}]")
    lines.append("")

    bucket_labels = {
        "very_short": "very_short (<50)",
        "short":      "short (50-150)",
        "medium":     "medium (150-300)",
        "long":       "long (>300)"
    }

    lines.append("--- 5. CER / WER by Text Length ---")
    lines.append("--- 5a. CER ---")
    for name, stats in length_stats_cer.items():
        label = bucket_labels.get(name, name)
        lines.append(
            f"  {label:16s}: count={stats['count']:3d}, "
            f"len=[{stats['min_len']:4d}, {stats['max_len']:4d}], "
            f"avg_cer={stats['avg_cer']:.4f}, range=[{stats['min_cer']:.4f}, {stats['max_cer']:.4f}]"
        )
    lines.append("--- 5b. WER ---")
    for name, stats in length_stats_wer.items():
        label = bucket_labels.get(name, name)
        lines.append(
            f"  {label:16s}: count={stats['count']:3d}, "
            f"len=[{stats['min_len']:4d}, {stats['max_len']:4d}], "
            f"avg_wer={stats['avg_wer']:.4f}, range=[{stats['min_wer']:.4f}, {stats['max_wer']:.4f}]"
        )
    lines.append("")

    lines.append("--- 6. Whitespace / Word Segmentation ---")
    lines.append(f"  Avg words (GT):  {ws_stats['avg_gt_words']:.2f}")
    lines.append(f"  Avg words (PRED):{ws_stats['avg_pred_words']:.2f}")
    lines.append(f"  Extra double-spaces: {ws_stats['extra_spaces']}")
    lines.append("")

    lines.append("--- 7. Top Worst / Best Samples ---")
    lines.append("--- 7a. Worst by CER ---")
    for i, s in enumerate(worst_cer, 1):
        lines.append(f"  #{i} {s['img']} | CER={s['cer']:.4f}")
        lines.append(f"     GT:  {s['gt_norm'][:100]}{'...' if len(s['gt_norm']) > 100 else ''}")
        lines.append(f"     PRED:{s['pred_norm'][:100]}{'...' if len(s['pred_norm']) > 100 else ''}")
    lines.append("")

    lines.append("--- 7b. Worst by WER ---")
    for i, s in enumerate(worst_wer, 1):
        lines.append(f"  #{i} {s['img']} | WER={s['wer']:.4f}")
        lines.append(f"     GT:  {s['gt_norm'][:100]}{'...' if len(s['gt_norm']) > 100 else ''}")
        lines.append(f"     PRED:{s['pred_norm'][:100]}{'...' if len(s['pred_norm']) > 100 else ''}")
    lines.append("")

    lines.append("--- 7c. Best by CER ---")
    for i, s in enumerate(best_cer, 1):
        lines.append(f"  #{i} {s['img']} | CER={s['cer']:.4f}")
        lines.append(f"     GT:  {s['gt_norm'][:100]}{'...' if len(s['gt_norm']) > 100 else ''}")
        lines.append(f"     PRED:{s['pred_norm'][:100]}{'...' if len(s['pred_norm']) > 100 else ''}")
    lines.append("")

    lines.append("--- 7d. Best by WER ---")
    for i, s in enumerate(best_wer, 1):
        lines.append(f"  #{i} {s['img']} | WER={s['wer']:.4f}")
        lines.append(f"     GT:  {s['gt_norm'][:100]}{'...' if len(s['gt_norm']) > 100 else ''}")
        lines.append(f"     PRED:{s['pred_norm'][:100]}{'...' if len(s['pred_norm']) > 100 else ''}")
    lines.append("")

    lines.append("--- 8. Per-Sample Breakdown (CER, WER, Edit Ops) ---")
    for s in raw_samples:
        co = s["char_ops"]
        wo = s["word_ops"]
        gt_len = len(s["gt_norm"])
        pred_len = len(s["pred_norm"])
        gt_words = len(s["gt_norm"].split())
        pred_words = len(s["pred_norm"].split())
        err_chars = co["insertions"] + co["deletions"] + co["substitutions"]
        err_words = wo["insertions"] + wo["deletions"] + wo["substitutions"]
        lines.append(f"  {s['img']}")
        lines.append(f"    CER={s['cer']:.4f}  WER={s['wer']:.4f}")
        lines.append(f"    CHAR  GT={gt_len:3d} PRED={pred_len:3d}  I={co['insertions']:3d} D={co['deletions']:3d} S={co['substitutions']:3d} M={co['matches']:3d}  ERR={err_chars:3d}")
        lines.append(f"    WORD  GT={gt_words:3d} PRED={pred_words:3d}  I={wo['insertions']:3d} D={wo['deletions']:3d} S={wo['substitutions']:3d} M={wo['matches']:3d}  ERR={err_words:3d}")
        lines.append(f"    CER_FORMULA: {err_chars}/{gt_len} = {s['cer']:.4f}")
        lines.append(f"    WER_FORMULA: {err_words}/{gt_words} = {s['wer']:.4f}")
    lines.append("")

    lines.append("--- 9. Per-Sample Detailed Error Lists ---")
    for s in raw_samples:
        lines.append(f"  {s['img']}  (CER={s['cer']:.4f} WER={s['wer']:.4f})")
        if s["char_errors"]:
            lines.append("    CHAR ERRORS:")
            for typ, g, p in s["char_errors"]:
                label = {"S": "SUB", "I": "INS", "D": "DEL"}[typ]
                lines.append(f"      [{label}] '{g}' -> '{p}'")
        if s["word_errors"]:
            lines.append("    WORD ERRORS:")
            for typ, g, p in s["word_errors"]:
                label = {"S": "SUB", "I": "INS", "D": "DEL"}[typ]
                lines.append(f"      [{label}] '{g}' -> '{p}'")
        if not s["char_errors"] and not s["word_errors"]:
            lines.append("    (no errors)")
        lines.append("")

    report = "\n".join(lines)
    print(report)

    with open(args.output, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nAnalysis saved to {args.output}")


if __name__ == "__main__":
    main()


# python eval/analyze_errors.py eval/eval_results_hf_100.txt --output eval/error_analysis_hf_100.txt 