import os
import json
import argparse
import numpy as np

from metrics import (
    qa_f1_score,
    rouge_zh_score,
    qa_f1_zh_score,
    rouge_score,
    classification_score,
    retrieval_score,
    retrieval_zh_score,
    count_score,
    code_sim_score,
)

dataset2metric = {
    "narrativeqa": qa_f1_score,
    "qasper": qa_f1_score,
    "multifieldqa_en": qa_f1_score,
    "multifieldqa_zh": qa_f1_zh_score,
    "hotpotqa": qa_f1_score,
    "2wikimqa": qa_f1_score,
    "musique": qa_f1_score,
    "dureader": rouge_zh_score,
    "gov_report": rouge_score,
    "qmsum": rouge_score,
    "multi_news": rouge_score,
    "vcsum": rouge_zh_score,
    "trec": classification_score,
    "triviaqa": qa_f1_score,
    "samsum": rouge_score,
    "lsht": classification_score,
    "passage_retrieval_en": retrieval_score,
    "passage_count": count_score,
    "passage_retrieval_zh": retrieval_zh_score,
    "lcc": code_sim_score,
    "repobench-p": code_sim_score,
}

_FIRST_LINE_DATASETS = frozenset({"trec", "triviaqa", "samsum", "lsht"})

def parse_args(args=None):
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', type=str, default=None)
    parser.add_argument('--e', action='store_true', help="Evaluate on LongBench-E")
    return parser.parse_args(args)


def score_prediction(dataset, prediction, ground_truths, all_classes, metric=None):
    if dataset in _FIRST_LINE_DATASETS:
        prediction = prediction.lstrip('\n').split('\n', 1)[0]
    metric = metric or dataset2metric[dataset]
    return max(
        (
            metric(prediction, ground_truth, all_classes=all_classes)
            for ground_truth in ground_truths
        ),
        default=0.0,
    )


def scorer_e(dataset, predictions, answers, lengths, all_classes):
    scores = {"0-4k": [], "4-8k": [], "8k+": []}
    metric = dataset2metric[dataset]
    for (prediction, ground_truths, length) in zip(predictions, answers, lengths):
        score = score_prediction(
            dataset, prediction, ground_truths, all_classes, metric
        )
        if length < 4000:
            scores["0-4k"].append(score)
        elif length < 8000:
            scores["4-8k"].append(score)
        else:
            scores["8k+"].append(score)
    for key in scores.keys():
        scores[key] = round(100 * np.mean(scores[key]), 2)
    return scores

def scorer(dataset, predictions, answers, all_classes):
    total_score = 0.
    metric = dataset2metric[dataset]
    for (prediction, ground_truths) in zip(predictions, answers):
        score = score_prediction(
            dataset, prediction, ground_truths, all_classes, metric
        )
        total_score += score
    return round(100 * total_score / len(predictions), 2)


def score_file(dataset, path, extended=False):
    metric = dataset2metric[dataset]
    total_score = 0.0
    count = 0
    buckets = {"0-4k": [0.0, 0], "4-8k": [0.0, 0], "8k+": [0.0, 0]}

    with open(path, "r", encoding="utf-8") as prediction_file:
        for line in prediction_file:
            if not line.strip():
                continue
            data = json.loads(line)
            score = score_prediction(
                dataset,
                data["pred"],
                data["answers"],
                data["all_classes"],
                metric,
            )
            if extended:
                length = data["length"]
                bucket = "0-4k" if length < 4000 else "4-8k" if length < 8000 else "8k+"
                buckets[bucket][0] += score
                buckets[bucket][1] += 1
            else:
                total_score += score
                count += 1

    if extended:
        return {
            bucket: round(100 * total / bucket_count, 2) if bucket_count else 0.0
            for bucket, (total, bucket_count) in buckets.items()
        }
    if not count:
        raise ValueError(f"No predictions found in {path}")
    return round(100 * total_score / count, 2)

if __name__ == '__main__':
    args = parse_args()
    scores = dict()
    if args.e:
        path = f"pred_e/{args.model}/"
    else:
        path = f"pred/{args.model}/"
    all_files = sorted(
        entry.name
        for entry in os.scandir(path)
        if entry.is_file() and entry.name.endswith(".jsonl")
    )
    print("Evaluating on:", all_files)
    for filename in all_files:
        dataset = filename.split('.')[0]
        scores[dataset] = score_file(
            dataset, os.path.join(path, filename), extended=args.e
        )
    if args.e:
        out_path = f"pred_e/{args.model}/result.json"
    else:
        out_path = f"pred/{args.model}/result.json"
    with open(out_path, "w") as f:
        json.dump(scores, f, ensure_ascii=False, indent=4)
