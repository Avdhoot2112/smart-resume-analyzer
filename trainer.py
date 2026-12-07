"""
trainer.py - Offline NLP Training, Calibration, Cross-Validation & Benchmarking Script.

Trains:
1. TF-IDF + Laplace-smoothed Multinomial Naive Bayes & Centroid Role Classifier
2. Role-discriminative Keyword Importance (IDF + log-odds weights)
3. Regularized Ridge Regression Quality Calibrator (8 structural/lexical features)

Evaluates:
- Stratified K-Fold Cross-Validation accuracy & macro-F1 on role prediction
- Quality calibrator MAE & RMSE
- Adversarial word-boundary precision & alias recall tests
- Inference throughput (ms / resume)

Persists artifacts to:
- models/resume_nlp_model.json
- models/training_metrics.json
"""

from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
import math
import os
import re
import time
from typing import Any, Dict, List, Tuple

import numpy as np

from keywords_taxonomy import (
    ACTION_VERB_LEMMAS,
    SKILL_ALIASES,
    TARGET_ROLES,
    get_all_canonical_skills,
)
from nlp_model import (
    DEFAULT_MODEL_PATH,
    FastSkillExtractor,
    TrainedResumeModel,
    tokenize_for_ml,
)
from training_corpus import ADVERSARIAL_BOUNDARY_CASES, TRAINING_RESUMES

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
METRICS_PATH = os.path.join(MODELS_DIR, "training_metrics.json")


def extract_quality_features(
    text: str, skill_extractor: FastSkillExtractor
) -> List[float]:
    """
    Extract 8 normalized structural & lexical quality features from resume text:
    0: contact_completeness (email, phone, linkedin/github) [0..1]
    1: education_signal [0..1]
    2: action_verb_density (unique verb lemmas / 6) [0..1]
    3: metric_density (quantified metrics / 4) [0..1]
    4: skill_breadth (detected skills / 15) [0..1]
    5: project_signal [0..1]
    6: certification_signal [0..1]
    7: length_optimality (smooth bell around 450 words) [0..1]
    """
    has_email = bool(
        re.search(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,7}\b", text)
    )
    has_phone = bool(re.search(r"(?:\+?\d[\d\s-]{8,14}\d)", text))
    has_links = bool(re.search(r"(?:linkedin\.com/in/|github\.com/)", text, re.IGNORECASE))
    contact_ratio = (int(has_email) + int(has_phone) + int(has_links)) / 3.0

    has_edu_hdr = bool(re.search(r"\b(?:education|academics?|qualifications?)\b", text, re.IGNORECASE))
    has_deg = bool(
        re.search(
            r"\b(?:b\.?tech|b\.?e\.?|bca|mca|m\.?tech|b\.?sc|m\.?sc|m\.?s\.?|bachelor|master|diploma|cgpa|gpa|\d{2}%)\b",
            text,
            re.IGNORECASE,
        )
    )
    edu_signal = 0.5 * int(has_edu_hdr) + 0.5 * int(has_deg)

    tokens = re.findall(r"[a-z]+(?:-[a-z]+)?", text.lower())
    verb_lemmas = {ACTION_VERB_LEMMAS[t] for t in tokens if t in ACTION_VERB_LEMMAS}
    verb_density = min(1.0, len(verb_lemmas) / 6.0)

    metric_matches = re.findall(
        r"(?:\b\d+(?:\.\d+)?%|\$\d[\d,]*|₹\d[\d,]*|\b\d+x\b|\b\d[\d,]*\+? (?:users|clients|customers|requests|queries|stores|teams|models|pods|nodes|accounts|leads|records|invoices|ms|fps|hours)\b)",
        text,
        re.IGNORECASE,
    )
    metric_density = min(1.0, len(metric_matches) / 4.0)

    detected_skills, _, _ = skill_extractor.extract(text)
    skill_breadth = min(1.0, len(detected_skills) / 15.0)

    proj_signal = 1.0 if re.search(r"\b(?:projects?|built with|developed)\b", text, re.IGNORECASE) else 0.0
    cert_signal = (
        1.0
        if re.search(
            r"\b(?:certifications?|certified|coursera|udemy|nptel|hackathon|specialist|associate)\b",
            text,
            re.IGNORECASE,
        )
        else 0.0
    )

    word_count = len(text.split())
    if 150 <= word_count <= 800:
        length_opt = 1.0
    else:
        length_opt = math.exp(-(((word_count - 250) / 180.0) ** 2))

    return [
        contact_ratio,
        edu_signal,
        verb_density,
        metric_density,
        skill_breadth,
        proj_signal,
        cert_signal,
        length_opt,
    ]


def fit_model_on_samples(
    samples: List[Dict[str, Any]], skill_extractor: FastSkillExtractor
) -> Dict[str, Any]:
    """Train TF-IDF + Multinomial NB + Centroid Role Classifier & Ridge Quality Calibrator."""
    roles = list(TARGET_ROLES.keys())

    # 1. Tokenize samples and build vocabulary
    tokenized_docs: List[List[str]] = []
    doc_roles: List[str] = []
    doc_freq: Counter = Counter()

    for sample in samples:
        skills, _, _ = skill_extractor.extract(sample["text"])
        toks = tokenize_for_ml(sample["text"], detected_skills=skills)
        tokenized_docs.append(toks)
        doc_roles.append(sample["role"])
        doc_freq.update(set(toks))

    # Keep tokens seen at least once (small curated corpus)
    vocab_tokens = sorted(doc_freq.keys())
    vocab = {tok: idx for idx, tok in enumerate(vocab_tokens)}
    n_docs = len(samples)
    v_size = len(vocab)

    # Smooth IDF
    idf = [
        math.log((1.0 + n_docs) / (1.0 + doc_freq[tok])) + 1.0
        for tok in vocab_tokens
    ]

    # 2. Multinomial Naive Bayes parameters (Laplace smoothing alpha=0.5)
    alpha = 0.5
    role_counts: Counter = Counter(doc_roles)
    class_token_counts: Dict[str, np.ndarray] = {
        r: np.zeros(v_size, dtype=np.float64) for r in roles
    }
    class_tfidf_sums: Dict[str, np.ndarray] = {
        r: np.zeros(v_size, dtype=np.float64) for r in roles
    }

    for toks, role in zip(tokenized_docs, doc_roles):
        tf = Counter(toks)
        vec = np.zeros(v_size, dtype=np.float64)
        for tok, cnt in tf.items():
            idx = vocab[tok]
            class_token_counts[role][idx] += cnt
            vec[idx] = (1.0 + math.log(cnt)) * idf[idx]
        norm = np.linalg.norm(vec)
        if norm > 0:
            vec /= norm
        class_tfidf_sums[role] += vec

    class_log_priors: Dict[str, float] = {}
    class_log_likelihoods: Dict[str, List[float]] = {}
    role_centroids: Dict[str, List[float]] = {}

    for role in roles:
        class_log_priors[role] = math.log(role_counts[role] / max(n_docs, 1))
        counts = class_token_counts[role]
        denom = float(counts.sum()) + alpha * v_size
        probs = (counts + alpha) / denom
        class_log_likelihoods[role] = [round(float(math.log(p)), 6) for p in probs]

        centroid = class_tfidf_sums[role]
        c_norm = float(np.linalg.norm(centroid))
        if c_norm > 0:
            centroid = centroid / c_norm
        role_centroids[role] = [round(float(x), 6) for x in centroid]

    # 3. Role-discriminative Keyword Importance (based on role specificity + corpus frequency)
    skill_role_appearances: Counter = Counter()
    for role, reqs in TARGET_ROLES.items():
        for s in reqs:
            skill_role_appearances[s] += 1

    keyword_importance: Dict[str, Dict[str, float]] = {}
    for role, reqs in TARGET_ROLES.items():
        role_imp: Dict[str, float] = {}
        for skill in reqs:
            skill_tok = f"skill__{skill.lower().replace(' ', '_')}"
            idx = vocab.get(skill_tok)
            specificity = 1.0 / skill_role_appearances[skill]  # 1.0 if unique to role, 0.5 if shared across 2
            corp_idf = idf[idx] if idx is not None else 2.0
            role_imp[skill] = round(0.6 * specificity + 0.4 * min(corp_idf / 4.0, 1.0), 4)
        keyword_importance[role] = role_imp

    # 4. Ridge Regression Quality Calibrator
    X_rows = [
        extract_quality_features(sample["text"], skill_extractor) for sample in samples
    ]
    y_vals = [float(sample["target_score"]) for sample in samples]
    X = np.array(X_rows, dtype=np.float64)
    y = np.array(y_vals, dtype=np.float64)

    # Augment X with bias column
    ones = np.ones((X.shape[0], 1), dtype=np.float64)
    X_aug = np.hstack([X, ones])
    reg_lambda = 0.25
    eye = np.eye(X_aug.shape[1], dtype=np.float64)
    eye[-1, -1] = 0.0  # Do not regularize bias
    theta = np.linalg.solve(X_aug.T @ X_aug + reg_lambda * eye, X_aug.T @ y)

    quality_weights = [round(float(w), 6) for w in theta[:-1]]
    quality_bias = round(float(theta[-1]), 6)

    return {
        "roles": roles,
        "vocab": vocab,
        "idf": [round(float(x), 6) for x in idf],
        "class_log_priors": {k: round(v, 6) for k, v in class_log_priors.items()},
        "class_log_likelihoods": class_log_likelihoods,
        "role_centroids": role_centroids,
        "keyword_importance": keyword_importance,
        "quality_weights": quality_weights,
        "quality_bias": quality_bias,
    }


def evaluate_cross_validation(
    samples: List[Dict[str, Any]], skill_extractor: FastSkillExtractor, n_folds: int = 4
) -> Dict[str, Any]:
    """Run Stratified K-Fold Cross-Validation for Role Classification & Quality Calibration."""
    by_role: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        by_role[sample["role"]].append(sample)

    folds: List[List[Dict[str, Any]]] = [[] for _ in range(n_folds)]
    for role, items in by_role.items():
        for idx, item in enumerate(items):
            folds[idx % n_folds].append(item)

    y_true: List[str] = []
    y_pred: List[str] = []
    sq_errors: List[float] = []
    abs_errors: List[float] = []

    for fold_idx in range(n_folds):
        val_set = folds[fold_idx]
        train_set = [item for i, f in enumerate(folds) if i != fold_idx for item in f]

        fold_dict = fit_model_on_samples(train_set, skill_extractor)
        fold_model = TrainedResumeModel(fold_dict)

        for item in val_set:
            skills, _, _ = skill_extractor.extract(item["text"])
            pred = fold_model.predict_role(item["text"], detected_skills=skills)
            y_true.append(item["role"])
            y_pred.append(pred["predicted_role"])

            feats = extract_quality_features(item["text"], skill_extractor)
            q_pred = fold_model.predict_quality(feats)["ml_quality_score"]
            err = q_pred - float(item["target_score"])
            abs_errors.append(abs(err))
            sq_errors.append(err * err)

    correct = sum(1 for t, p in zip(y_true, y_pred) if t == p)
    accuracy = correct / max(len(y_true), 1)

    # Macro-F1 per role
    f1_per_role: Dict[str, float] = {}
    for role in TARGET_ROLES:
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == role and p == role)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != role and p == role)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == role and p != role)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_per_role[role] = round(f1, 4)

    macro_f1 = sum(f1_per_role.values()) / len(f1_per_role)
    mae = sum(abs_errors) / max(len(abs_errors), 1)
    rmse = math.sqrt(sum(sq_errors) / max(len(sq_errors), 1))

    return {
        "cv_folds": n_folds,
        "cv_samples": len(y_true),
        "role_accuracy": round(accuracy, 4),
        "role_macro_f1": round(macro_f1, 4),
        "f1_per_role": f1_per_role,
        "quality_mae": round(mae, 2),
        "quality_rmse": round(rmse, 2),
    }


def validate_adversarial_boundaries(skill_extractor: FastSkillExtractor) -> Dict[str, Any]:
    """Verify zero false positives & 100% alias/symbol recall on boundary edge cases."""
    passed = 0
    failures: List[str] = []

    for idx, case in enumerate(ADVERSARIAL_BOUNDARY_CASES):
        detected, _, _ = skill_extractor.extract(case["text"])
        detected_set = set(detected)
        ok = True
        for forbidden in case.get("forbidden_skills", []):
            if forbidden in detected_set:
                ok = False
                failures.append(f"Case {idx}: false positive '{forbidden}' in '{case['text']}'")
        for required in case.get("required_skills", []):
            if required not in detected_set:
                ok = False
                failures.append(f"Case {idx}: missed required '{required}' in '{case['text']}'")
        if ok:
            passed += 1

    return {
        "total_cases": len(ADVERSARIAL_BOUNDARY_CASES),
        "passed_cases": passed,
        "failures": failures,
    }


def train_and_save(
    model_path: str = DEFAULT_MODEL_PATH,
    metrics_path: str = METRICS_PATH,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train full model, evaluate CV & adversarial accuracy, benchmark speed, and save artifacts."""
    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    os.makedirs(os.path.dirname(metrics_path), exist_ok=True)

    skill_extractor = FastSkillExtractor()

    # 1. Cross-Validation Evaluation
    cv_metrics = evaluate_cross_validation(TRAINING_RESUMES, skill_extractor, n_folds=4)

    # 2. Train Final Production Model on Full Corpus
    t0 = time.perf_counter()
    model_data = fit_model_on_samples(TRAINING_RESUMES, skill_extractor)
    train_ms = (time.perf_counter() - t0) * 1000.0

    # 3. Adversarial Boundary Validation
    boundary_metrics = validate_adversarial_boundaries(skill_extractor)

    # 4. Throughput Benchmark
    trained_model = TrainedResumeModel(model_data)
    bench_start = time.perf_counter()
    iterations = 5
    for _ in range(iterations):
        for sample in TRAINING_RESUMES:
            skills, _, _ = skill_extractor.extract(sample["text"])
            trained_model.predict_role(sample["text"], detected_skills=skills)
            feats = extract_quality_features(sample["text"], skill_extractor)
            trained_model.predict_quality(feats)
    total_evals = iterations * len(TRAINING_RESUMES)
    avg_ms_per_resume = ((time.perf_counter() - bench_start) * 1000.0) / total_evals

    total_canonical_skills = len(get_all_canonical_skills())
    total_aliases = len(SKILL_ALIASES)

    metrics = {
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "corpus_size": len(TRAINING_RESUMES),
        "vocab_size": len(model_data["vocab"]),
        "total_canonical_skills": total_canonical_skills,
        "total_aliases": total_aliases,
        "total_action_verbs": len(ACTION_VERB_LEMMAS),
        "training_time_ms": round(train_ms, 2),
        "avg_inference_ms_per_resume": round(avg_ms_per_resume, 3),
        "cross_validation": cv_metrics,
        "boundary_validation": boundary_metrics,
    }

    model_data["metadata"] = metrics

    with open(model_path, "w", encoding="utf-8") as f:
        json.dump(model_data, f, indent=2)

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return model_data, metrics


if __name__ == "__main__":
    _, summary = train_and_save()
    print("=" * 72)
    print("SMART RESUME ANALYZER - OFFLINE NLP MODEL TRAINING REPORT")
    print("=" * 72)
    print(f"Training Corpus:       {summary['corpus_size']} labeled resumes")
    print(f"Vocabulary Size:       {summary['vocab_size']} weighted n-grams & skill tokens")
    print(f"Canonical Keywords:    {summary['total_canonical_skills']} technical skills")
    print(f"Alias Mappings:        {summary['total_aliases']} synonym/abbreviation rules")
    print(f"Action Verb Forms:     {summary['total_action_verbs']} inflected forms")
    print(f"Training Time:         {summary['training_time_ms']} ms")
    print(f"Inference Speed:       {summary['avg_inference_ms_per_resume']} ms / resume")
    cv = summary["cross_validation"]
    print(f"4-Fold CV Role Acc:    {cv['role_accuracy'] * 100:.1f}% (Macro F1: {cv['role_macro_f1']:.3f})")
    print(f"Quality Calibrator:    MAE = {cv['quality_mae']} pts | RMSE = {cv['quality_rmse']} pts")
    bv = summary["boundary_validation"]
    print(f"Boundary Validation:   {bv['passed_cases']}/{bv['total_cases']} passed")
    if bv["failures"]:
        for fail in bv["failures"]:
            print(f"  [FAIL] {fail}")
    print(f"Saved model artifact:  {DEFAULT_MODEL_PATH}")
    print("=" * 72)
