"""
nlp_model.py - High-speed single-pass NLP skill extractor, spaCy EntityRuler builder,
and trained TF-IDF + Multinomial Naive Bayes role classifier & quality calibrator.
"""

import json
import math
import os
import re
from typing import Any, Dict, List, Optional, Set, Tuple

from keywords_taxonomy import (
    CASE_SENSITIVE_SKILLS,
    SKILL_ALIASES,
    SOFT_SKILLS,
    TARGET_ROLES,
    get_all_canonical_skills,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(BASE_DIR, "models", "resume_nlp_model.json")

# Lookaround boundaries supporting symbols like C++, C#, .NET, Node.js, A/B Testing
# while still allowing trailing sentence punctuation (e.g., "Python." or "C++.")
_LEFT_BOUNDARY = r"(?<![A-Za-z0-9_+#.])"
_RIGHT_BOUNDARY = r"(?![A-Za-z0-9_+#])(?!\.[A-Za-z0-9])"


def tokenize_for_ml(text: str, detected_skills: Optional[List[str]] = None) -> List[str]:
    """
    Extract normalized unigrams, bigrams, and canonical skill tokens for TF-IDF / NB classification.
    """
    cleaned = re.sub(r"[^a-z0-9+#.\s/-]", " ", text.lower())
    raw_tokens = [t.strip("./-") for t in cleaned.split() if len(t.strip("./-")) >= 2]
    tokens: List[str] = list(raw_tokens)

    # Add bigrams for phrase context (e.g., "power bi", "unit testing", "model evaluation")
    for i in range(len(raw_tokens) - 1):
        tokens.append(f"{raw_tokens[i]}_{raw_tokens[i + 1]}")

    # Inject canonical skill tokens (weighted x2) so aliases like 'k8s' or 'postgres'
    # reinforce their canonical role representation
    if detected_skills:
        for skill in detected_skills:
            norm_skill = f"skill__{skill.lower().replace(' ', '_')}"
            tokens.append(norm_skill)
            tokens.append(norm_skill)

    return tokens


class FastSkillExtractor:
    """
    Single-pass compiled regex extractor for 150+ canonical technical skills,
    200+ aliases, and soft skills with strict boundary safety.
    """

    def __init__(self) -> None:
        self._surface_to_canonical: Dict[str, str] = {}
        self._cs_surface_to_canonical: Dict[str, str] = {}
        self._ci_pattern: Optional[re.Pattern] = None
        self._cs_pattern: Optional[re.Pattern] = None
        self._soft_pattern: Optional[re.Pattern] = None
        self._soft_map: Dict[str, str] = {}
        self._compile_patterns()

    def _compile_patterns(self) -> None:
        ci_terms: Set[str] = set()
        cs_terms: Set[str] = set()

        for canonical in get_all_canonical_skills():
            if canonical in CASE_SENSITIVE_SKILLS:
                cs_terms.add(canonical)
                self._cs_surface_to_canonical[canonical] = canonical
            else:
                ci_terms.add(canonical)
                self._surface_to_canonical[canonical.lower()] = canonical

        for alias, canonical in SKILL_ALIASES.items():
            alias_l = alias.lower()
            ci_terms.add(alias_l)
            self._surface_to_canonical[alias_l] = canonical

        # Sort longest-first so multi-word and dotted forms (e.g., "React.js", "Tailwind CSS")
        # take precedence over shorter substrings
        ci_sorted = sorted(ci_terms, key=lambda s: (-len(s), s))
        cs_sorted = sorted(cs_terms, key=lambda s: (-len(s), s))

        if ci_sorted:
            ci_alt = "|".join(re.escape(t) for t in ci_sorted)
            self._ci_pattern = re.compile(
                rf"{_LEFT_BOUNDARY}(?:{ci_alt}){_RIGHT_BOUNDARY}",
                re.IGNORECASE,
            )

        if cs_sorted:
            cs_alt = "|".join(re.escape(t) for t in cs_sorted)
            self._cs_pattern = re.compile(
                rf"{_LEFT_BOUNDARY}(?:{cs_alt}){_RIGHT_BOUNDARY}"
            )

        soft_sorted = sorted(SOFT_SKILLS, key=lambda s: (-len(s), s))
        for s in soft_sorted:
            self._soft_map[s.lower()] = s
        if soft_sorted:
            soft_alt = "|".join(re.escape(s) for s in soft_sorted)
            self._soft_pattern = re.compile(
                rf"{_LEFT_BOUNDARY}(?:{soft_alt}){_RIGHT_BOUNDARY}",
                re.IGNORECASE,
            )

    def extract(self, text: str) -> Tuple[List[str], Dict[str, Set[str]], List[str]]:
        """
        Extract technical skills, surface forms per canonical skill, and soft skills in one pass.
        Returns: (sorted_canonical_skills, canonical_to_surface_forms, sorted_soft_skills)
        """
        if not text:
            return [], {}, []

        found_skills: Set[str] = set()
        surface_map: Dict[str, Set[str]] = {}

        if self._ci_pattern is not None:
            for match in self._ci_pattern.finditer(text):
                matched_text = match.group(0)
                canonical = self._surface_to_canonical.get(matched_text.lower())
                if canonical:
                    found_skills.add(canonical)
                    surface_map.setdefault(canonical, set()).add(matched_text)

        if self._cs_pattern is not None:
            for match in self._cs_pattern.finditer(text):
                matched_text = match.group(0)
                canonical = self._cs_surface_to_canonical.get(matched_text)
                if canonical:
                    found_skills.add(canonical)
                    surface_map.setdefault(canonical, set()).add(matched_text)

        found_soft: Set[str] = set()
        if self._soft_pattern is not None:
            for match in self._soft_pattern.finditer(text):
                canonical_soft = self._soft_map.get(match.group(0).lower())
                if canonical_soft:
                    found_soft.add(canonical_soft)

        return sorted(found_skills), surface_map, sorted(found_soft)


def build_spacy_ruler_pipeline(base_model: str = "en_core_web_sm"):
    """
    Build a spaCy NLP pipeline enriched with an EntityRuler for technical skills
    and academic degrees. Works completely offline via spacy.blank('en') fallback.
    """
    try:
        import spacy
    except ImportError:
        return None

    try:
        nlp = spacy.load(base_model)
    except Exception:
        nlp = spacy.blank("en")

    if "entity_ruler" not in nlp.pipe_names:
        ruler_config = {"overwrite_ents": False}
        if "ner" in nlp.pipe_names:
            ruler = nlp.add_pipe("entity_ruler", before="ner", config=ruler_config)
        else:
            ruler = nlp.add_pipe("entity_ruler", config=ruler_config)

        patterns: List[Dict[str, Any]] = []
        # Add multi-word & case-insensitive skills (excluding 1-2 char ambiguous tokens)
        for skill in sorted(get_all_canonical_skills()):
            if skill in CASE_SENSITIVE_SKILLS:
                patterns.append({"label": "SKILL", "pattern": skill, "id": skill})
            else:
                tokens = skill.split()
                if len(tokens) == 1:
                    patterns.append(
                        {"label": "SKILL", "pattern": [{"LOWER": skill.lower()}], "id": skill}
                    )
                else:
                    patterns.append(
                        {
                            "label": "SKILL",
                            "pattern": [{"LOWER": tok.lower()} for tok in tokens],
                            "id": skill,
                        }
                    )

        for alias, canonical in sorted(SKILL_ALIASES.items()):
            tokens = alias.split()
            if len(tokens) == 1:
                patterns.append(
                    {"label": "SKILL", "pattern": [{"LOWER": alias.lower()}], "id": canonical}
                )
            else:
                patterns.append(
                    {
                        "label": "SKILL",
                        "pattern": [{"LOWER": tok.lower()} for tok in tokens],
                        "id": canonical,
                    }
                )

        ruler.add_patterns(patterns)

    return nlp


class TrainedResumeModel:
    """
    Inference wrapper for the offline-trained TF-IDF + Multinomial Naive Bayes
    role classifier, keyword IDF importance weights, and Ridge quality calibrator.
    """

    def __init__(self, model_data: Optional[Dict[str, Any]] = None) -> None:
        self.loaded = False
        self.roles: List[str] = list(TARGET_ROLES.keys())
        self.vocab: Dict[str, int] = {}
        self.idf: List[float] = []
        self.class_log_priors: Dict[str, float] = {}
        self.class_log_likelihoods: Dict[str, List[float]] = {}
        self.role_centroids: Dict[str, List[float]] = {}
        self.keyword_importance: Dict[str, Dict[str, float]] = {}
        self.quality_weights: List[float] = []
        self.quality_bias: float = 0.0
        self.metadata: Dict[str, Any] = {}

        if model_data:
            self._load_dict(model_data)

    @classmethod
    def from_file(cls, model_path: str = DEFAULT_MODEL_PATH) -> "TrainedResumeModel":
        if os.path.exists(model_path):
            try:
                with open(model_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                return cls(data)
            except Exception:
                pass
        return cls(None)

    def _load_dict(self, data: Dict[str, Any]) -> None:
        self.roles = data.get("roles", list(TARGET_ROLES.keys()))
        self.vocab = data.get("vocab", {})
        self.idf = data.get("idf", [])
        self.class_log_priors = data.get("class_log_priors", {})
        self.class_log_likelihoods = data.get("class_log_likelihoods", {})
        self.role_centroids = data.get("role_centroids", {})
        self.keyword_importance = data.get("keyword_importance", {})
        self.quality_weights = data.get("quality_weights", [])
        self.quality_bias = float(data.get("quality_bias", 0.0))
        self.metadata = data.get("metadata", {})
        self.loaded = bool(self.vocab and self.class_log_likelihoods)

    def predict_role(
        self, text: str, detected_skills: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Predict best-fit target role and calibrated probabilities using the trained
        TF-IDF + Multinomial Naive Bayes & cosine-centroid ensemble.
        """
        if not self.loaded or not text.strip():
            # Graceful deterministic fallback using skill overlap
            detected_set = set(detected_skills or [])
            scores = {}
            for role, reqs in TARGET_ROLES.items():
                overlap = len(detected_set.intersection(reqs))
                scores[role] = overlap / max(len(reqs), 1)
            total = sum(scores.values()) or 1.0
            probs = {r: round((v / total) * 100.0, 1) for r, v in scores.items()}
            best = max(probs, key=lambda r: probs[r])
            return {
                "predicted_role": best,
                "role_confidence": probs[best],
                "role_probabilities": probs,
                "model_used": "heuristic_fallback",
            }

        tokens = tokenize_for_ml(text, detected_skills=detected_skills)
        tf_counts: Dict[int, float] = {}
        for tok in tokens:
            idx = self.vocab.get(tok)
            if idx is not None:
                tf_counts[idx] = tf_counts.get(idx, 0.0) + 1.0

        # Build sublinear TF-IDF vector (sparse)
        tfidf_vec: Dict[int, float] = {}
        norm_sq = 0.0
        for idx, count in tf_counts.items():
            val = (1.0 + math.log(count)) * self.idf[idx]
            tfidf_vec[idx] = val
            norm_sq += val * val
        norm = math.sqrt(norm_sq) or 1.0

        # Score each role: combine NB log-posterior (length-normalized) + cosine centroid similarity
        raw_logits: Dict[str, float] = {}
        token_total = sum(tf_counts.values()) or 1.0
        for role in self.roles:
            ll_vec = self.class_log_likelihoods[role]
            nb_score = self.class_log_priors[role]
            for idx, count in tf_counts.items():
                nb_score += (count / token_total) * 12.0 * ll_vec[idx]

            # Cosine similarity with trained role centroid
            centroid = self.role_centroids.get(role, [])
            cos_sim = 0.0
            if centroid:
                dot = sum(val * centroid[idx] for idx, val in tfidf_vec.items())
                cos_sim = dot / norm

            raw_logits[role] = nb_score + (6.0 * cos_sim)

        # Softmax with numerical stability
        max_logit = max(raw_logits.values())
        exp_scores = {r: math.exp(v - max_logit) for r, v in raw_logits.items()}
        exp_sum = sum(exp_scores.values()) or 1.0
        probs = {r: round((v / exp_sum) * 100.0, 1) for r, v in exp_scores.items()}

        best_role = max(probs, key=lambda r: probs[r])
        return {
            "predicted_role": best_role,
            "role_confidence": probs[best_role],
            "role_probabilities": probs,
            "model_used": "trained_tfidf_nb_ensemble",
        }

    def rank_missing_skills(self, target_role: str, missing_skills: List[str]) -> List[str]:
        """Order missing skills by trained role-discriminative importance descending."""
        weights = self.keyword_importance.get(target_role, {})
        if not weights:
            return missing_skills
        return sorted(missing_skills, key=lambda s: -weights.get(s, 0.5))

    def predict_quality(self, feature_vector: List[float]) -> Dict[str, Any]:
        """Predict calibrated quality score & readiness tier from normalized structural features."""
        if not self.quality_weights or len(feature_vector) != len(self.quality_weights):
            approx = round(min(max(sum(feature_vector) / max(len(feature_vector), 1) * 100.0, 0.0), 100.0), 1)
        else:
            raw = self.quality_bias + sum(
                w * x for w, x in zip(self.quality_weights, feature_vector)
            )
            approx = round(min(max(raw, 0.0), 100.0), 1)

        if approx >= 82.0:
            tier = "Job-Ready"
        elif approx >= 65.0:
            tier = "Competitive"
        elif approx >= 45.0:
            tier = "Developing"
        else:
            tier = "Needs Polish"

        return {"ml_quality_score": approx, "readiness_tier": tier}
