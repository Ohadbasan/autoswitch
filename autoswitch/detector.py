"""Model-based language identification engine (Neural CharGRU LM + wordfreq corpus model).
Zero hard-coded word lists."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import wordfreq

from .config import load_ignore_words
from .keycodes import KeyStroke, render_keystrokes
from .neural_lm import NeuralCharLM

# Map XKB layout codes to ISO 639-1 language codes used by models & wordfreq
LAYOUT_TO_LANG: Dict[str, str] = {
    "us": "en",
    "il": "he",
}

# Characters that unequivocally mark code, numbers, URLs, emails, or shell syntax
NON_PROSE_CHARS = set("0123456789_@=+*&|$#%^~\\<>")

# Natural outer punctuation per layout (used only to extract clean token for wordfreq lookup;
# the neural CharGRU always scores the full raw string including all punctuation & casing)
_OUTER_LEAD = set('(["{')
_OUTER_TRAIL_US = set('.,!?;:)]}"\'')
_OUTER_TRAIL_IL = set('.,!?;:)]}"')


@dataclass(frozen=True)
class CandidateScore:
    layout: str
    text: str
    lm_score: float
    zipf: float
    total: float


@dataclass(frozen=True)
class SwitchDecision:
    from_layout: str
    to_layout: str
    from_text: str
    to_text: str
    reason: str
    margin: float = 0.0


def _strip_outer_punct(text: str, layout: str) -> str:
    trail = _OUTER_TRAIL_US if layout == "us" else _OUTER_TRAIL_IL
    start = 0
    end = len(text)
    while start < end and text[start] in _OUTER_LEAD:
        start += 1
    while end > start and text[end - 1] in trail:
        end -= 1
    return text[start:end]


def _is_clean_script_token(core: str, lang: str) -> bool:
    """Verify `core` only uses valid script characters for `lang` before querying wordfreq,
    so wordfreq's internal regex tokenizer cannot silently ignore malformed punctuation."""
    if not core:
        return False
    if lang == "en":
        if core.startswith(("'", "-")) or core.endswith("-"):
            return False
        return all(("a" <= c.lower() <= "z") or c in ("'", "-") for c in core)
    if lang == "he":
        if core.startswith(("'", '"', "-")) or core.endswith("-"):
            return False
        return all(("\u05d0" <= c <= "\u05ea") or c in ("'", '"', "-") for c in core)
    return True


def _is_camel_case(text: str) -> bool:
    """Skip programming identifiers like camelCase or getElementById."""
    if len(text) < 3 or text.islower() or text.isupper():
        return False
    if text[0].isupper() and text[1:].islower():
        return False
    return any("a" <= c <= "z" for c in text) and any("A" <= c <= "Z" for c in text[1:])


class LanguageDetector:
    """Probabilistic layout detector backed by trained Neural CharGRU LMs + wordfreq."""

    def __init__(
        self,
        min_word_length: int = 2,
        models_dir: Optional[Path] = None,
        zipf_weight: float = 0.75,
        switch_margin: float = 2.05,
        min_target_lm: float = -3.85,
    ) -> None:
        self.min_word_length = max(2, min_word_length)
        self.zipf_weight = zipf_weight
        self.switch_margin = switch_margin
        self.min_target_lm = min_target_lm
        self.ignore_words: Set[str] = load_ignore_words()

        if models_dir is None:
            models_dir = Path(__file__).resolve().parent.parent / "models"
        self._models_dir = models_dir
        self._lms: Dict[str, NeuralCharLM] = {}
        self._load_models()

    def _load_models(self) -> None:
        for layout, lang in LAYOUT_TO_LANG.items():
            path = self._models_dir / f"char_lm_{lang}.npz"
            if path.is_file():
                self._lms[layout] = NeuralCharLM(path)

    def reload_user_lists(self) -> None:
        self.ignore_words = load_ignore_words()

    @property
    def loaded_layouts(self) -> List[str]:
        return list(self._lms.keys())

    @property
    def model_info(self) -> str:
        langs = [LAYOUT_TO_LANG[l] for l in self._lms]
        return f"CharGRU-LM({','.join(langs)}) + wordfreq"

    def score_candidate(self, text: str, layout: str) -> CandidateScore:
        lang = LAYOUT_TO_LANG[layout]
        lm = self._lms[layout]
        lm_score = lm.mean_log_prob(text)

        core = _strip_outer_punct(text, layout)
        zipf = 0.0
        # Allow standalone 1-char words (like 'i', 'a'), but ignore 1-char cores created by
        # stripping punctuation (like "t," from mistyped Hebrew 'את')
        allow_wordfreq = (len(core) >= 2) or (len(core) == 1 and core == text)
        if allow_wordfreq and _is_clean_script_token(core, lang):
            zipf = float(wordfreq.zipf_frequency(core, lang))
            # Handle hyphenated compounds naturally if compound isn't in wordfreq
            if zipf == 0.0 and "-" in core:
                parts = [p for p in core.split("-") if p]
                if len(parts) >= 2:
                    part_zipfs = [float(wordfreq.zipf_frequency(p, lang)) for p in parts]
                    if all(z > 0.0 for z in part_zipfs):
                        zipf = min(part_zipfs)

        total = lm_score + self.zipf_weight * zipf
        return CandidateScore(
            layout=layout,
            text=text,
            lm_score=lm_score,
            zipf=zipf,
            total=total,
        )

    def score_all(
        self,
        keys: List[KeyStroke],
        available_layouts: List[str],
    ) -> Dict[str, CandidateScore]:
        scores: Dict[str, CandidateScore] = {}
        for layout in available_layouts:
            if layout not in self._lms:
                continue
            text = render_keystrokes(keys, layout)
            if text:
                scores[layout] = self.score_candidate(text, layout)
        return scores

    def detect(
        self,
        keys: List[KeyStroke],
        current_layout: str,
        available_layouts: List[str],
        context_words: int = 0,
    ) -> Optional[SwitchDecision]:
        if current_layout not in self._lms:
            return None
        if len(keys) < self.min_word_length or len(keys) > 40:
            return None

        current_text = render_keystrokes(keys, current_layout)
        if not current_text:
            return None

        # Structural non-prose filters (digits, code operators, flags, camelCase, user-ignored)
        if any(c in NON_PROSE_CHARS for c in current_text):
            return None
        if current_text.startswith("-"):
            return None
        if current_text.lower() in self.ignore_words:
            return None
        if current_layout == "us" and _is_camel_case(current_text):
            return None

        cur_core = _strip_outer_punct(current_text, current_layout)
        if cur_core.lower() in self.ignore_words:
            return None

        scores = self.score_all(keys, available_layouts)
        cur_score = scores.get(current_layout)
        if cur_score is None:
            return None

        best_target: Optional[CandidateScore] = None
        best_margin = 0.0

        for layout, cand in scores.items():
            if layout == current_layout:
                continue
            if cand.text == current_text:
                continue
            tgt_core = _strip_outer_punct(cand.text, layout)
            if len(tgt_core) < self.min_word_length:
                continue

            # For OOV targets, ensure target is plausible under its own neural CharGRU LM
            if cand.zipf == 0.0 and cand.lm_score < self.min_target_lm:
                continue
            # Even for attested words, reject wildly malformed strings (e.g. bad punctuation)
            if cand.lm_score < -4.5:
                continue

            # Require stronger evidence for very short 2-char tokens, attested words in the
            # current language, or when already mid-sentence in the current layout (Bayesian
            # sentence-continuity prior).
            required_margin = self.switch_margin
            if len(tgt_core) == 2:
                required_margin += 0.65
            if cur_score.zipf >= 2.4 and cur_core == current_text:
                required_margin += 0.75
            if cur_score.zipf >= 3.5 and cur_score.lm_score >= -3.25:
                required_margin += 1.4
            if context_words >= 1:
                # Mid-sentence in current layout: require stronger evidence to switch
                required_margin += 1.45
                if cur_score.zipf >= 2.2:
                    required_margin += 0.5

            # Special case: target is clearly attested in target corpus (e.g. 'ubuntu', 'nginx')
            # while current layout rendering is completely absent from current corpus
            attested_vs_oov = (
                cand.zipf >= 2.5
                and cur_score.zipf == 0.0
                and len(tgt_core) >= 4
            )
            if attested_vs_oov and context_words == 0:
                required_margin = min(required_margin, 1.15)

            # When switching into an OOV word (typo / username), require strong neural LM margin
            # and zero corpus evidence in current layout
            if cand.zipf == 0.0:
                if cur_score.zipf > 0.0:
                    continue
                if current_layout == "us":
                    continue
                if (cand.lm_score - cur_score.lm_score) < 2.0:
                    continue

            margin = cand.total - cur_score.total
            if margin >= required_margin and margin > best_margin:
                best_margin = margin
                best_target = cand

        if best_target is None:
            return None

        reason = (
            f"model(Δ={best_margin:+.2f}, "
            f"lm:{cur_score.lm_score:.2f}->{best_target.lm_score:.2f}, "
            f"z:{cur_score.zipf:.1f}->{best_target.zipf:.1f})"
        )
        return SwitchDecision(
            from_layout=current_layout,
            to_layout=best_target.layout,
            from_text=current_text,
            to_text=best_target.text,
            reason=reason,
            margin=best_margin,
        )

    def should_back_correct(
        self,
        keys: List[KeyStroke],
        from_layout: str,
        to_layout: str,
    ) -> bool:
        """When the current word just triggered `from_layout -> to_layout`, decide whether
        an immediately preceding word (e.g. 'i'/'a', or ambiguous 'do'/'גם', 'fi'/'כן',
        're'/'רק', 'bang'/'נשמע', 'עם'/'go') was ALSO intended in `to_layout`.
        Returns False for genuine bilingual mid-sentence words (e.g. 'על' before 'github')."""
        if from_layout not in self._lms or to_layout not in self._lms:
            return False
        if len(keys) < 1 or len(keys) > 30:
            return False

        cur_text = render_keystrokes(keys, from_layout)
        tgt_text = render_keystrokes(keys, to_layout)
        if not cur_text or not tgt_text or cur_text == tgt_text:
            return False
        if any(c in NON_PROSE_CHARS for c in cur_text) or cur_text.startswith("-"):
            return False
        if cur_text.lower() in self.ignore_words:
            return False

        cur_sc = self.score_candidate(cur_text, from_layout)
        tgt_sc = self.score_candidate(tgt_text, to_layout)

        # Standalone 1-char prefix words (e.g. 'ן' -> 'i', 'ש' -> 'a')
        if len(keys) == 1:
            return (
                tgt_sc.zipf >= 6.5
                and tgt_sc.lm_score >= -3.7
                and (tgt_sc.total - cur_sc.total) >= 1.5
            )

        # Multi-char prefix words: genuinely attested in to_layout and competitive with from_layout
        return (
            tgt_sc.zipf >= 3.5
            and tgt_sc.lm_score >= -3.4
            and (tgt_sc.total - cur_sc.total) >= -1.2
        )
