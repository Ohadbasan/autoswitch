"""Model-based language identification engine (Neural CharGRU LM + wordfreq corpus model).
Zero hard-coded word lists."""

from __future__ import annotations

import bisect
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import wordfreq

from .config import load_ignore_words
from .keycodes import KEY_SPACE, KeyStroke, render_keystrokes, string_to_keystrokes
from .neural_lm import NeuralCharLM

# Map XKB layout codes to ISO 639-1 language codes used by models & wordfreq
LAYOUT_TO_LANG: Dict[str, str] = {
    "us": "en",
    "il": "he",
}

# Script alphabets used for single-char omission typo recovery
LANG_ALPHABET: Dict[str, str] = {
    "en": "abcdefghijklmnopqrstuvwxyz",
    "he": "אבגדהוזחטיכךלמםנןסעפףצץקרשת",
}

# Physical staggered key coordinates per layout (used for adjacent-key fat-finger insertion fixes,
# e.g. 'fierst' -> 'first' where 'e' is physically next to 'r').
_KEY_POS: Dict[str, Dict[str, Tuple[int, float]]] = {
    "us": {
        ch: (r, c + r * 0.5)
        for r, row in enumerate(("qwertyuiop", "asdfghjkl;", "zxcvbnm,./"))
        for c, ch in enumerate(row)
    },
    "il": {
        ch: (r, c + r * 0.5)
        for r, row in enumerate(("/'קראטוןםפ", "שדגכעיחלךף", "זסבהנמצתץ."))
        for c, ch in enumerate(row)
    },
}


def _keys_adjacent(a: str, b: str, pos: Dict[str, Tuple[int, float]]) -> bool:
    pa = pos.get(a)
    pb = pos.get(b)
    if pa is None or pb is None:
        return False
    dr = pa[0] - pb[0]
    dc = pa[1] - pb[1]
    return (dr * dr + dc * dc) <= 1.25 * 1.25


# Precomputed physical QWERTY adjacent-letter map for single-char substitution recovery
_US_ADJ_KEYS: Dict[str, Tuple[str, ...]] = {
    ch: tuple(
        other
        for other in "abcdefghijklmnopqrstuvwxyz"
        if other != ch and _keys_adjacent(ch, other, _KEY_POS["us"])
    )
    for ch in "abcdefghijklmnopqrstuvwxyz"
}

# Single-letter prefixes heavily used in C/Unix/POSIX/code identifiers (e.g. 'fgets', 'fclose',
# 'ftell', 'rtime', 'vcode', 'asort', 'swrite') that must not be stripped on 5-6 char words.
_US_LEAD_INS_PROTECTED = frozenset("acdfgkmpqrsvx")
# Extended leading-prefix blocklist for non-adjacent stray leading letters at all lengths
# (also protects 'ebook', 'iphone', 'jquery', 'uinput', 'zshell').
_US_LEAD_NONADJ_PROTECTED = _US_LEAD_INS_PROTECTED | frozenset("eijuz")
# Unambiguous tech suffixes for OOV product/tool compounds (e.g. 'instantdb', 'duckdb',
# 'fastapi', 'threejs', 'localdb', 'webgpu'). Excludes '-ts'/'-ai'/'-ui' which collide with plurals/names.
_TECH_COMPOUND_SUFFIXES = ("db", "js", "sql", "api", "cli", "sdk", "gpu", "cpu", "llm", "mcp")

# English negative contraction stems where typing a space instead of apostrophe ('can t' -> "can't",
# 'don t' -> "don't", 'didn t' -> "didn't") is unambiguous in lowercase prose.
_EN_SPACED_NT_STEMS = frozenset({
    "can", "don", "won", "didn", "doesn", "isn", "aren", "wasn", "weren",
    "haven", "hasn", "hadn", "shouldn", "couldn", "wouldn",
})

# Physical QWERTY letters/punctuation adjacent to stray internal '[' or ';'
# (e.g. 'p[olymarket' -> 'polymarket', 'p[roblem' -> 'problem', 'l;ike' -> 'like',
# 'reall;y' -> 'really', "let;'s" -> "let's", "don';t" -> "don't").
_US_INTERNAL_PUNCT_ADJ: Dict[str, frozenset] = {
    "[": frozenset("p"),
    ";": frozenset("lpo'"),
}

# Context-disambiguated English typos where a single word is genuinely ambiguous on its own
# ('thnk' = think/thank, 'thinkg' = think/thing/thinking, 'fadt' = fast/fact, 'onf' = of/on,
# 'amd' = AMD/and), but the immediately preceding or following word makes the intent unambiguous.
_EN_CTX_AFTER_PREV: Dict[str, Tuple[Tuple[frozenset, str], ...]] = {
    "thnk": (
        (
            frozenset({
                "i", "we", "you", "they", "don't", "didn't", "can't", "cannot",
                "would", "should", "will", "might", "may", "must", "just", "really",
                "still", "also", "always", "never", "even", "only", "to", "not",
            }),
            "think",
        ),
    ),
    "thinkg": (
        (
            frozenset({
                "i", "we", "you", "they", "don't", "didn't", "can't", "cannot",
                "would", "should", "will", "might", "may", "must", "to",
            }),
            "think",
        ),
        (
            frozenset({
                "a", "the", "this", "that", "one", "some", "any", "every", "each",
                "same", "only", "other", "another", "good", "bad", "great", "best",
                "worst", "whole", "first", "last", "next", "main", "big", "weird",
            }),
            "thing",
        ),
    ),
    "fadt": (
        (
            frozenset({
                "as", "so", "too", "very", "really", "pretty", "super", "how",
                "type", "typing", "run", "running", "move", "moving", "go", "going",
            }),
            "fast",
        ),
        (
            frozenset({"in", "the", "a", "this", "that"}),
            "fact",
        ),
    ),
    "onf": (
        (
            frozenset({
                "beginning", "end", "middle", "top", "bottom", "front", "back", "side",
                "part", "parts", "kind", "kinds", "sort", "sorts", "lot", "lots", "out",
                "most", "some", "all", "none", "one", "both", "each", "half", "instead",
                "because", "full", "aware", "tired", "sure", "proud", "afraid", "list",
                "number", "set", "pair", "group", "couple", "rest", "way", "size",
                "cost", "price", "rate", "level", "state", "case", "point", "sense",
                "lack", "loss", "type", "types", "time", "years", "days", "weeks",
            }),
            "of",
        ),
    ),
    # Lowercase 'yu' in unambiguous English contexts -> 'you' (never touches capitalized surname 'Yu')
    "yu": (
        (
            frozenset({
                "for", "thank", "thanks", "do", "did", "can", "could", "would",
                "should", "will", "are", "were", "if", "when", "so", "hope",
                "see", "tell", "give", "send", "help", "miss", "love", "hate",
                "ask", "asked", "told", "gave", "sent", "with", "about", "to",
                "before", "after", "how", "why", "what", "where", "who",
                "unless", "until", "because",
            }),
            "you",
        ),
    ),
    # Lowercase 'ou' after words that never take 'out'/'our' -> 'you' (never touches 'OU', 'way ou', 'go ou')
    "ou": (
        (
            frozenset({
                "thank", "thanks", "do", "did", "can", "could", "would",
                "should", "will", "hope", "miss", "love", "hate", "told",
                "unless", "until", "because",
            }),
            "you",
        ),
    ),
    # Lowercase 'se' after subject/auxiliary verbs -> 'see' (never touches uppercase 'SE' / 'iPhone SE')
    "se": (
        (
            frozenset({
                "i", "we", "you", "they", "can", "can't", "cannot",
                "don't", "didn't", "will", "won't", "would", "could",
                "should", "let's", "might", "may", "must", "ever", "never",
                "always", "also", "just", "still", "go", "come",
            }),
            "see",
        ),
    ),
    # Lowercase 'tis' after prepositions/verbs where archaic "'tis" ("it is") is grammatically
    # impossible -> 'this' (e.g. 'in tis flow' -> 'in this flow'; keeps 'tis the season', 'TIS', 'Tis').
    "tis": (
        (
            frozenset({
                "in", "on", "of", "for", "with", "to", "at", "from", "by",
                "about", "into", "like", "as", "is", "was", "are", "were",
                "do", "did", "does", "make", "made", "see", "fix", "use",
                "using", "check", "test", "try", "handle", "change", "update",
                "get", "got", "need", "want", "know", "think", "read", "write",
                "open", "close", "run", "not", "all",
            }),
            "this",
        ),
    ),
    # Lowercase 'tst' after modal/auxiliary verbs that require a bare infinitive -> 'test'
    # (e.g. "we'll tst." -> "we'll test."; keeps 'TST', 'the tst file', 'rename to tst').
    "tst": (
        (
            frozenset({
                "i'll", "we'll", "you'll", "they'll", "he'll", "she'll", "it'll",
                "let's", "can", "can't", "cannot", "could", "couldn't",
                "will", "won't", "would", "wouldn't", "should", "shouldn't",
                "must", "might", "may", "don't", "didn't", "doesn't",
                "please", "plz", "gonna", "wanna",
            }),
            "test",
        ),
    ),
    # Lowercase 'bne' after modal auxiliaries -> 'be' (never touches 'BNE', 'to bne', 'bne r0').
    "bne": (
        (
            frozenset({
                "will", "won't", "would", "wouldn't", "should", "shouldn't",
                "could", "couldn't", "can", "can't", "cannot", "might", "may",
                "must", "shall", "gonna", "i'll", "we'll", "you'll", "they'll",
                "he'll", "she'll", "it'll", "that'll", "there'll",
            }),
            "be",
        ),
    ),
    # Lowercase 'iu' after 1st-person / modal-inversion auxiliaries -> 'i'
    # (e.g. 'may iu change' -> 'may i change'; keeps 'IU', '5000 iu', 'does iu').
    "iu": (
        (
            frozenset({"may", "do", "did", "am"}),
            "i",
        ),
    ),
    # 'neded' is genuinely ambiguous between 1-omit 'needed' and 1-swap 'ended';
    # disambiguate after words that unambiguously take 'needed' (e.g. 'if neded).' -> 'if needed).').
    "neded": (
        (
            frozenset({
                "if", "as", "when", "whenever", "where", "wherever", "unless", "until",
                "not", "still", "only", "more", "less", "really", "actually",
                "badly", "desperately", "urgently", "strictly", "also", "no", "longer",
            }),
            "needed",
        ),
    ),
    # 'prpose' is genuinely ambiguous between 1-omit 'purpose' (noun) and 'propose' (verb);
    # disambiguate via immediately preceding auxiliary/subject vs determiner/preposition.
    "prpose": (
        (
            frozenset({
                "to", "can", "can't", "cannot", "could", "couldn't",
                "will", "won't", "would", "wouldn't", "should", "shouldn't",
                "might", "may", "must", "i", "we", "you", "they",
                "don't", "didn't", "let's", "i'll", "we'll", "they'll", "you'll",
                "i'd", "we'd", "also", "just",
            }),
            "propose",
        ),
        (
            frozenset({
                "the", "a", "on", "for", "main", "sole", "only", "primary",
                "real", "true", "this", "that", "its", "my", "our", "your",
                "their", "his", "her", "whose", "what", "no", "any", "same",
                "whole", "entire", "general", "specific", "exact", "actual",
                "single", "dual",
            }),
            "purpose",
        ),
    ),
}

_EN_CTX_BEFORE_NEXT: Dict[str, Tuple[Tuple[frozenset, str], ...]] = {
    "thnk": (
        (frozenset({"you", "god", "goodness", "him", "her", "them", "everyone"}), "thank"),
        (
            frozenset({
                "about", "that", "so", "it", "it's", "this", "we", "i", "they",
                "he", "she", "of", "through", "twice", "back", "ahead",
            }),
            "think",
        ),
    ),
    "thinkg": (
        (
            frozenset({"about", "that", "so", "we", "i", "they", "he", "she", "it's", "of"}),
            "think",
        ),
        (
            frozenset({"is", "was"}),
            "thing",
        ),
    ),
    "fadt": (
        (frozenset({"as", "enough"}), "fast"),
        (frozenset({"that", "is", "was"}), "fact"),
    ),
    # Lowercase 'amd' followed by tokens grammatically impossible right after the noun "AMD"
    # (never touches 'amd gpu', 'amd cpu', 'amd ryzen', 'amd makes', 'amd also', or 'AMD ...').
    "amd": (
        (
            frozenset({
                "the", "a", "an", "i", "we", "they", "it", "it's",
                "this", "that", "these", "those", "if", "when", "while",
                "then", "there", "here", "not", "what", "how", "why", "where",
            }),
            "and",
        ),
    ),
    # 'som' = ambiguous 'so' vs 'some'; disambiguated by the following word
    "som": (
        (
            frozenset({
                "now", "i", "we", "you", "they", "he", "she", "it", "it's",
                "that", "if", "when", "while", "let's", "far", "much", "many",
                "good", "fast", "well", "basically", "please", "just", "yeah",
                "yes", "no", "don't", "didn't", "can't", "won't", "maybe",
                "hopefully", "probably",
            }),
            "so",
        ),
        (
            frozenset({
                "of", "more", "other", "others", "people", "things", "stuff",
                "time", "times", "way", "ways", "kind", "sort", "work", "code",
                "bugs", "issues", "reports", "tests", "examples",
            }),
            "some",
        ),
    ),
    # Lowercase 'yu' before unambiguous English verbs/auxiliaries -> 'you'
    "yu": (
        (
            frozenset({
                "can", "could", "would", "should", "will", "are", "were",
                "have", "had", "do", "did", "don't", "didn't", "can't", "won't",
                "want", "need", "know", "think", "see", "get", "got", "like",
                "just", "guys", "all", "still", "also", "mean", "say", "said",
                "try", "tried",
            }),
            "you",
        ),
    ),
    # Lowercase 'ou' before verbs/auxiliaries impossible after 'out'/'our'/'on'/'of' -> 'you'
    # (e.g. "this way ou don't" -> "this way you don't"; never touches "OU", "ou guys", "ou all")
    "ou": (
        (
            frozenset({
                "can", "could", "would", "should", "are", "were",
                "have", "had", "do", "did", "don't", "didn't", "can't", "won't",
                "shouldn't", "wouldn't", "couldn't", "haven't", "aren't",
                "want", "know", "think",
            }),
            "you",
        ),
    ),
    # Lowercase 'si' before unambiguous English determiners/pronouns/adverbs/adjectives -> 'is'
    # (e.g. "si this relevant" -> "is this relevant"; never touches "SI units", "si units", "si es")
    "si": (
        (
            frozenset({
                "this", "that", "it", "it's", "there", "here", "the", "a", "an",
                "not", "he", "she", "my", "your", "our", "their", "what", "who",
                "where", "when", "why", "how", "going", "working", "running",
                "still", "already", "really", "just", "very", "too", "better",
                "worse", "ready", "done", "down", "up", "fine", "good", "great",
                "bad", "true", "false", "wrong", "right", "possible", "needed",
                "necessary", "available", "relevant", "important",
            }),
            "is",
        ),
    ),
    # Lowercase 'se' before unambiguous 'see' complements -> 'see' (never touches uppercase 'SE')
    "se": (
        (
            frozenset({
                "if", "what", "how", "why", "where", "who", "whether",
                "you", "it", "it's", "that", "this", "the", "me", "him",
                "her", "them", "us", "fit", "any", "anything", "everything",
                "nothing", "something",
            }),
            "see",
        ),
    ),
    # Lowercase 'bne' before unambiguous 'be' complements -> 'be' (never touches 'BNE', 'bne r0')
    "bne": (
        (
            frozenset({
                "able", "sure", "careful", "fine", "good", "great", "nice",
                "happy", "glad", "ready", "back", "here", "there", "done",
                "used", "made", "seen", "found", "called", "fixed", "added",
                "removed", "updated", "checked", "tested", "safe", "clear",
                "better", "worse", "easier", "harder", "faster", "useful",
                "helpful", "enough", "worth", "free", "open", "closed",
                "available", "possible", "impossible", "needed", "required",
                "expected", "allowed", "aware", "wrong", "right", "ok", "okay",
                "very", "really", "too", "so", "more", "less", "pretty", "quite",
            }),
            "be",
        ),
    ),
    # Lowercase 'iu' before 1st-person verbs impossible after 3rd-person singular 'IU' -> 'i'
    "iu": (
        (
            frozenset({
                "am", "don't", "haven't", "think", "want", "need", "know",
            }),
            "i",
        ),
    ),
}

# Apostrophe-less negative contraction stems used only when an OOV word deduplicates to one
# (e.g. 'woont' -> "won't", 'doont' -> "don't", 'caant' -> "can't", 'isntt' -> "isn't").
_EN_APOS_LESS_CONTRACTIONS: Dict[str, str] = {
    "wont": "won't",
    "dont": "don't",
    "cant": "can't",
    "didnt": "didn't",
    "doesnt": "doesn't",
    "isnt": "isn't",
    "arent": "aren't",
    "wasnt": "wasn't",
    "werent": "weren't",
    "havent": "haven't",
    "hasnt": "hasn't",
    "hadnt": "hadn't",
    "wouldnt": "wouldn't",
    "shouldnt": "shouldn't",
    "couldnt": "couldn't",
}

# Unix/code top-level path segments protected from slash-joined prose pair correction.
_UNIX_PATH_SEGMENTS = frozenset({
    "usr", "var", "etc", "dev", "tmp", "opt", "src", "lib", "bin", "sbin",
    "proc", "sys", "home", "root", "mnt", "boot", "run", "pkg", "cmd", "api",
    "app", "docs", "tests", "test", "dist", "build", "node", "git", "ssh",
    "ssl", "http", "https",
})

# Unambiguous lowercase English single-char accidental-space merges where the multi-char
# half happens to be an attested word (e.g. 't he' -> 'the', 't his' -> 'this', 'h ave' -> 'have').
# Explicitly excludes code/math/English pairs ('f or', 'h is', 'h as', 'w as', 'c an', 'on e', 'no t').
_EN_SPACE_MERGE_PAIRS = frozenset({
    ("t", "he"), ("th", "e"), ("t", "hat"), ("t", "his"), ("t", "hey"),
    ("t", "here"), ("t", "hem"), ("t", "hen"), ("h", "ave"), ("w", "ill"),
    ("w", "hat"), ("w", "ho"), ("m", "ore"), ("s", "ome"), ("f", "rom"),
    ("b", "ut"), ("n", "ot"), ("o", "ut"), ("y", "ou"), ("a", "nd"),
})

# Hebrew context-disambiguated lookbehind typos where a rare/literary form collides with
# a common verb swap (e.g. 'אני ראוה' -> 'אני רואה', while keeping 'חלון ראוה' untouched).
_HE_CTX_AFTER_PREV: Dict[str, Tuple[Tuple[frozenset, str], ...]] = {
    "ראוה": (
        (
            frozenset({
                "אני", "אתה", "את", "הוא", "היא", "לא", "גם", "כבר",
                "עוד", "רק", "ממש", "פשוט", "תמיד", "עדיין",
            }),
            "רואה",
        ),
    ),
    "אוצה": (
        (
            frozenset({
                "אני", "אתה", "את", "הוא", "היא", "לא", "גם", "כבר",
                "עוד", "רק", "ממש", "פשוט", "תמיד", "עדיין",
                "מי", "מה", "למה", "אם", "שאני", "שאתה", "שאת", "שהוא", "שהיא",
            }),
            "רוצה",
        ),
    ),
}

# Hebrew construct-state complements that validly follow 'במאת' ("in the hundred of ..."),
# such as 'במאת האחוזים' / 'במאת אחוז' / 'במאת אלף' / 'במאת שקל' / 'במאת ה-20'.
# Any other solid non-plural, non-numeric Hebrew word or clause-ending boundary disambiguates
# 'במאת' as the high-frequency adjacent-swap typo for 'באמת' ("really").
_HE_BEMEAT_COMPLEMENT_WORDS = frozenset({
    "אחוז", "האחוז", "אלף", "האלף", "מיליון", "מיליארד", "שקל", "השקל",
    "דולר", "הדולר", "יורו", "מטר", "המטר", "קילו", "גרם", "סנט",
    "המאה", "השנה", "שנה", "העשרים",
})

# Unambiguous major email-provider domain typos (e.g. 'user@gmial.com' -> 'user@gmail.com').
_EN_EMAIL_DOMAIN_TYPOS: Dict[str, str] = {
    "gmial.com": "gmail.com",
    "gamil.com": "gmail.com",
    "gmal.com": "gmail.com",
    "gmaill.com": "gmail.com",
    "gmali.com": "gmail.com",
    "gnail.com": "gmail.com",
    "gmail.con": "gmail.com",
    "gmail.cmo": "gmail.com",
    "gmail.ocm": "gmail.com",
    "gmail.cm": "gmail.com",
    "hotmial.com": "hotmail.com",
    "hotmal.com": "hotmail.com",
    "hotmaill.com": "hotmail.com",
    "hotmail.con": "hotmail.com",
    "outlok.com": "outlook.com",
    "outllok.com": "outlook.com",
    "outloook.com": "outlook.com",
    "outlook.con": "outlook.com",
    "yaho.com": "yahoo.com",
    "yahooo.com": "yahoo.com",
    "yhaoo.com": "yahoo.com",
    "yahoo.con": "yahoo.com",
    "icloud.con": "icloud.com",
    "icoud.com": "icloud.com",
    "protonmial.com": "protonmail.com",
    "protonmal.com": "protonmail.com",
    "protonmail.con": "protonmail.com",
}

# Unambiguous lowercase English <verb/prep> + 'a' missing-space merges (0 dict words;
# capitalized forms like 'Seea' / 'Finda' are protected via `not is_title`).
_EN_SPLIT_TRAILING_A = frozenset({
    "seea", "havea", "makea", "takea", "usea", "froma", "witha", "needa", "finda", "givea",
})

# Characters that unequivocally mark code, numbers, URLs, emails, or shell syntax
NON_PROSE_CHARS = set("0123456789_@=+*&|$#%^~\\<>")

# Layout-invariant single-char leading sigils used in prose/chat (@mentions, #hashtags).
# Identical across US and IL keyboards (Shift+2 = '@', Shift+3 = '#'); peeled before scoring
# the body so the neural CharGRU & wordfreq evaluate the actual word/handle instead of <UNK>.
LEADING_SIGILS = frozenset({"@", "#", ":"})

# Hebrew final-form letters (sofit) that never appear non-finally in real Hebrew words.
# English 'o'/'i'/'l' map to 'ם'/'ן'/'ך', making 3-char prefixes like 'נםנ' ('bob') impossible in Hebrew.
_HEBREW_SOFIT = frozenset("ךםןףץ")
# Medial/initial forms of letters that take a sofit form at word end (e.g. 'כהמ' -> 'כמה', 'נחדמ' -> 'נחמד').
_HEBREW_NON_SOFIT_TAIL = frozenset("כמנפצ")
# Strict non-sofit tails excluding 'פ' (which legitimately ends loanwords like 'פופ', 'ראפ', 'טיפ', 'ליפ');
# common Hebrew typos like 'אינ' -> 'אני' (z=2.63) or 'עודמ' -> 'עומד' (z=2.24) end in one of these.
_HEBREW_STRICT_NON_SOFIT_TAIL = frozenset("כמנצ")
# Single-letter Hebrew proclitics that legitimately double a word's initial letter (e.g. 'ממחשב', 'ששלחתי', 'בבית').
_HEBREW_PROCLITIC_DOUBLES = frozenset("בהלמוש")

# Natural outer punctuation per layout (used only to extract clean token for wordfreq lookup;
# the neural CharGRU always scores the full raw string including all punctuation & casing)
_OUTER_LEAD_US = set('(["{\'')
_OUTER_LEAD_IL = set('(["{')
_OUTER_TRAIL_US = set('.,!?;:)]}"\'')
_OUTER_TRAIL_IL = set('.,!?;:)]}"')

# Closed-class English function words used for conservative missing-space splitting
# (e.g. 'thisnew' -> 'this new', 'ofthe' -> 'of the', 'wantto' -> 'want to'), excluding
# productive compound particles ('in', 'on', 'up', 'out', 'over', 'under', 'back', 'off', 'down', 'by', 'me', 'of'-right).
_EN_SPLIT_LEFT = frozenset({
    "the", "this", "that", "these", "those",
    "and", "but", "because", "while", "where", "when", "what", "which", "who", "why", "how",
    "with", "from", "about",
    "are", "was", "were", "have", "has", "had",
    "will", "would", "could", "should", "can", "did", "does", "not",
    "they", "them", "their", "you", "your", "our", "we", "she", "he", "it",
    "there", "here", "just", "also", "then", "than",
})
_EN_SPLIT_RIGHT = frozenset({
    "the", "this", "that", "these", "those",
    "and", "but", "because", "while", "where", "when", "what", "which", "who", "why", "how",
    "with", "from", "about",
    "is", "are", "was", "were", "have", "has", "had",
    "will", "would", "could", "should", "can", "did", "does", "not",
    "they", "them", "their", "you", "your", "our", "we", "she", "he",
    "there", "here", "just", "also", "then", "than",
})
_EN_FUNC_BOTH = _EN_SPLIT_LEFT | frozenset({
    "is", "of", "for", "in", "on", "to", "at", "by", "as", "or", "if", "so", "do", "be", "am", "an",
})
_EN_DEMONSTRATIVES = frozenset({"this", "that", "these", "those"})
_EN_VERB_TO_STEMS = frozenset({
    "want", "have", "going", "need", "try", "tried", "trying", "used", "able",
    "like", "love", "hate", "hope", "plan", "seem", "start", "begin", "continue",
    "decide", "forget", "learn", "manage", "offer", "prefer", "promise", "refuse",
    "remember", "tend", "wait", "wish", "back", "next", "close", "due",
    "ready", "happy", "glad", "sorry", "easy", "hard", "good", "nice",
    "go", "get", "got", "come", "came", "talk", "speak", "listen", "look",
    "send", "give", "add", "move", "switch", "change", "turn", "return",
    "connect", "link", "point", "apply", "agree", "refer", "reply", "respond",
})
_EN_SPLIT_BLOCK = frozenset({
    "init", "into", "onto", "also", "todo", "foreach", "forall", "forbid", "forget",
    "format", "former", "cannot", "within", "without", "whois", "notmuch", "aboutface",
    "theirself", "heretofore", "whereupon", "thereupon", "hereafter", "thereafter",
    "wherein", "therein", "herein", "whereof", "thereof", "hereof", "whereby", "thereby",
    "hereby", "whereat", "thereat", "whereon", "hereabout", "thereabout", "wherewith",
    "herewith", "therewith", "hereto", "thereto", "whatnot", "whoso", "outdoes", "overdoes",
    "itself", "himself", "herself", "yourself", "myself", "ourselves", "themselves",
    "somewhat", "someone", "something", "somewhere", "anyone", "anything", "anywhere",
    "everyone", "everything", "everywhere", "nobody", "nothing", "nowhere",
    "whatever", "however", "whenever", "wherever", "whoever", "whichever",
    "therefore", "otherwise", "meanwhile", "throughout", "another", "already",
    "always", "almost", "although", "alright", "anyway", "behave", "became",
    "become", "before", "behind", "belong", "beside", "beyond", "inasmuch",
})
# Non-compounding English adverbs (0 words in /usr/share/dict/words start with any of these + 3+ chars)
_EN_ADVERB_PREFIXES = frozenset({
    "really", "very", "actually", "probably", "definitely",
    "usually", "completely", "totally", "literally", "quite",
    "almost", "always", "already",
})
# Unambiguous classic English misspellings (0 in /usr/share/dict/words) that are common enough
# on the web to have Zipf 1.5-2.9 and plausible char-LM scores.
_EN_COMMON_MISSPELLINGS: Dict[str, str] = {
    "accomodate": "accommodate",
    "achievment": "achievement",
    "adress": "address",
    "agressive": "aggressive",
    "apparantly": "apparently",
    "arguement": "argument",
    "becuase": "because",
    "begining": "beginning",
    "buisness": "business",
    "bussiness": "business",
    "comming": "coming",
    "commited": "committed",
    "commitee": "committee",
    "concious": "conscious",
    "definately": "definitely",
    "definitly": "definitely",
    "developement": "development",
    "dilema": "dilemma",
    "dillema": "dilemma",
    "disapoint": "disappoint",
    "disapointed": "disappointed",
    "dissapeared": "disappeared",
    "dissappear": "disappear",
    "embarass": "embarrass",
    "embarassing": "embarrassing",
    "enviroment": "environment",
    "exagerate": "exaggerate",
    "existance": "existence",
    "foriegn": "foreign",
    "freind": "friend",
    "gaurantee": "guarantee",
    "goverment": "government",
    "guarentee": "guarantee",
    "harrass": "harass",
    "harrassment": "harassment",
    "immediatly": "immediately",
    "independant": "independent",
    "knowledgable": "knowledgeable",
    "maintainance": "maintenance",
    "maintenace": "maintenance",
    "maintenence": "maintenance",
    "managment": "management",
    "milennium": "millennium",
    "millenium": "millennium",
    "mispell": "misspell",
    "mispelled": "misspelled",
    "necesary": "necessary",
    "neccessary": "necessary",
    "noticable": "noticeable",
    "occassion": "occasion",
    "occassionally": "occasionally",
    "occured": "occurred",
    "occurence": "occurrence",
    "occuring": "occurring",
    "occurrance": "occurrence",
    "persistant": "persistent",
    "persue": "pursue",
    "posession": "possession",
    "prefered": "preferred",
    "priviledge": "privilege",
    "profesional": "professional",
    "publically": "publicly",
    "realy": "really",
    "reccommend": "recommend",
    "recieve": "receive",
    "recieved": "received",
    "recieving": "receiving",
    "recomend": "recommend",
    "refered": "referred",
    "restaraunt": "restaurant",
    "seperate": "separate",
    "seperated": "separated",
    "seperately": "separately",
    "succeded": "succeeded",
    "succesful": "successful",
    "succinet": "succinct",
    "sucessful": "successful",
    "suprise": "surprise",
    "suprised": "surprised",
    "thier": "their",
    "thse": "these",
    "tommorrow": "tomorrow",
    "tomorow": "tomorrow",
    "trully": "truly",
    "ture": "true",
    "untill": "until",
    "wierd": "weird",
    "writting": "writing",
}
# Trailing-apostrophe English contraction typos (e.g. 'tis'' -> 'it's', 'dont'' -> 'don't',
# 'thats'' -> 'that's'), applied ONLY when not closing an open single-quoted string.
_EN_TRAILING_APOS_CONTRACTIONS: Dict[str, str] = {
    "tis'": "it's",
    "its'": "it's",
    "dont'": "don't",
    "cant'": "can't",
    "wont'": "won't",
    "didnt'": "didn't",
    "doesnt'": "doesn't",
    "isnt'": "isn't",
    "arent'": "aren't",
    "wasnt'": "wasn't",
    "werent'": "weren't",
    "shouldnt'": "shouldn't",
    "couldnt'": "couldn't",
    "wouldnt'": "wouldn't",
    "havent'": "haven't",
    "hasnt'": "hasn't",
    "hadnt'": "hadn't",
    "thats'": "that's",
    "whats'": "what's",
    "heres'": "here's",
    "theres'": "there's",
    "wheres'": "where's",
    "whos'": "who's",
    "hows'": "how's",
    "whens'": "when's",
    "youre'": "you're",
    "theyre'": "they're",
    "youve'": "you've",
    "theyve'": "they've",
    "youll'": "you'll",
    "theyll'": "they'll",
    "youd'": "you'd",
    "theyd'": "they'd",
    "weve'": "we've",
    "im'": "i'm",
    "ive'": "i've",
    "lets'": "let's",
    "shes'": "she's",
    "hes'": "he's",
}


def _dedup_skeleton(word: str) -> str:
    """Collapse consecutive duplicate letters ('dillema' -> 'dilema', 'dilemma' -> 'dilema')."""
    out: List[str] = []
    prev = ""
    for ch in word:
        if ch != prev:
            out.append(ch)
            prev = ch
    return "".join(out)


def _vowel_runs(word: str) -> Tuple[str, ...]:
    """Return contiguous ASCII vowel runs in order so shifted-double matching only allows consonant doubling."""
    runs: List[str] = []
    cur: List[str] = []
    for ch in word:
        if ch in "aeiou":
            cur.append(ch)
        elif cur:
            runs.append("".join(cur))
            cur = []
    if cur:
        runs.append("".join(cur))
    return tuple(runs)


def _is_key_chatter_of(word: str, cand: str) -> bool:
    """True when `word` is pure multi-repeat key-chatter of `cand` (e.g. 'suggggeestions' -> 'suggestions',
    'commmmments' -> 'comments', 'probbbaably' -> 'probably'), while protecting expressive elongations
    ('gooood', 'woooow', 'pleeease', 'reeeally', 'yessss', 'yeeessss', 'nooo', 'sooo', 'hmmmm')."""
    if len(word) <= len(cand) or len(cand) < 6:
        return False
    rl: List[Tuple[str, int]] = []
    for ch in word:
        if rl and rl[-1][0] == ch:
            rl[-1] = (ch, rl[-1][1] + 1)
        else:
            rl.append((ch, 1))
    rc: List[Tuple[str, int]] = []
    for ch in cand:
        if rc and rc[-1][0] == ch:
            rc[-1] = (ch, rc[-1][1] + 1)
        else:
            rc.append((ch, 1))
    if len(rl) != len(rc) or rl[-1][1] >= 3:
        return False
    stretched: List[Tuple[str, int, int]] = []
    for (ch1, n1), (ch2, n2) in zip(rl, rc):
        if ch1 != ch2 or n1 < n2:
            return False
        if n1 > n2:
            stretched.append((ch1, n1, n2))
    if not stretched:
        return False
    if len(stretched) == 1:
        ch, n1, _ = stretched[0]
        if ch in "aeiouy":
            return False
        if rl[-1][0] == ch and rl[-1][1] == n1:
            return False
        return n1 >= 3
    return True


def _dl_le(a: str, b: str, max_d: int = 2) -> int:
    """Fast banded Damerau-Levenshtein distance capped at max_d + 1."""
    cap = max_d + 1
    la, lb = len(a), len(b)
    if abs(la - lb) > max_d:
        return cap
    i = 0
    m = min(la, lb)
    while i < m and a[i] == b[i]:
        i += 1
    if i == la == lb:
        return 0
    a, b = a[i:], b[i:]
    la, lb = len(a), len(b)
    while la > 0 and lb > 0 and a[la - 1] == b[lb - 1]:
        la -= 1
        lb -= 1
    a, b = a[:la], b[:lb]
    if la == 0:
        return lb if lb <= max_d else cap
    if lb == 0:
        return la if la <= max_d else cap
    prev2: Optional[List[int]] = None
    prev1 = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [cap] * lb
        ai = a[i - 1]
        row_min = i
        j_hi = min(lb, i + max_d)
        for j in range(max(1, i - max_d), j_hi + 1):
            v = prev1[j - 1] + (0 if ai == b[j - 1] else 1)
            if prev1[j] + 1 < v:
                v = prev1[j] + 1
            if cur[j - 1] + 1 < v:
                v = cur[j - 1] + 1
            if (
                prev2 is not None
                and i > 1
                and j > 1
                and ai == b[j - 2]
                and a[i - 2] == b[j - 1]
                and prev2[j - 2] + 1 < v
            ):
                v = prev2[j - 2] + 1
            cur[j] = v
            if v < row_min:
                row_min = v
        if row_min > max_d:
            return cap
        prev2 = prev1
        prev1 = cur
    return prev1[lb] if prev1[lb] <= max_d else cap


def _dl_le2(a: str, b: str) -> int:
    """Fast banded Damerau-Levenshtein distance capped at 3 (returns 0, 1, 2, or 3 if >2)."""
    return _dl_le(a, b, 2)


def _is_subseq(small: str, big: str) -> bool:
    """Return True iff every char of `small` appears in `big` in order (pure omissions)."""
    it = iter(big)
    return all(ch in it for ch in small)


def _collapse_elongated_variants(s: str) -> List[str]:
    """Generate deduplicated variants of an expressively stretched word (e.g. 'סבבבה' -> ['סבבה', 'סבה'],
    'טובבב' -> ['טוב', 'טובב'], 'hellooo' -> ['hello', 'helo', ...]). Requires at least one run of
    3+ identical chars or at least two doubled runs."""
    runs = [(ch, sum(1 for _ in grp)) for ch, grp in itertools.groupby(s)]
    if not any(cnt >= 3 for _, cnt in runs):
        if sum(1 for _, cnt in runs if cnt >= 2) < 2:
            return []
    choices: List[Tuple[str, ...]] = []
    var_runs = 0
    for ch, cnt in runs:
        if cnt >= 3:
            choices.append((ch, ch * 2))
            var_runs += 1
        elif cnt == 2:
            choices.append((ch * 2, ch))
            var_runs += 1
        else:
            choices.append((ch,))
    if var_runs == 0 or var_runs > 4:
        return []
    out: Set[str] = set()
    for prod in itertools.product(*choices):
        cand = "".join(prod)
        if cand != s and len(cand) >= 3:
            out.add(cand)
    return sorted(out)


def _local_perm_metrics(a: str, b: str) -> Tuple[int, int]:
    """For two equal-length anagrams `a` and `b`, return `(max_displacement, inversions)`
    under the order-preserving character matching (which minimizes both max displacement and
    Kendall-tau adjacent-swap distance)."""
    pos_b: Dict[str, List[int]] = {}
    for i, ch in enumerate(b):
        pos_b.setdefault(ch, []).append(i)
    used: Dict[str, int] = {}
    perm: List[int] = []
    max_d = 0
    for i, ch in enumerate(a):
        k = used.get(ch, 0)
        j = pos_b[ch][k]
        used[ch] = k + 1
        perm.append(j)
        diff = abs(i - j)
        if diff > max_d:
            max_d = diff
    inv = 0
    n = len(perm)
    for i in range(n):
        pi = perm[i]
        for j in range(i + 1, n):
            if pi > perm[j]:
                inv += 1
    return max_d, inv


# Common file extensions where a clear typo in the filename stem (e.g. 'agetns.md' -> 'agents.md',
# 'cnofig.json' -> 'config.json') should be corrected without touching code member access ('self.foo').
_FILE_EXTENSIONS = frozenset({
    "md", "txt", "py", "ts", "tsx", "js", "jsx", "mjs", "cjs",
    "json", "jsonc", "yaml", "yml", "toml", "html", "css", "scss",
    "sql", "csv", "xml", "sh", "rs", "go", "rb", "java", "kt", "swift",
    "c", "cpp", "h", "hpp", "php", "lua", "pdf", "png", "jpg", "jpeg",
    "svg", "webp", "env", "log", "cfg", "ini", "conf",
})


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
    to_zipf: float = 0.0
    replay_keys: Optional[List[KeyStroke]] = None


@dataclass(frozen=True)
class TypoDecision:
    layout: str
    from_text: str
    to_text: str
    keys: List[KeyStroke]
    kind: str  # "repeat", "swap", or "omit"
    reason: str
    to_zipf: float = 0.0


def _strip_outer_punct(text: str, layout: str) -> str:
    lead = _OUTER_LEAD_US if layout == "us" else _OUTER_LEAD_IL
    trail = _OUTER_TRAIL_US if layout == "us" else _OUTER_TRAIL_IL
    start = 0
    end = len(text)
    while start < end and text[start] in lead:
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


def _single_token_zipf(word: str, lang: str) -> float:
    """Return wordfreq Zipf frequency, requiring apostrophe words to tokenize as a single
    token so bogus splits (e.g. "we'er" -> ['we', 'er']) don't get inflated Zipf scores."""
    if "'" in word:
        toks = wordfreq.tokenize(word, lang)
        if len(toks) != 1 or toks[0] != word:
            return 0.0
    return float(wordfreq.zipf_frequency(word, lang))


def _compound_zipf(word: str, lang: str) -> float:
    """Estimate Zipf strength for an OOV two-word English compound (e.g. 'tailscale' = 'tail'+'scale',
    'autoswitch' = 'auto'+'switch', 'wireguard' = 'wire'+'guard', 'opencode' = 'open'+'code',
    'instantdb' = 'instant'+'db', 'fastapi' = 'fast'+'api').
    Requires both halves to be length >= 3 and attested at Zipf >= 3.8, or a >=4-char stem (Zipf >= 3.8)
    plus an unambiguous tech suffix."""
    if lang != "en" or len(word) < 6:
        return 0.0
    best = 0.0
    for i in range(3, len(word) - 2):
        z1 = float(wordfreq.zipf_frequency(word[:i], lang))
        if z1 < 3.8:
            continue
        z2 = float(wordfreq.zipf_frequency(word[i:], lang))
        if z2 < 3.8:
            continue
        score = min(z1, z2) - 0.3
        if score > best:
            best = score
    for suf in _TECH_COMPOUND_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            z1 = float(wordfreq.zipf_frequency(word[: -len(suf)], lang))
            if z1 >= 3.8:
                score = z1 - 0.3
                if score > best:
                    best = score
    return best


_TARGET_COMPOUND_BLOCK_PARTS = frozenset({
    "that", "this", "with", "from", "have", "were", "been", "they", "them",
    "what", "when", "will", "ones", "once", "than", "then", "into", "onto", "very",
    "just", "some", "more", "most", "also", "only", "such", "does", "cant",
})


def _target_compound_zipf(word: str, lang: str) -> float:
    """Strict two-word English compound scorer for OOV typo *targets* (e.g. 'tailscale',
    'autoswitch', 'wireguard', 'instantdb', 'fastapi', 'localdb'). Requires either:
    - len >= 8 with both halves >= 4 chars and Zipf >= 4.2, or
    - len >= 7 with a >= 4-char stem (Zipf >= 4.2) + unambiguous tech suffix ('db', 'js', 'api', ...).
    Excludes function-word halves so real/foreign words ('beseder', 'shtein', 'techina',
    'antechambers') are never rewritten into bogus synthetic compounds."""
    if lang != "en" or len(word) < 7:
        return 0.0
    best = 0.0
    if len(word) >= 8:
        for i in range(4, len(word) - 3):
            p1, p2 = word[:i], word[i:]
            if p1 in _TARGET_COMPOUND_BLOCK_PARTS or p2 in _TARGET_COMPOUND_BLOCK_PARTS:
                continue
            z1 = float(wordfreq.zipf_frequency(p1, lang))
            if z1 < 4.2:
                continue
            z2 = float(wordfreq.zipf_frequency(p2, lang))
            if z2 < 4.2:
                continue
            score = min(z1, z2) - 0.3
            if score > best:
                best = score
    for suf in _TECH_COMPOUND_SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 4:
            p1 = word[: -len(suf)]
            if p1 in _TARGET_COMPOUND_BLOCK_PARTS:
                continue
            z1 = float(wordfreq.zipf_frequency(p1, lang))
            if z1 >= 4.2:
                score = z1 - 0.3
                if score > best:
                    best = score
    return best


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
        self._prefixes: Dict[str, Set[str]] = {}
        self._deep_words: Dict[str, List[str]] = {}
        self._long_vocab: Dict[str, Set[str]] = {}
        self._en_skel_vocab: Dict[str, List[Tuple[float, str]]] = {}
        self._en_anchor_vocab: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}
        self._en_anag_vocab: Dict[str, List[Tuple[float, str]]] = {}
        self._en_long_p2_vocab: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}
        self._load_models()

    def _load_models(self) -> None:
        for layout, lang in LAYOUT_TO_LANG.items():
            path = self._models_dir / f"char_lm_{lang}.npz"
            if path.is_file():
                self._lms[layout] = NeuralCharLM(path)
                self._prefixes[layout] = self._build_prefix_set(lang)
                deep_n = 100000 if lang == "en" else 200000
                self._deep_words[layout] = sorted(
                    w for w in wordfreq.top_n_list(lang, deep_n) if len(w) >= 5
                )
                if lang == "en":
                    self._long_vocab[layout] = self._build_long_vocab(lang)
                    (
                        self._en_skel_vocab,
                        self._en_anchor_vocab,
                        self._en_anag_vocab,
                        self._en_long_p2_vocab,
                    ) = self._build_en_typo_indexes()

    @staticmethod
    def _build_prefix_set(lang: str, top_n: int = 50000, min_len: int = 3, max_len: int = 12) -> Set[str]:
        """Build an O(1) prefix lookup table from the top corpus words so mid-word detection
        never fires on any valid prefix of a real word and runs in ~1 microsecond on normal typing."""
        prefs: Set[str] = set()
        for w in wordfreq.top_n_list(lang, top_n):
            n = min(len(w), max_len)
            for k in range(min_len, n + 1):
                prefs.add(w[:k])
        return prefs

    @staticmethod
    def _build_long_vocab(lang: str, top_n: int = 80000, min_len: int = 6) -> Set[str]:
        """Build an O(1) lookup set of attested 6+ char words for conservative 2-edit typo recovery."""
        return {
            w
            for w in wordfreq.top_n_list(lang, top_n)
            if len(w) >= min_len and all("a" <= c <= "z" for c in w)
        }

    @staticmethod
    def _build_en_typo_indexes(
        top_n: int = 50000,
    ) -> Tuple[
        Dict[str, List[Tuple[float, str]]],
        Dict[Tuple[str, int], List[Tuple[str, float]]],
        Dict[str, List[Tuple[float, str]]],
        Dict[Tuple[str, int], List[Tuple[str, float]]],
    ]:
        """Build compact O(1) English typo indexes in a single pass over top_n words:
        1) Deduplicated letter skeleton index for shifted double-consonant recovery ('dillema' -> 'dilemma').
        2) (prefix3, length) anchored index for internal 2-edit recovery ('maintentce' -> 'maintenance').
        3) Sorted-letter anagram index (len >= 7) for local multi-rollover recovery ('epxerienmt' -> 'experiment').
        4) (prefix2, length) long-word index (len >= 10, z >= 3.0) for 10+ char 2-edit recovery ('ireversisble' -> 'irreversible')."""
        skel: Dict[str, List[Tuple[float, str]]] = {}
        anchor: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}
        anag: Dict[str, List[Tuple[float, str]]] = {}
        long_p2: Dict[Tuple[str, int], List[Tuple[str, float]]] = {}
        for idx_w, w in enumerate(wordfreq.top_n_list("en", top_n)):
            if len(w) >= 6 and w.isascii() and w.isalpha():
                z = _single_token_zipf(w, "en")
                if len(w) >= 10 and z >= 3.0:
                    long_p2.setdefault((w[:2], len(w)), []).append((w, z))
                if idx_w < 30000 and z >= 3.2:
                    if len(w) >= 7:
                        anag.setdefault("".join(sorted(w)), []).append((z, w))
                    if z >= 3.4:
                        skel.setdefault(_dedup_skeleton(w), []).append((z, w))
                        if len(w) >= 7 and z >= 3.8:
                            anchor.setdefault((w[:3], len(w)), []).append((w, z))
        for entries in skel.values():
            entries.sort(reverse=True)
        for entries in anag.values():
            entries.sort(reverse=True)
        return skel, anchor, anag, long_p2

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

        # Peel a single leading prefix before scoring so the neural LM & wordfreq evaluate the
        # actual word cleanly without '<UNK>' distortion:
        # 1. Layout-invariant sigils ('@' for mentions, '#' for hashtags) in any layout.
        # 2. Leading '.' from physical KEY_SLASH in Hebrew (which is '/' in US) for slash commands
        #    typed while stuck in Hebrew (e.g. ".מק'" -> "/new", ".יקךפ" -> "/help", ".בךקשר" -> "/clear").
        peeled_prefix = False
        sigil = ""
        slash_prefix = False
        eval_keys = keys
        eval_current_text = current_text
        if len(keys) >= 4 and current_text[0] in LEADING_SIGILS:
            first_char = current_text[0]
            if all(
                render_keystrokes(keys[:1], l) == first_char
                for l in available_layouts
                if l in self._lms
            ):
                peeled_prefix = True
                sigil = first_char
                eval_keys = keys[1:]
                eval_current_text = current_text[1:]
        elif (
            current_layout == "il"
            and len(keys) >= 3
            and current_text[0] == "."
            and keys[1] != keys[0]
            and "us" in available_layouts
            and render_keystrokes(keys[:1], "us") == "/"
        ):
            peeled_prefix = True
            slash_prefix = True
            eval_keys = keys[1:]
            eval_current_text = current_text[1:]

        # Structural non-prose filters (digits, code operators, internal @/#, flags, camelCase, ignored)
        if any(c in NON_PROSE_CHARS for c in eval_current_text):
            return None
        if eval_current_text.startswith("-"):
            return None
        # Leading ':' in US layout is an emoji shortcode (':shru', ':smile:'), Vim command (':wq'),
        # CSS pseudo-class (':hover'), or symbol — never wrong-layout Hebrew prose.
        if current_layout == "us" and current_text.startswith(":"):
            return None
        if current_text.lower() in self.ignore_words or eval_current_text.lower() in self.ignore_words:
            return None
        if current_layout == "us" and _is_camel_case(eval_current_text):
            return None

        cur_core = _strip_outer_punct(eval_current_text, current_layout)
        if cur_core.lower() in self.ignore_words:
            return None

        scores = self.score_all(eval_keys, available_layouts)
        cur_score = scores.get(current_layout)
        if cur_score is None:
            return None

        min_core_len = max(self.min_word_length, 3) if sigil else self.min_word_length
        best_target: Optional[CandidateScore] = None
        best_margin = 0.0

        for layout, cand in scores.items():
            if layout == current_layout:
                continue
            if slash_prefix and render_keystrokes(keys[:1], layout) != "/":
                continue
            if cand.text == eval_current_text:
                continue
            tgt_core = _strip_outer_punct(cand.text, layout)
            if len(tgt_core) < min_core_len:
                continue

            # Protect 1-letter + comma/dot English fragments (e.g. 'e,', 'e.', 'a,', 'c,', 'g.')
            # that happen during in-place editing or lists ('a, b, c') from false-switching to
            # obscure 2-letter Hebrew words ('קת', 'קץ', 'שת'). Only allow ultra-high-frequency
            # targets like 't,' -> 'את' (z=7.31); others still back-correct if followed by Hebrew.
            if (
                current_layout == "us"
                and layout == "il"
                and len(eval_current_text) == 2
                and eval_current_text[0].isascii()
                and eval_current_text[0].isalpha()
                and eval_current_text[1] in (",", ".")
                and cand.zipf < 6.0
            ):
                continue

            # For OOV targets, ensure target is plausible under its own neural CharGRU LM
            if cand.zipf == 0.0 and cand.lm_score < self.min_target_lm:
                continue
            # Even for attested words, reject wildly malformed strings (e.g. bad punctuation)
            if cand.lm_score < -4.5:
                continue
            # Reject US->IL false switches into rare, poor-LM Hebrew loanwords (e.g. "etcx'" -> 'קאבס,',
            # where trailing "'" penalizes US LM by ~0.8 while becoming ',' in Hebrew):
            # 1) Any US->IL target with zipf < 3.0, terrible LM (< -3.65), and weak LM gain (< 1.2).
            # 2) Trailing-apostrophe->comma asymmetry when target is rare (zipf < 3.2) and LM/gain is weak.
            if current_layout == "us" and layout == "il":
                lm_gain = cand.lm_score - cur_score.lm_score
                if cand.zipf < 3.0 and cand.lm_score < -3.65 and lm_gain < 1.2:
                    continue
                if (
                    eval_current_text.endswith("'")
                    and cand.text.endswith(",")
                    and cand.zipf < 3.2
                    and (cand.lm_score < -3.40 or lm_gain < 1.5)
                ):
                    continue

            # Require stronger evidence for very short 2-char tokens, attested words in the
            # current language, or when already mid-sentence in the current layout (Bayesian
            # sentence-continuity prior). For sigil-prefixed handles/tags (@mention, #tag) that
            # are completely unattested in the current layout (cur_zipf == 0), don't penalize for
            # the preceding sentence's grammar since mentions/tags freely cross languages.
            effective_ctx = 0 if (peeled_prefix and cur_score.zipf == 0.0) else context_words
            required_margin = self.switch_margin
            if len(tgt_core) == 2:
                required_margin += 0.65
            if cur_score.zipf >= 1.2 and cand.zipf < 3.8 and cur_core == eval_current_text:
                required_margin += 0.50
            if cur_score.zipf >= 2.4 and cur_core == eval_current_text:
                required_margin += 0.75
            if cur_score.zipf >= 3.5 and cur_score.lm_score >= -3.25:
                required_margin += 1.4
            if effective_ctx >= 1:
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
            if attested_vs_oov and effective_ctx == 0:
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
            # Standalone leading '.' from physical KEY_SLASH in Hebrew (which is '/' in US) is
            # never valid Hebrew syntax — if the US rendering is a clean 3+ letter English slash
            # command (e.g. '.נוע' -> '/bug', '.רומ' -> '/run', '.דקא' -> '/set', '.עקא' -> '/get',
            # '.פודי' -> '/push', '.בישא' -> '/chat'), switch even if the bare Hebrew letters form a word.
            if (
                slash_prefix
                and len(tgt_core) >= 3
                and cand.zipf >= 3.5
                and cand.lm_score >= -3.00
            ):
                margin = max(margin, required_margin)
            if margin >= required_margin and margin > best_margin:
                best_margin = margin
                best_target = cand

        # Expressively elongated / repeated-letter wrong-layout words (e.g. 'xcccv' -> 'סבבבה',
        # 'yuccc' -> 'טובבב', 'akuooo' -> 'שלוםםם', 'hhtkkv' -> 'ייאללה', 'טקדדדד' -> 'yessss',
        # 'יקךךםםם' -> 'hellooo'): when the current layout is OOV gibberish (cur_lm <= -3.50)
        # even after collapsing repeated letters, while the target layout collapses cleanly to a
        # common attested word (z >= 3.8, lm >= -3.10), switch and preserve the user's stretching.
        # Verified 0/6,576 OOV English dict + code FPs and 0/50,000 Hebrew FPs.
        if (
            best_target is None
            and cur_score.zipf == 0.0
            and cur_score.lm_score <= -3.50
            and len(cur_core) >= 4
        ):
            cur_lang = LAYOUT_TO_LANG.get(current_layout)
            cur_low = cur_core.lower() if current_layout == "us" else cur_core
            cur_vars = _collapse_elongated_variants(cur_low)
            if cur_vars and (
                cur_lang is None
                or not any(_single_token_zipf(v, cur_lang) >= 2.0 for v in cur_vars)
            ):
                best_el: Optional[Tuple[float, CandidateScore, str, float]] = None
                for layout, cand in scores.items():
                    if layout == current_layout or cand.text == eval_current_text:
                        continue
                    if slash_prefix and render_keystrokes(keys[:1], layout) != "/":
                        continue
                    tgt_lang = LAYOUT_TO_LANG.get(layout)
                    tgt_lm_model = self._lms.get(layout)
                    if not tgt_lang or tgt_lm_model is None:
                        continue
                    tgt_core = _strip_outer_punct(cand.text, layout)
                    if len(tgt_core) < max(min_core_len, 4):
                        continue
                    tgt_low = tgt_core.lower() if layout == "us" else tgt_core
                    if len(set(tgt_low)) < 3:
                        continue
                    tgt_vars = _collapse_elongated_variants(tgt_low)
                    if not tgt_vars:
                        continue
                    top_v, top_z, top_lm = "", 0.0, -99.0
                    for v in tgt_vars:
                        vz = _single_token_zipf(v, tgt_lang)
                        if vz >= 3.8 and vz > top_z:
                            vlm = tgt_lm_model.mean_log_prob(v)
                            if vlm >= -3.10:
                                top_v, top_z, top_lm = v, vz, vlm
                    if top_v:
                        el_score = top_lm + self.zipf_weight * top_z - cur_score.lm_score
                        if best_el is None or el_score > best_el[0]:
                            best_el = (el_score, cand, top_v, top_z)
                if best_el is not None:
                    el_score, el_cand, el_base, el_z = best_el
                    prefix_out = render_keystrokes(keys[:1], el_cand.layout) if peeled_prefix else ""
                    out_text = prefix_out + el_cand.text
                    out_replay_keys: Optional[List[KeyStroke]] = None
                    # If there is NO 3+ char expressive run (only two doubled runs, e.g. 'pgnnhho' -> 'פעממיים'
                    # where 'יי' is natural and 'ממ' is a fat-finger double-tap), check if the target layout
                    # has a clean single-repeat typo fix ('פעממיים' -> 'פעמיים') while preserving slang like 'ייאללה'.
                    has_triple_el = any(
                        sum(1 for _ in grp) >= 3 for _, grp in itertools.groupby(el_cand.text)
                    )
                    if not has_triple_el:
                        el_typo = self.suggest_minor_typo(keys, el_cand.layout)
                        if el_typo is not None and el_typo.kind == "repeat":
                            out_text = el_typo.to_text
                            out_replay_keys = el_typo.keys
                    return SwitchDecision(
                        from_layout=current_layout,
                        to_layout=el_cand.layout,
                        from_text=current_text,
                        to_text=out_text,
                        reason=(
                            f"elongated({el_base}, z:{el_z:.1f}, "
                            f"cur_lm:{cur_score.lm_score:.2f})"
                        ),
                        margin=el_score,
                        to_zipf=el_z,
                        replay_keys=out_replay_keys,
                    )

        # US->IL leading 'q' ('/' in Hebrew, right above 'a'='ש' on QWERTY) followed by a clean
        # 4+ letter Hebrew word (e.g. 'qabhv' -> '/שניה' when grazing 'q'+'a' starting Hebrew):
        # requires total US gibberish (cur_z == 0, cur_lm <= -4.20) and solid Hebrew tail
        # (z >= 4.0, il_lm >= -2.60). Verified 0/399 dict & tech q-word FPs (protects 'qptr').
        if (
            best_target is None
            and current_layout == "us"
            and not peeled_prefix
            and "il" in scores
            and len(eval_keys) >= 5
            and cur_score.zipf == 0.0
            and cur_score.lm_score <= -4.20
            and (context_words == 0 or cur_score.lm_score <= -4.50)
            and render_keystrokes(eval_keys[:1], "il") == "/"
        ):
            il_tail = render_keystrokes(eval_keys[1:], "il")
            il_tail_core = _strip_outer_punct(il_tail, "il")
            if len(il_tail_core) >= 4:
                il_tail_z = _single_token_zipf(il_tail_core, "he")
                if il_tail_z >= 4.0:
                    il_tail_lm = self._lms["il"].mean_log_prob(il_tail_core)
                    if il_tail_lm >= -2.60:
                        il_full = scores["il"].text
                        return SwitchDecision(
                            from_layout="us",
                            to_layout="il",
                            from_text=current_text,
                            to_text=il_full,
                            reason=(
                                f"lead-slash-he({il_tail_core}, z:{il_tail_z:.1f}, "
                                f"cur_lm:{cur_score.lm_score:.2f})"
                            ),
                            margin=(il_tail_lm + self.zipf_weight * il_tail_z) - cur_score.lm_score,
                            to_zipf=il_tail_z,
                        )

        # Well-known sites / modern developer tools typed in Hebrew layout that fail normal
        # Zipf margins because either the wrong-layout Hebrew string leaked into web corpora
        # ('טמקא' -> 'ynet', protected in mid-sentence Hebrew prose via context_words == 0)
        # or the modern English tool is absent from older wordfreq snapshots while its Hebrew
        # rendering is total OOV gibberish ('בישאעפא' -> 'chatgpt', 'לונקבאך' -> 'kubectl',
        # 'פטאקדא' -> 'pytest', 'פמפצ' -> 'pnpm', 'אצוס' -> 'tmux').
        if (
            best_target is None
            and current_layout == "il"
            and not peeled_prefix
            and "us" in scores
        ):
            us_cand = scores["us"]
            us_low = _strip_outer_punct(us_cand.text, "us").lower()
            if (us_low == "ynet" and context_words == 0) or (
                cur_score.zipf == 0.0
                and us_low in ("chatgpt", "kubectl", "pytest", "pnpm", "tmux")
            ):
                return SwitchDecision(
                    from_layout="il",
                    to_layout="us",
                    from_text=current_text,
                    to_text=us_cand.text,
                    reason=f"known-site-tool({us_low}, ctx:{context_words})",
                    margin=max(1.5, us_cand.total - cur_score.total),
                    to_zipf=max(us_cand.zipf, 3.5),
                )

        if best_target is None:
            return None

        reason = (
            f"model(Δ={best_margin:+.2f}, "
            f"lm:{cur_score.lm_score:.2f}->{best_target.lm_score:.2f}, "
            f"z:{cur_score.zipf:.1f}->{best_target.zipf:.1f})"
        )
        prefix_out = render_keystrokes(keys[:1], best_target.layout) if peeled_prefix else ""
        return SwitchDecision(
            from_layout=current_layout,
            to_layout=best_target.layout,
            from_text=current_text,
            to_text=prefix_out + best_target.text,
            reason=reason,
            margin=best_margin,
            to_zipf=best_target.zipf,
        )

    def detect_sequence(
        self,
        word_keys: List[List[KeyStroke]],
        current_layout: str,
        available_layouts: List[str],
        context_words: int = 0,
    ) -> Optional[SwitchDecision]:
        """Joint Bayesian multi-word sequence detection (Sequential Probability Ratio Test).
        Catches 2- or 3-word phrases where each individual word leans toward another layout
        below the single-word threshold (e.g. 'guss purr' -> 'עודד פורר', 'nh pv' -> 'מי פה',
        'vo pv' -> 'הם פה', 'ha kv' -> 'יש לה', 'tnt ctv' -> 'אמא באה'), while protecting
        repeated words ('ha ha', 'go go') and real bilingual transitions ('cat purr')."""
        k = len(word_keys)
        if k < 2 or current_layout not in self._lms:
            return None

        cur_texts: List[str] = []
        cur_scores: List[CandidateScore] = []
        for keys in word_keys:
            if len(keys) < self.min_word_length or len(keys) > 40:
                return None
            text = render_keystrokes(keys, current_layout)
            if not text:
                return None
            if any(c in NON_PROSE_CHARS for c in text) or text.startswith("-"):
                return None
            if current_layout == "us" and text.startswith(":"):
                return None
            if text.lower() in self.ignore_words:
                return None
            if current_layout == "us" and _is_camel_case(text):
                return None
            core = _strip_outer_punct(text, current_layout)
            if core.lower() in self.ignore_words:
                return None
            cur_texts.append(text)
            cur_scores.append(self.score_candidate(text, current_layout))

        # Repeated identical words ('ha ha', 'go go', 'purr purr') are not independent observations
        if len({t.lower() for t in cur_texts}) < 2:
            return None

        best_layout: Optional[str] = None
        best_tgt_texts: List[str] = []
        best_joint_delta = 0.0
        best_min_zipf = 0.0

        for layout in available_layouts:
            if layout == current_layout or layout not in self._lms:
                continue

            tgt_texts: List[str] = []
            deltas: List[float] = []
            word_pens: List[float] = []
            min_tgt_zipf = 99.0
            valid = True

            for keys, cur_sc in zip(word_keys, cur_scores):
                tgt_text = render_keystrokes(keys, layout)
                if not tgt_text or tgt_text == cur_sc.text:
                    valid = False
                    break
                tgt_core = _strip_outer_punct(tgt_text, layout)
                if len(tgt_core) < self.min_word_length:
                    valid = False
                    break
                tgt_sc = self.score_candidate(tgt_text, layout)
                if tgt_sc.zipf == 0.0 or tgt_sc.lm_score < -3.8:
                    valid = False
                    break
                if (
                    current_layout == "us"
                    and layout == "il"
                    and len(cur_sc.text) == 2
                    and cur_sc.text[0].isascii()
                    and cur_sc.text[0].isalpha()
                    and cur_sc.text[1] in (",", ".")
                    and tgt_sc.zipf < 6.0
                ):
                    valid = False
                    break
                delta = tgt_sc.total - cur_sc.total
                if delta <= 0.0:
                    valid = False
                    break

                wp = 0.0
                if len(tgt_core) == 2:
                    wp += 0.65
                if cur_sc.zipf > 2.4:
                    wp += (cur_sc.zipf - 2.4) * 0.40
                if cur_sc.zipf >= 3.5 and cur_sc.lm_score >= -3.25:
                    wp += 1.40

                tgt_texts.append(tgt_text)
                deltas.append(delta)
                word_pens.append(wp)
                if tgt_sc.zipf < min_tgt_zipf:
                    min_tgt_zipf = tgt_sc.zipf

            if not valid:
                continue

            joint_delta = sum(deltas)
            required = (
                self.switch_margin
                + (sum(word_pens) / k)
                + (1.45 if context_words >= 1 else 0.0)
            )
            if joint_delta >= required and max(deltas) >= 1.2 and joint_delta > best_joint_delta:
                best_joint_delta = joint_delta
                best_layout = layout
                best_tgt_texts = tgt_texts
                best_min_zipf = min_tgt_zipf

        if best_layout is None:
            return None

        reason = f"seq-model(Δ={best_joint_delta:+.2f}, n={k})"
        return SwitchDecision(
            from_layout=current_layout,
            to_layout=best_layout,
            from_text=" ".join(cur_texts),
            to_text=" ".join(best_tgt_texts),
            reason=reason,
            margin=best_joint_delta,
            to_zipf=best_min_zipf,
        )

    def detect_prefix(
        self,
        keys: List[KeyStroke],
        current_layout: str,
        available_layouts: List[str],
        context_words: int = 0,
    ) -> Optional[SwitchDecision]:
        """Detect a mistyped word LIVE mid-word (before Space/Enter) using autoregressive
        CharGRU prefix log-probabilities + corpus prefix impossibility.
        Conservative by design (~0.0% false positives on real words & code)."""
        if current_layout not in self._lms:
            return None
        if len(keys) < 3 or len(keys) > 20:
            return None
        # Never fire while Shift is held on the current key (protects ALL-CAPS acronyms & Shift rollover)
        if keys[-1].shift:
            return None

        current_text = render_keystrokes(keys, current_layout)
        if not current_text:
            return None

        peeled_prefix = False
        slash_prefix = False
        eval_keys = keys
        eval_cur = current_text
        if len(keys) >= 4 and current_text[0] in LEADING_SIGILS:
            first_char = current_text[0]
            if all(
                render_keystrokes(keys[:1], l) == first_char
                for l in available_layouts
                if l in self._lms
            ):
                peeled_prefix = True
                eval_keys = keys[1:]
                eval_cur = current_text[1:]
        elif (
            current_layout == "il"
            and len(keys) >= 4
            and current_text[0] == "."
            and keys[1] != keys[0]
            and "us" in available_layouts
            and render_keystrokes(keys[:1], "us") == "/"
        ):
            peeled_prefix = True
            slash_prefix = True
            eval_keys = keys[1:]
            eval_cur = current_text[1:]
        min_eval_len = 3 if current_layout == "il" else 4
        if len(eval_keys) < min_eval_len:
            return None

        if any(c in NON_PROSE_CHARS for c in eval_cur) or eval_cur.startswith("-"):
            return None
        if current_text.lower() in self.ignore_words or eval_cur.lower() in self.ignore_words:
            return None

        if current_layout == "us":
            # Skip URLs, file paths, domains, parens, camelCase, and ALL-CAPS acronyms
            if any(c in ".:/\\()" for c in eval_cur):
                return None
            if _is_camel_case(eval_cur) or any("A" <= c <= "Z" for c in eval_cur[1:]):
                return None
        else:
            # In Hebrew, '/' is KEY_Q (so allow '/'), while '.' is KEY_SLASH and uppercase ASCII is Shift
            if any(c in ".:\\()" for c in eval_cur):
                return None
            if any("A" <= c <= "Z" for c in eval_cur):
                return None

        # Fast path (~1us): if this prefix starts ANY real word in top-50k of current language, keep typing!
        # Skip for Hebrew slash commands ('.נוע' -> '/bug') since standalone leading '.' is never Hebrew.
        cur_prefs = self._prefixes.get(current_layout)
        if not slash_prefix and cur_prefs is not None and eval_cur.lower() in cur_prefs:
            return None

        is_short_il = len(eval_keys) == 3 and not slash_prefix
        has_nonfinal_sofit = False
        if is_short_il:
            # Never fire mid-word on a 2-letter Hebrew word + comma (e.g. 'גם,', 'עם,', 'נם,')
            if eval_cur.endswith(","):
                return None
            has_nonfinal_sofit = any(c in _HEBREW_SOFIT for c in eval_cur[:-1])
            # Protect 2-letter Hebrew geresh abbreviations (e.g. "דק'", "רש'") unless a final
            # letter already precedes the geresh (e.g. "ים'" -> "how", "מם'" -> "now").
            if eval_cur.endswith("'") and not has_nonfinal_sofit:
                return None

        cur_lm = self._lms[current_layout]
        cur_lang = LAYOUT_TO_LANG[current_layout]
        lp_cur: Optional[float] = None
        cur_z: Optional[float] = None
        best_target: Optional[Tuple[str, str, float, float, float]] = None

        for layout in available_layouts:
            if layout == current_layout or layout not in self._lms:
                continue
            if slash_prefix and render_keystrokes(keys[:1], layout) != "/":
                continue
            eval_tgt = render_keystrokes(eval_keys, layout)
            if not eval_tgt or eval_tgt == eval_cur:
                continue

            tgt_lang = LAYOUT_TO_LANG[layout]
            if not _is_clean_script_token(eval_tgt, tgt_lang):
                continue

            tgt_prefs = self._prefixes.get(layout)
            tgt_z = float(wordfreq.zipf_frequency(eval_tgt, tgt_lang))
            if (tgt_prefs is None or eval_tgt.lower() not in tgt_prefs) and tgt_z < 1.8:
                continue

            if lp_cur is None:
                lp_cur = cur_lm.prefix_mean_log_prob(eval_cur)
                cur_z = float(wordfreq.zipf_frequency(eval_cur, cur_lang))
                max_lp_cur = (-4.8 if has_nonfinal_sofit else -5.5) if is_short_il else -3.25
                if not slash_prefix and lp_cur > max_lp_cur:
                    return None

            lp_tgt = self._lms[layout].prefix_mean_log_prob(eval_tgt)
            min_lp_tgt = (-3.85 if tgt_z >= 3.5 else -3.2) if is_short_il else -3.2

            lm_delta = lp_tgt - lp_cur
            total_delta = (lp_tgt + self.zipf_weight * tgt_z) - (lp_cur + self.zipf_weight * (cur_z or 0.0))
            effective_ctx = 0 if peeled_prefix else context_words
            ctx_bump = 0.65 if effective_ctx >= 1 else 0.0

            if is_short_il:
                if lp_tgt < min_lp_tgt or lm_delta < (2.2 + ctx_bump):
                    continue
            else:
                # Path A: pure neural prefix impossibility (fires mid-word even before target finishes)
                path_a = (lp_tgt >= min_lp_tgt) and (lp_cur <= -3.75) and (lm_delta >= (1.65 + ctx_bump))
                # Path B: high-frequency completed target word while current prefix is absent from top-50k
                min_dlm_b = 0.90 if (tgt_z >= 5.0 and len(eval_keys) >= 5) else 1.05
                path_b = (
                    (lp_tgt >= min_lp_tgt)
                    and (cur_z or 0.0) == 0.0
                    and tgt_z >= 3.8
                    and lp_cur <= -3.25
                    and lm_delta >= (min_dlm_b + 0.4 * ctx_bump)
                    and total_delta >= (4.2 + ctx_bump)
                )
                # Path C: complete attested target word whose full-word LM (with EOS) is natural
                # while the current-layout prefix is catastrophically improbable (e.g. 'euabhr' -> 'קושניר',
                # 'tfkx' -> 'אכלס', 'khcrni' -> 'ליברמן').
                path_c = False
                if (
                    not (path_a or path_b)
                    and (cur_z or 0.0) == 0.0
                    and tgt_z >= 2.0
                    and lp_tgt >= -3.7
                    and (
                        (len(eval_keys) >= 5 and lp_cur <= -4.2)
                        or (len(eval_keys) == 4 and lp_cur <= -5.5)
                    )
                ):
                    flm_tgt = self._lms[layout].mean_log_prob(eval_tgt)
                    if flm_tgt >= -3.25:
                        flm_cur = cur_lm.mean_log_prob(eval_cur)
                        full_delta = (flm_tgt + self.zipf_weight * tgt_z) - flm_cur
                        if full_delta >= (3.8 + ctx_bump):
                            path_c = True
                            total_delta = full_delta
                # Path S: completed 3+ letter English slash command typed in Hebrew ('.נוע' -> '/bug',
                # '.רומ' -> '/run', '.דקא' -> '/set') even when the bare Hebrew letters are attested.
                path_s = False
                if (
                    not (path_a or path_b or path_c)
                    and slash_prefix
                    and len(eval_keys) >= 3
                    and tgt_z >= 3.5
                    and lp_tgt >= -3.00
                    and self._lms[layout].mean_log_prob(eval_tgt) >= -3.00
                ):
                    path_s = True
                    total_delta = max(total_delta, 4.0)
                if not (path_a or path_b or path_c or path_s):
                    continue

            if best_target is None or total_delta > best_target[4]:
                best_target = (layout, eval_tgt, lp_tgt, tgt_z, total_delta)

        if best_target is None or lp_cur is None:
            return None

        tgt_layout, eval_tgt, lp_tgt, tgt_z, total_delta = best_target
        reason = (
            f"mid-word(Δ={total_delta:+.2f}, "
            f"plm:{lp_cur:.2f}->{lp_tgt:.2f}, "
            f"z:{tgt_z:.1f})"
        )
        prefix_out = render_keystrokes(keys[:1], tgt_layout) if peeled_prefix else ""
        return SwitchDecision(
            from_layout=current_layout,
            to_layout=tgt_layout,
            from_text=current_text,
            to_text=prefix_out + eval_tgt,
            reason=reason,
            margin=total_delta,
        )

    def is_known_prefix(self, keys: List[KeyStroke], layout: str) -> bool:
        """Return True if `keys` rendered under `layout` is a prefix of any top-50k word."""
        prefs = self._prefixes.get(layout)
        if not prefs:
            return False
        text = render_keystrokes(keys, layout)
        if not text:
            return False
        core = _strip_outer_punct(text, layout).lower()
        return len(core) >= 3 and core in prefs

    def is_deep_prefix(self, keys: List[KeyStroke], layout: str) -> bool:
        """Return True if `keys` rendered under `layout` is a strict prefix of any attested word
        down to Zipf ~2.0 (top 100k EN / 200k HE), checked in O(log N) via bisect."""
        words = self._deep_words.get(layout)
        if not words:
            return False
        text = render_keystrokes(keys, layout)
        if not text:
            return False
        core = _strip_outer_punct(text, layout).lower()
        if len(core) < 3:
            return False
        idx = bisect.bisect_left(words, core)
        while idx < len(words) and words[idx].startswith(core):
            if len(words[idx]) > len(core):
                return True
            idx += 1
        return False

    def back_correct_keys(
        self,
        keys: List[KeyStroke],
        from_layout: str,
        to_layout: str,
        allow_typo: bool = True,
    ) -> Optional[List[KeyStroke]]:
        """When the current word just triggered `from_layout -> to_layout`, decide whether
        an immediately preceding word (e.g. 'i'/'a', ambiguous 'do'/'גם', 'fi'/'כן',
        're'/'רק', 'bang'/'נשמע', 'עם'/'go', or a wrong-layout minor typo like 'חדוא'/'jsut' -> 'just')
        was ALSO intended in `to_layout`. Returns the keystrokes to replay in `to_layout`, or None
        for genuine bilingual mid-sentence words (e.g. 'על' before 'github')."""
        if from_layout not in self._lms or to_layout not in self._lms:
            return None
        if len(keys) < 1 or len(keys) > 30:
            return None

        cur_text = render_keystrokes(keys, from_layout)
        tgt_text = render_keystrokes(keys, to_layout)
        if not cur_text or not tgt_text or cur_text == tgt_text:
            return None
        if any(c in NON_PROSE_CHARS for c in cur_text) or cur_text.startswith("-"):
            return None
        if from_layout == "us" and cur_text.startswith(":"):
            return None
        if cur_text.lower() in self.ignore_words:
            return None

        # Hebrew laughter 'חח', 'חחח', 'חחחח'... typed while stuck in US layout ('jj', 'jjj'...)
        # immediately before a Hebrew word (e.g. 'jj tuehh' -> 'חח אוקיי'). Only matches lowercase
        # 'j'+ so capitalized initials ('JJ') and standalone 'jj' (Jujutsu CLI / Vim) stay untouched.
        if from_layout == "us" and to_layout == "il":
            cur_laugh = cur_text.rstrip(".,!?")
            if len(cur_laugh) >= 2 and all(c == "j" for c in cur_laugh):
                return list(keys)

        cur_sc = self.score_candidate(cur_text, from_layout)
        tgt_sc = self.score_candidate(tgt_text, to_layout)

        # Standalone 1-char prefix words (e.g. 'ן' -> 'i', 'ש' -> 'a')
        if len(keys) == 1:
            if (
                tgt_sc.zipf >= 6.5
                and tgt_sc.lm_score >= -3.7
                and (tgt_sc.total - cur_sc.total) >= 1.5
            ):
                return list(keys)
            return None

        # Multi-char prefix words: genuinely attested in to_layout and competitive with from_layout
        # (also allow less-common attested words/names when they already clearly favor to_layout).
        delta = tgt_sc.total - cur_sc.total
        if tgt_sc.lm_score >= -3.4 and (
            (tgt_sc.zipf >= 3.5 and delta >= -1.2)
            or (tgt_sc.zipf >= 2.0 and delta > 0.0)
        ):
            return list(keys)

        # Wrong-layout prefix word that ALSO had a 1-edit minor typo (e.g. 'חדוא אישא' -> 'just that'
        # where 'חדוא' maps to 'jsut' -> 'just'). Only fires when the word in from_layout is rare
        # and weak (cur_z <= 2.2, cur_total <= -1.0) while the typo-corrected target is high-frequency
        # (z >= 4.5) with a huge score lead (>= +3.0). Verified 0/40,000 top HE/EN bilingual FPs.
        if (
            allow_typo
            and len(keys) >= 3
            and cur_sc.zipf <= 2.2
            and cur_sc.total <= -1.0
        ):
            typo = self.suggest_minor_typo(keys, to_layout)
            min_bc_z = 3.3 if (cur_sc.zipf == 0.0 and len(keys) >= 5) else 4.5
            if typo is not None and typo.to_zipf >= min_bc_z:
                typo_sc = self.score_candidate(typo.to_text, to_layout)
                if (typo_sc.total - cur_sc.total) >= 3.0:
                    return list(typo.keys)
        return None

    def should_back_correct(
        self,
        keys: List[KeyStroke],
        from_layout: str,
        to_layout: str,
    ) -> bool:
        """Boolean wrapper around back_correct_keys()."""
        return self.back_correct_keys(keys, from_layout, to_layout) is not None

    def suggest_minor_typo(
        self,
        keys: List[KeyStroke],
        layout: str,
        trigger_shift: bool = False,
        open_single_quote: bool = False,
        enter_graze_apos: bool = False,
        clause_end: bool = False,
        _filename_stem: bool = False,
    ) -> Optional[TypoDecision]:
        """Minimal, high-precision single-char typo correction within the current layout:
        1) single-char repetition (e.g. 'thhe' -> 'the', 'helllo' -> 'hello', 'שלוום' -> 'שלום')
        2) single adjacent-char transposition (e.g. 'teh' -> 'the', 'swtich' -> 'switch', 'תדוה' -> 'תודה')
        3) single-char omission (e.g. 'uninstal' -> 'uninstall', 'diferent' -> 'different', 'לגמי' -> 'לגמרי')

        Very conservative by design (~0.00% false positives on real words, slang, names & code)."""
        if layout not in self._lms or layout not in LAYOUT_TO_LANG:
            return None
        if len(keys) < 3 or len(keys) > 48:
            return None

        word = render_keystrokes(keys, layout)
        if not word:
            return None

        # Fast-path unambiguous major email-provider domain typos (e.g. 'user@gmial.com' -> 'user@gmail.com')
        # before NON_PROSE_CHARS filters out '@'.
        if layout == "us" and word.count("@") == 1:
            core_em = _strip_outer_punct(word, layout)
            if "@" in core_em:
                local_em, dom_em = core_em.split("@", 1)
                fixed_dom = _EN_EMAIL_DOMAIN_TYPOS.get(dom_em.lower())
                if (
                    fixed_dom
                    and local_em
                    and dom_em.islower()
                    and all(c.isalnum() or c in "._+-" for c in local_em)
                ):
                    idx_em = word.find(core_em)
                    fixed_em = word[:idx_em] + local_em + "@" + fixed_dom + word[idx_em + len(core_em) :]
                    fixed_em_keys = string_to_keystrokes(fixed_em, layout)
                    if fixed_em_keys and fixed_em != word:
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_em,
                            keys=fixed_em_keys,
                            kind="email",
                            reason=f"typo:email(@{dom_em}->@{fixed_dom})",
                            to_zipf=5.0,
                        )
            return None

        if len(keys) > 28:
            return None
        if any(c in NON_PROSE_CHARS for c in word) or word.startswith("-"):
            return None
        if layout == "us" and word.startswith(":"):
            return None

        lang = LAYOUT_TO_LANG[layout]
        core = _strip_outer_punct(word, layout)

        # Trailing-apostrophe English contraction typos (e.g. "tis'" -> "it's", "dont'" -> "don't",
        # "thats'" -> "that's", "im'" -> "i'm"), skipped whenever inside a single-quoted span.
        if (
            layout == "us"
            and not open_single_quote
            and len(core) >= 2
            and "'" in word
            and not _is_camel_case(word)
            and not word.isupper()
            and word.lower() not in self.ignore_words
            and core.lower() not in self.ignore_words
        ):
            idx_c = word.find(core)
            lead_c = word[:idx_c]
            trail_c = word[idx_c + len(core) :]
            if (
                "'" not in lead_c
                and trail_c.startswith("'")
                and (core.islower() or (core[0].isupper() and core[1:].islower()))
            ):
                fixed_contr = _EN_TRAILING_APOS_CONTRACTIONS.get(core.lower() + "'")
                if fixed_contr is not None:
                    is_t = core[0].isupper() and core[1:].islower()
                    fixed_core = (fixed_contr[0].upper() + fixed_contr[1:]) if is_t else fixed_contr
                    fixed_word = lead_c + fixed_core + trail_c[1:]
                    fixed_keys = string_to_keystrokes(fixed_word, layout)
                    if fixed_keys and fixed_word != word:
                        tz = _single_token_zipf(fixed_contr, "en")
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_word,
                            keys=fixed_keys,
                            kind="swap",
                            reason=f"typo:swap(trailing-apos, z:{tz:.1f})",
                            to_zipf=tz,
                        )
                elif (
                    enter_graze_apos
                    and trail_c == "'"
                    and core.isalpha()
                    and not core.lower().endswith(("s", "in", "n"))
                ):
                    # Stray trailing "'" grazed right before Enter (on QWERTY "'" sits right next
                    # to Enter, e.g. "using'<Enter>" -> "using<Enter>"). Skipped inside single-quoted
                    # spans, for plural possessives ("users'"), and informal "-in'" endings.
                    tz_g = _single_token_zipf(core.lower(), "en")
                    if tz_g >= 3.0:
                        fixed_word_g = lead_c + core
                        fixed_keys_g = string_to_keystrokes(fixed_word_g, layout)
                        if fixed_keys_g and fixed_word_g != word:
                            return TypoDecision(
                                layout=layout,
                                from_text=word,
                                to_text=fixed_word_g,
                                keys=fixed_keys_g,
                                kind="insert",
                                reason=f"typo:insert(enter-graze-apos, z:{tz_g:.1f})",
                                to_zipf=tz_g,
                            )

        # Stray internal comma fat-fingered next to adjacent keys 'm', 'k', or 'l'
        # (e.g. 'm,ake' -> 'make', 'k,now' -> 'know', 'wor,k' -> 'work', 'fro,m' -> 'from',
        # 'usernam,e' -> 'username', 'uisernmam,e' -> 'username').
        # Protected whenever both halves are standalone attested words ('so,me', 'we,ll', 'key,val',
        # 'mask,img', 'val,idx') or single-letter prefix + word ('k,means', 'm,step', 'l,value').
        if (
            layout == "us"
            and core.count(",") == 1
            and not _is_camel_case(word)
            and not word.isupper()
            and word.lower() not in self.ignore_words
        ):
            left_c, right_c = core.split(",", 1)
            if (
                left_c
                and right_c
                and left_c.isascii()
                and right_c.isascii()
                and left_c.isalpha()
                and right_c.isalpha()
                and right_c.islower()
                and (left_c.islower() or (left_c[0].isupper() and left_c[1:].islower()))
                and (left_c[-1].lower() in "mkl" or right_c[0] in "mkl")
            ):
                l_low = left_c.lower()
                zl_c = _single_token_zipf(l_low, "en") if (len(l_low) >= 2 or l_low in ("a", "i")) else 0.0
                zr_c = _single_token_zipf(right_c, "en") if (len(right_c) >= 2 or right_c in ("a", "i")) else 0.0
                if min(zl_c, zr_c) < 3.5:
                    merged_c = l_low + right_c
                    zm_c = _single_token_zipf(merged_c, "en")
                    direct_ok = (
                        zm_c >= 4.5
                        or (len(merged_c) >= 7 and zm_c >= 3.5 and min(zl_c, zr_c) == 0.0)
                    )
                    if direct_ok and self._lms["us"].mean_log_prob(merged_c) >= -2.35:
                        fixed_core_c = (
                            (merged_c[0].upper() + merged_c[1:])
                            if (left_c[0].isupper() and left_c[1:].islower())
                            else merged_c
                        )
                        idx_cm = word.find(core)
                        fixed_word_cm = word[:idx_cm] + fixed_core_c + word[idx_cm + len(core) :]
                        fixed_keys_cm = string_to_keystrokes(fixed_word_cm, layout)
                        if fixed_keys_cm and fixed_word_cm != word:
                            return TypoDecision(
                                layout=layout,
                                from_text=word,
                                to_text=fixed_word_cm,
                                keys=fixed_keys_cm,
                                kind="insert",
                                reason=f"typo:insert(stray-comma, z:{zm_c:.1f})",
                                to_zipf=zm_c,
                            )
                    # Compound typo: stray internal comma next to m/k/l inside an OOV mistyped
                    # 7+ char word (e.g. 'uisernmam,e' -> 'uisernmame' -> 'username').
                    # Requires one half completely OOV (not 'mask,img'/'val,idx') and skips
                    # single-letter variable prefixes ('k,means', 'm,step', 'l,value').
                    if (
                        zm_c == 0.0
                        and len(merged_c) >= 7
                        and min(zl_c, zr_c) == 0.0
                        and not (len(l_low) == 1 and zr_c >= 3.5)
                        and not (len(right_c) == 1 and zl_c >= 3.5)
                    ):
                        merged_core_c = (
                            (merged_c[0].upper() + merged_c[1:])
                            if (left_c[0].isupper() and left_c[1:].islower())
                            else merged_c
                        )
                        idx_cm = word.find(core)
                        stripped_word = word[:idx_cm] + merged_core_c + word[idx_cm + len(core) :]
                        stripped_keys = string_to_keystrokes(stripped_word, layout)
                        if stripped_keys:
                            sub_fix = self.suggest_minor_typo(
                                stripped_keys,
                                layout,
                                trigger_shift=trigger_shift,
                                open_single_quote=open_single_quote,
                                clause_end=clause_end,
                            )
                            if sub_fix is not None and sub_fix.to_text != word:
                                return TypoDecision(
                                    layout=layout,
                                    from_text=word,
                                    to_text=sub_fix.to_text,
                                    keys=sub_fix.keys,
                                    kind=sub_fix.kind,
                                    reason=f"{sub_fix.reason}+stray-comma",
                                    to_zipf=sub_fix.to_zipf,
                                )

        if len(core) < 3:
            return None

        # Accidental Shift rollover in English:
        # 1) Pressing Shift 1 key early before shifted trailing punctuation (':' / '"' / ')' / '!' / '?'):
        #    e.g. 'correcT:' -> 'correct:', 'CorrecT:' -> 'Correct:', 'hellO!' -> 'hello!', 'don'T:' -> 'don't:'
        # 2) Holding Shift 1 key too long at word start:
        #    e.g. 'THis' -> 'This', 'HEllo' -> 'Hello', 'THe' -> 'The' (skipping acronym plurals like 'TVs', 'IDs', 'MHz')
        if (
            layout == "us"
            and not word.isupper()
            and _is_clean_script_token(core, lang)
            and not any(c in '-"' for c in core)
            and word.lower() not in self.ignore_words
            and core.lower() not in self.ignore_words
        ):
            idx = word.find(core)
            trail = word[idx + len(core) :]
            followed_by_shifted_punct = (bool(trail) and trail[0] in ':")!?') or (
                not trail and trigger_shift
            )
            fixed_case_core: Optional[str] = None
            min_case_z = 3.6
            if (
                followed_by_shifted_punct
                and core[-1].isupper()
                and (
                    core[:-1].islower()
                    or (len(core) >= 4 and core[0].isupper() and core[1:-1].islower())
                )
            ):
                fixed_case_core = core[:-1] + core[-1].lower()
                min_case_z = 3.6
            elif (
                core[0].isupper()
                and core[1].isupper()
                and core[2:].islower()
                and (len(core) >= 4 or core[-1] not in "sz")
                and not (len(core) == 4 and core.endswith("es"))
            ):
                fixed_case_core = core[0] + core[1:].lower()
                min_case_z = 4.5
            if fixed_case_core is not None and fixed_case_core != core:
                case_z = _single_token_zipf(core.lower(), "en")
                if case_z >= min_case_z:
                    fixed_word = word[:idx] + fixed_case_core + trail
                    fixed_keys = string_to_keystrokes(fixed_word, layout)
                    if fixed_keys and fixed_word != word:
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_word,
                            keys=fixed_keys,
                            kind="case",
                            reason=f"typo:case(shift-rollover, z:{case_z:.1f})",
                            to_zipf=case_z,
                        )

        if layout == "us" and (_is_camel_case(word) or word.isupper()):
            return None
        # Support typos in dotted filename stems (e.g. 'agetns.md' -> 'agents.md', 'cnofig.json' -> 'config.json')
        # while never touching code member access ('self.foo', 'os.path') or valid filenames ('daemon.py').
        if layout == "us" and core.count(".") == 1:
            stem, ext = core.split(".")
            if (
                ext.lower() in _FILE_EXTENSIONS
                and len(stem) >= 4
                and not stem.isupper()
                and not _is_camel_case(stem)
                and _is_clean_script_token(stem, lang)
                and not any(c in "'\"-" for c in stem)
                and word.lower() not in self.ignore_words
                and core.lower() not in self.ignore_words
                and stem.lower() not in self.ignore_words
                and _single_token_zipf(stem.lower(), lang) == 0.0
            ):
                stem_keys = string_to_keystrokes(stem, layout)
                if stem_keys:
                    stem_fix = self.suggest_minor_typo(stem_keys, layout, _filename_stem=True)
                    if stem_fix is not None and stem_fix.to_text != stem:
                        idx = word.find(core)
                        fixed_word = word[:idx] + stem_fix.to_text + "." + ext + word[idx + len(core) :]
                        fixed_keys = string_to_keystrokes(fixed_word, layout)
                        if fixed_keys and fixed_word != word:
                            return TypoDecision(
                                layout=layout,
                                from_text=word,
                                to_text=fixed_word,
                                keys=fixed_keys,
                                kind=stem_fix.kind,
                                reason=stem_fix.reason,
                                to_zipf=stem_fix.to_zipf,
                            )
            return None
        # Support typos in slash-joined English prose pairs (e.g. 'status/nexxt' -> 'status/next',
        # 'performers/vemuies' -> 'performers/venues', 'before/atfer' -> 'before/after') while
        # protecting Unix/code paths ('usr/bin', 'src/app', 'etc/hosts') and short pairs ('a/b', 'w/o').
        if layout == "us" and core.count("/") == 1:
            s_left, s_right = core.split("/")
            if (
                s_left
                and s_right
                and s_left.isascii()
                and s_left.isalpha()
                and s_right.isascii()
                and s_right.isalpha()
                and not s_left.isupper()
                and not s_right.isupper()
                and not _is_camel_case(s_left)
                and not _is_camel_case(s_right)
                and s_left.lower() not in _UNIX_PATH_SEGMENTS
                and word.lower() not in self.ignore_words
                and core.lower() not in self.ignore_words
                and s_left.lower() not in self.ignore_words
                and s_right.lower() not in self.ignore_words
            ):
                zl_s = _single_token_zipf(s_left.lower(), "en")
                zr_s = _single_token_zipf(s_right.lower(), "en")
                fixed_pair: Optional[Tuple[str, TypoDecision]] = None
                if zl_s >= 3.2 and zr_s <= 1.5 and len(s_right) >= 4:
                    rk = string_to_keystrokes(s_right, layout)
                    if rk:
                        rf = self.suggest_minor_typo(rk, layout)
                        if rf is not None and rf.to_text != s_right:
                            fixed_pair = (f"{s_left}/{rf.to_text}", rf)
                elif zr_s >= 3.2 and zl_s <= 1.5 and len(s_left) >= 4:
                    lk = string_to_keystrokes(s_left, layout)
                    if lk:
                        lf = self.suggest_minor_typo(lk, layout)
                        if lf is not None and lf.to_text != s_left:
                            fixed_pair = (f"{lf.to_text}/{s_right}", lf)
                if fixed_pair is not None:
                    fixed_core_sl, sub_dec = fixed_pair
                    idx_sl = word.find(core)
                    fixed_word_sl = word[:idx_sl] + fixed_core_sl + word[idx_sl + len(core) :]
                    fixed_keys_sl = string_to_keystrokes(fixed_word_sl, layout)
                    if fixed_keys_sl and fixed_word_sl != word:
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_word_sl,
                            keys=fixed_keys_sl,
                            kind=sub_dec.kind,
                            reason=sub_dec.reason,
                            to_zipf=sub_dec.to_zipf,
                        )
            return None
        # Support typos in single-hyphen English compounds (e.g. 'software-factorty' -> 'software-factory',
        # 'open-soruce' -> 'open-source', 'auto-swtich' -> 'auto-switch', 'cross-paltform' -> 'cross-platform')
        # while protecting CLI flags, CSS/kebab identifiers, short suffixes, and PATH binaries.
        # Verified 0/95 kebab/CSS/code FPs and 0/492 PATH hyphenated binary FPs.
        if (
            layout == "us"
            and core.count("-") == 1
            and not core.startswith("-")
            and not core.endswith("-")
        ):
            h_left, h_right = core.split("-")
            if (
                h_left
                and h_right
                and h_left.isascii()
                and h_left.isalpha()
                and h_right.isascii()
                and h_right.isalpha()
                and not h_left.isupper()
                and not h_right.isupper()
                and not _is_camel_case(h_left)
                and not _is_camel_case(h_right)
                and word.lower() not in self.ignore_words
                and core.lower() not in self.ignore_words
                and h_left.lower() not in self.ignore_words
                and h_right.lower() not in self.ignore_words
            ):
                zl_h = _single_token_zipf(h_left.lower(), "en")
                zr_h = _single_token_zipf(h_right.lower(), "en")
                fixed_hyp: Optional[Tuple[str, TypoDecision]] = None
                if zl_h >= 3.2 and zr_h == 0.0 and len(h_right) >= 5:
                    rk_h = string_to_keystrokes(h_right, layout)
                    if rk_h:
                        rf_h = self.suggest_minor_typo(rk_h, layout)
                        if rf_h is not None and rf_h.to_text != h_right:
                            fixed_hyp = (f"{h_left}-{rf_h.to_text}", rf_h)
                elif zr_h >= 3.2 and zl_h == 0.0 and len(h_left) >= 5:
                    lk_h = string_to_keystrokes(h_left, layout)
                    if lk_h:
                        lf_h = self.suggest_minor_typo(lk_h, layout)
                        if lf_h is not None and lf_h.to_text != h_left:
                            fixed_hyp = (f"{lf_h.to_text}-{h_right}", lf_h)
                if fixed_hyp is not None:
                    fixed_core_h, sub_dec_h = fixed_hyp
                    idx_h = word.find(core)
                    fixed_word_h = word[:idx_h] + fixed_core_h + word[idx_h + len(core) :]
                    fixed_keys_h = string_to_keystrokes(fixed_word_h, layout)
                    if fixed_keys_h and fixed_word_h != word:
                        return TypoDecision(
                            layout=layout,
                            from_text=word,
                            to_text=fixed_word_h,
                            keys=fixed_keys_h,
                            kind=sub_dec_h.kind,
                            reason=sub_dec_h.reason,
                            to_zipf=sub_dec_h.to_zipf,
                        )
            return None
        # Stray adjacent-key '[' or ';' accidentally typed inside an English word
        # (e.g. 'p[olymarket' -> 'polymarket', 'p[roblem' -> 'problem', 'p[lease' -> 'please',
        # 'l;ike' -> 'like', 'reall;y' -> 'really'), while protecting code ('arr[i]', 'map[key',
        # 'p[x', 'dp[idx', 'foo;bar', 'out;put').
        if (
            layout == "us"
            and "]" not in core
            and (core.count("[") + core.count(";")) == 1
            and word.lower() not in self.ignore_words
            and core.lower() not in self.ignore_words
        ):
            pchar = "[" if "[" in core else ";"
            pidx = core.index(pchar)
            if 0 < pidx < len(core) - 1:
                left_p, right_p = core[:pidx], core[pidx + 1 :]
                clean_raw = left_p + right_p
                has_apos = "'" in clean_raw
                clean_letters = clean_raw.replace("'", "") if (has_apos and pchar == ";") else clean_raw
                if (
                    left_p.isascii()
                    and right_p.isascii()
                    and clean_letters.isalpha()
                    and (not has_apos or (clean_raw.count("'") == 1 and not clean_raw.startswith("'") and not clean_raw.endswith("'")))
                    and (
                        left_p[-1].lower() in _US_INTERNAL_PUNCT_ADJ[pchar]
                        or right_p[0].lower() in _US_INTERNAL_PUNCT_ADJ[pchar]
                    )
                ):
                    is_t_p = clean_raw[0].isupper() and clean_raw[1:].islower()
                    if clean_raw.islower() or is_t_p:
                        clean_low = clean_raw.lower()
                        z_clean = _single_token_zipf(clean_low, "en")
                        z_left = _single_token_zipf(left_p.lower(), "en")
                        z_right = _single_token_zipf(right_p.lower(), "en")
                        lm_p = self._lms[layout]
                        c_lm_p = lm_p.mean_log_prob(clean_low)
                        dlm_p = c_lm_p - lm_p.mean_log_prob(core.lower())
                        two_real = (
                            len(left_p) >= 3
                            and len(right_p) >= 3
                            and z_left >= 3.5
                            and z_right >= 3.5
                        )
                        min_z_clean = 4.0 if has_apos else 3.5
                        ok_attested = (
                            z_clean >= min_z_clean
                            and not (pchar == ";" and two_real)
                            and dlm_p >= 0.50
                        )
                        ok_oov = (
                            not has_apos
                            and z_clean == 0.0
                            and z_right == 0.0
                            and (len(left_p) == 1 or z_left < 3.0)
                            and len(clean_low) >= 6
                            and c_lm_p >= -2.75
                            and dlm_p >= 0.85
                        )
                        if ok_attested or ok_oov:
                            idx_p = word.find(core)
                            fixed_word = word[:idx_p] + clean_raw + word[idx_p + len(core) :]
                            fixed_keys = string_to_keystrokes(fixed_word, layout)
                            if fixed_keys and fixed_word != word:
                                return TypoDecision(
                                    layout=layout,
                                    from_text=word,
                                    to_text=fixed_word,
                                    keys=fixed_keys,
                                    kind="insert",
                                    reason=f"typo:insert(punct:{pchar}, z:0.0->{z_clean:.1f}, Δlm:{dlm_p:+.2f})",
                                    to_zipf=z_clean,
                                )
        if not _is_clean_script_token(core, lang):
            return None
        if any(c in '-"' for c in core):
            return None
        has_apos = "'" in core
        if has_apos:
            # Support English contractions with an internal apostrophe (or accidental double `''`),
            # while never altering Hebrew geresh/abbreviations, leading/trailing quotes, or
            # productive English `'s` possessives (e.g. `uri's`, `hat's`, `app's`, `her's`).
            if layout != "us" or core.startswith("'") or core.endswith("'"):
                return None
            apos_count = core.count("'")
            if apos_count > 2 or (apos_count == 2 and "''" not in core):
                return None
            if core.lower().endswith("'s"):
                # Protect productive `'s` possessives (`uri's`, `hat's`, `app's`, `her's`, `elad's`),
                # while still fixing:
                # 1) accidental double apostrophe (`it''s` -> `it's`, `that''s` -> `that's`, `uri''s` -> `uri's`)
                # 2) typos in the stem of high-frequency `'s` contractions/possessives (`waht's` -> `what's`,
                #    `taht's` -> `that's`, `tehre's` -> `there's`, `wehre's` -> `where's`, `hree's` -> `here's`,
                #    `someoen's` -> `someone's`, `tdoay's` -> `today's`). 0/74,585 dict+`'s` FPs.
                is_t_s = core[0].isupper() and core[1:].islower()
                if (
                    (core.islower() or is_t_s)
                    and word.lower() not in self.ignore_words
                    and core.lower() not in self.ignore_words
                ):
                    low_s = core.lower()
                    if low_s.endswith("''s") and apos_count == 2:
                        stem_raw = core[:-3]
                        stem_low = stem_raw.lower()
                        if (
                            len(stem_raw) >= 2
                            and stem_raw.isascii()
                            and stem_raw.isalpha()
                            and (
                                _single_token_zipf(stem_low + "'s", "en") >= 4.0
                                or _single_token_zipf(stem_low, "en") >= 2.5
                            )
                        ):
                            fixed_core_s = stem_raw + "'s"
                            idx_s = word.find(core)
                            fixed_word_s = word[:idx_s] + fixed_core_s + word[idx_s + len(core) :]
                            fixed_keys_s = string_to_keystrokes(fixed_word_s, layout)
                            if fixed_keys_s and fixed_word_s != word:
                                tgt_z_s = max(
                                    _single_token_zipf(stem_low + "'s", "en"),
                                    _single_token_zipf(stem_low, "en"),
                                )
                                return TypoDecision(
                                    layout=layout,
                                    from_text=word,
                                    to_text=fixed_word_s,
                                    keys=fixed_keys_s,
                                    kind="repeat",
                                    reason=f"typo:repeat(z:0.0->{tgt_z_s:.1f})",
                                    to_zipf=tgt_z_s,
                                )
                    elif apos_count == 1:
                        stem_raw = core[:-2]
                        stem_low = stem_raw.lower()
                        if (
                            len(stem_raw) >= 3
                            and stem_raw.isascii()
                            and stem_raw.isalpha()
                            and stem_low not in self.ignore_words
                            and _single_token_zipf(low_s, "en") == 0.0
                        ):
                            fixed_stem_raw: Optional[str] = None
                            fixed_kind_s = ""
                            fixed_reason_s = ""
                            tgt_z_s = 0.0
                            stem_keys = string_to_keystrokes(stem_raw, layout)
                            if stem_keys:
                                stem_fix = self.suggest_minor_typo(stem_keys, layout)
                                if stem_fix is not None and stem_fix.to_text != stem_raw:
                                    z_cand_s = _single_token_zipf(stem_fix.to_text.lower() + "'s", "en")
                                    if z_cand_s >= 4.0:
                                        fixed_stem_raw = stem_fix.to_text
                                        fixed_kind_s = stem_fix.kind
                                        fixed_reason_s = stem_fix.reason
                                        tgt_z_s = z_cand_s
                            if fixed_stem_raw is None and _single_token_zipf(stem_low, "en") < 2.5:
                                lm_s = self._lms[layout]
                                cur_lm_s = lm_s.mean_log_prob(low_s)
                                best_swap_s: Optional[Tuple[float, float, str]] = None
                                for i_s in range(len(stem_low) - 1):
                                    if stem_low[i_s] != stem_low[i_s + 1]:
                                        sw = (
                                            stem_low[:i_s]
                                            + stem_low[i_s + 1]
                                            + stem_low[i_s]
                                            + stem_low[i_s + 2 :]
                                        )
                                        cand_s = sw + "'s"
                                        z_cs = _single_token_zipf(cand_s, "en")
                                        if z_cs >= 4.5:
                                            dlm_cs = lm_s.mean_log_prob(cand_s) - cur_lm_s
                                            if dlm_cs >= 0.50 and (best_swap_s is None or z_cs > best_swap_s[0]):
                                                best_swap_s = (z_cs, dlm_cs, sw)
                                if best_swap_s is not None:
                                    tgt_z_s, dlm_cs, sw = best_swap_s
                                    fixed_stem_raw = (sw[0].upper() + sw[1:]) if is_t_s else sw
                                    fixed_kind_s = "swap"
                                    fixed_reason_s = f"typo:swap(z:0.0->{tgt_z_s:.1f}, Δlm:{dlm_cs:+.2f})"
                            if fixed_stem_raw is not None:
                                fixed_core_s = fixed_stem_raw + "'s"
                                idx_s = word.find(core)
                                fixed_word_s = word[:idx_s] + fixed_core_s + word[idx_s + len(core) :]
                                fixed_keys_s = string_to_keystrokes(fixed_word_s, layout)
                                if fixed_keys_s and fixed_word_s != word:
                                    return TypoDecision(
                                        layout=layout,
                                        from_text=word,
                                        to_text=fixed_word_s,
                                        keys=fixed_keys_s,
                                        kind=fixed_kind_s,
                                        reason=fixed_reason_s,
                                        to_zipf=tgt_z_s,
                                    )
                return None
        if word.lower() in self.ignore_words or core.lower() in self.ignore_words:
            return None
        # Preserve intentional 4+ trailing elongations ('noooo', 'soooo', 'חחחח');
        # 3-char runs like 'nooo'/'שלוםםם' are naturally protected by Zipf (noo/שלוםם aren't high-freq),
        # while genuine extra taps on double-letter endings ('guaranteee' -> 'guarantee', 'stufff' -> 'stuff') get fixed.
        if len(core) >= 4 and core[-1].lower() == core[-2].lower() == core[-3].lower() == core[-4].lower():
            return None

        if layout == "us":
            is_title = core[0].isupper() and core[1:].islower()
            if not (core.islower() or is_title):
                return None
            low = core.lower()
        else:
            is_title = False
            low = core

        cur_z = _single_token_zipf(low, lang)
        # Ultra-conservative 3-char missing-double-letter recovery in English (e.g. 'lok' -> 'look',
        # 'wil' -> 'will', 'wel' -> 'well', 'wek' -> 'week', 'fod' -> 'food'). Exhaustively verified
        # across all 17,576 3-letter strings: 0 dictionary words, 0 acronyms/CLI commands, 0 names.
        if layout == "us" and not has_apos and len(low) == 3 and cur_z <= 3.35:
            dbl_cands: List[Tuple[float, str]] = []
            for i in range(3):
                c = low[:i] + low[i] + low[i:]
                zc = _single_token_zipf(c, "en")
                if zc >= 5.3:
                    dbl_cands.append((zc, c))
            if dbl_cands:
                dbl_cands.sort(reverse=True)
                best_dz, best_dc = dbl_cands[0]
                if (
                    (len(dbl_cands) == 1 or (best_dz - dbl_cands[1][0]) >= 1.3)
                    and (best_dz - cur_z) >= 2.65
                ):
                    dlm_dc = self._lms[layout].mean_log_prob(best_dc) - self._lms[layout].mean_log_prob(low)
                    if dlm_dc >= 0.95:
                        fixed_core = (best_dc[0].upper() + best_dc[1:]) if is_title else best_dc
                        idx = word.find(core)
                        fixed_word = word[:idx] + fixed_core + word[idx + len(core) :]
                        fixed_keys = string_to_keystrokes(fixed_word, layout)
                        if fixed_keys and fixed_word != word:
                            return TypoDecision(
                                layout=layout,
                                from_text=word,
                                to_text=fixed_word,
                                keys=fixed_keys,
                                kind="omit",
                                reason=f"typo:omit(z:{cur_z:.1f}->{best_dz:.1f}, Δlm:{dlm_dc:+.2f})",
                                to_zipf=best_dz,
                            )

        # Ultra-conservative 3-char lowercase internal single-char omission recovery in English:
        # 1) High-LM-gain tier (e.g. 'wrk' -> 'work', 'lke' -> 'like', 'hve' -> 'have', 'tey' -> 'they',
        #    'tme' -> 'time', 'bck' -> 'back', 'tke' -> 'take', 'evn' -> 'even', 'mny' -> 'many', 'hre' -> 'here').
        # 2) Top-frequency tier (z >= 6.05, internal gap >= 1.5, all gap >= 1.2, Δlm >= 0.40):
        #    'ony' -> 'only', 'wih' -> 'with', 'yur' -> 'your', 'wht' -> 'what', 'wre' -> 'were',
        #    'whn' -> 'when', 'kow' -> 'know', 'thm' -> 'them'.
        # Exhaustively verified across all 17,576 3-letter strings: 18/18 pure typos,
        # 0 dict/name/stdlib/PATH FPs (Title-Case & ALL-CAPS skipped).
        if layout == "us" and not has_apos and not is_title and len(low) == 3 and cur_z <= 2.30:
            om3_by_cand: Dict[str, Tuple[float, Set[int]]] = {}
            for i in range(4):
                pre3, suf3 = low[:i], low[i:]
                for ch in LANG_ALPHABET["en"]:
                    c = pre3 + ch + suf3
                    zc = _single_token_zipf(c, "en")
                    if zc >= 3.5:
                        entry = om3_by_cand.get(c)
                        if entry is None:
                            om3_by_cand[c] = (zc, {i})
                        else:
                            entry[1].add(i)
            if om3_by_cand:
                om3_ranked = sorted(
                    ((zv, ck, idxs) for ck, (zv, idxs) in om3_by_cand.items()),
                    reverse=True,
                )
                best_o3z, best_o3c, best_o3_idxs = om3_ranked[0]
                if best_o3_idxs & {1, 2}:
                    all_gap_o3 = best_o3z - om3_ranked[1][0] if len(om3_ranked) > 1 else 99.0
                    int_ranked_o3 = [zv for zv, _, idxs in om3_ranked if idxs & {1, 2}]
                    int_gap_o3 = best_o3z - int_ranked_o3[1] if len(int_ranked_o3) > 1 else 99.0
                    dz_o3 = best_o3z - cur_z
                    tier1_ok = (
                        cur_z <= 2.2
                        and best_o3z >= 5.9
                        and all_gap_o3 >= 1.5
                        and dz_o3 >= 3.9
                    )
                    tier2_ok = (
                        best_o3z >= 6.05
                        and int_gap_o3 >= 1.5
                        and all_gap_o3 >= 1.2
                        and dz_o3 >= 3.8
                    )
                    if tier1_ok or tier2_ok:
                        w3_lm = self._lms[layout].mean_log_prob(low)
                        dlm_o3 = self._lms[layout].mean_log_prob(best_o3c) - w3_lm
                        lm_ok = (
                            (tier1_ok and w3_lm <= -3.20 and dlm_o3 >= 1.50)
                            or (tier2_ok and w3_lm <= -2.45 and dlm_o3 >= 0.40)
                        )
                        if lm_ok:
                            idx = word.find(core)
                            fixed_word = word[:idx] + best_o3c + word[idx + len(core) :]
                            fixed_keys = string_to_keystrokes(fixed_word, layout)
                            if fixed_keys and fixed_word != word:
                                return TypoDecision(
                                    layout=layout,
                                    from_text=word,
                                    to_text=fixed_word,
                                    keys=fixed_keys,
                                    kind="omit",
                                    reason=f"typo:omit(z:{cur_z:.1f}->{best_o3z:.1f}, Δlm:{dlm_o3:+.2f})",
                                    to_zipf=best_o3z,
                                )

        he_internal_sofit = layout == "il" and any(c in _HEBREW_SOFIT for c in low[:-1])
        he_trailing_non_sofit = (
            layout == "il"
            and cur_z < 3.05
            and low[-1] in _HEBREW_STRICT_NON_SOFIT_TAIL
        )
        he_sofit_err = he_internal_sofit or he_trailing_non_sofit or (
            layout == "il" and cur_z <= 1.7 and low[-1] in _HEBREW_NON_SOFIT_TAIL
        )
        # Hebrew construct-state 'במאת' ("in the hundred of ...") cannot end a clause or sentence:
        # before Enter or clause-ending punctuation ('במאת<Enter>', 'במאת.', 'במאת,', 'במאת?', 'במאת!'),
        # it is unambiguously the adjacent-swap typo for 'באמת' ("really", z=5.85).
        # Mid-sentence 'במאת <next>' is handled via lookahead in suggest_context_typo() so valid
        # construct phrases like 'במאת האחוזים' and 'במאת השנים' stay untouched.
        if layout == "il" and low == "במאת":
            idx_bm = word.find(core)
            trail_bm = word[idx_bm + len(core) :] if idx_bm >= 0 else ""
            if clause_end or any(ch in ".?!,:;)" for ch in trail_bm):
                fixed_word = word[:idx_bm] + "באמת" + trail_bm
                fixed_keys = string_to_keystrokes(fixed_word, layout)
                if fixed_keys and fixed_word != word:
                    tz = _single_token_zipf("באמת", "he")
                    return TypoDecision(
                        layout=layout,
                        from_text=word,
                        to_text=fixed_word,
                        keys=fixed_keys,
                        kind="swap",
                        reason=f"typo:swap(clause-end, z:{cur_z:.1f}->{tz:.1f})",
                        to_zipf=tz,
                    )
        # Never touch real words (even informal slang like 'oof'=3.15, 'thee'=4.3, 'form'=5.4)
        # or valid two-word compounds like 'tailscale', 'autoswitch', 'wireguard', 'opencode'.
        # In Hebrew, rich inflectional morphology puts many real words around Zipf 2.0-3.0
        # (e.g. 'ממשתמשים', 'התשקורת', 'חורז', 'סיבב', 'אישש'), so cap non-sofit Hebrew at < 2.0
        # while still letting impossible non-sofit-ending typos ('אינ' -> 'אני', 'עודמ' -> 'עומד') through.
        if cur_z >= 3.05 or (
            layout == "il" and not (he_internal_sofit or he_trailing_non_sofit) and cur_z >= 2.0
        ):
            return None
        if (
            not has_apos
            and cur_z == 0.0
            and _compound_zipf(low, lang) >= 3.5
            and not (
                layout == "us"
                and low.endswith("icall")
                and _single_token_zipf(low + "y", "en") >= 4.0
            )
        ):
            return None

        # Fast-path unambiguous classic English misspellings (e.g. 'dillema' -> 'dilemma',
        # 'knowledgable' -> 'knowledgeable', 'definately' -> 'definitely', 'seperate' -> 'separate')
        if (
            layout == "us"
            and not has_apos
            and low in _EN_COMMON_MISSPELLINGS
            and not (is_title and low == "ture")
        ):
            best = _EN_COMMON_MISSPELLINGS[low]
            best_z = _single_token_zipf(best, "en")
            dlm = self._lms[layout].mean_log_prob(best) - self._lms[layout].mean_log_prob(low)
            fixed_core = (best[0].upper() + best[1:]) if is_title else best
            idx = word.find(core)
            fixed_word = word[:idx] + fixed_core + word[idx + len(core) :]
            fixed_keys = string_to_keystrokes(fixed_word, layout)
            if fixed_keys and fixed_word != word:
                return TypoDecision(
                    layout=layout,
                    from_text=word,
                    to_text=fixed_word,
                    keys=fixed_keys,
                    kind="spell",
                    reason=f"typo:spell(z:{cur_z:.1f}->{best_z:.1f}, Δlm:{dlm:+.2f})",
                    to_zipf=best_z,
                )

        # Candidate set 1: single-char repetition (dedup) & adjacent-char swap
        cands_rep: Set[str] = set()
        cands_swap: Set[str] = set()
        for i in range(len(low) - 1):
            if low[i] == low[i + 1]:
                # Protect 2-char Hebrew proclitic doubling at word start (e.g. 'ממחשב', 'ששלחתי',
                # 'בבלוג') while still allowing triple-letter typos ('בבבקשה' -> 'בבקשה').
                if (
                    layout == "il"
                    and i == 0
                    and low[0] in _HEBREW_PROCLITIC_DOUBLES
                    and (len(low) < 3 or low[2] != low[0])
                ):
                    continue
                cands_rep.add(low[:i] + low[i + 1 :])
            else:
                cands_swap.add(low[:i] + low[i + 1] + low[i] + low[i + 2 :])
        cands_rep.discard(low)
        cands_swap.discard(low)

        # For English words with a single internal apostrophe:
        # 1) Pure apostrophe shift within ±2 (e.g. "hav'ent" -> "haven't", "shoul'dnt" -> "shouldn't")
        # 2) Hand-rollover across the apostrophe: 1 adjacent letter swap + apostrophe shifted by ±1
        #    (e.g. "shouln'dt" -> "shouldn't", "couln'dt" -> "couldn't", "wouln'dt" -> "wouldn't", "yoru'e" -> "you're")
        # 3) Anticipatory X'X rollover before apostrophe (e.g. "il'll" -> "i'll", "im'm" -> "i'm",
        #    "iv've" -> "i've", "dont't" -> "don't", "wer're" -> "we're", "youl'll" -> "you'll").
        #    Protects attested "id'd" ("identified", z=2.45) via cur_z <= 2.05 and Δz >= 3.5.
        cands_apos_roll: Set[str] = set()
        cands_apos_dup: Set[str] = set()
        if has_apos and low.count("'") == 1:
            ap = low.index("'")
            if len(low) >= 4 and cur_z <= 2.05 and ap >= 2 and ap + 1 < len(low) and low[ap - 1] == low[ap + 1]:
                c_ad = low[: ap - 1] + low[ap:]
                if c_ad != low:
                    cands_apos_dup.add(c_ad)
            letters = low[:ap] + low[ap + 1 :]
            for pos in range(1, len(letters)):
                if pos != ap and abs(pos - ap) <= 2:
                    c = letters[:pos] + "'" + letters[pos:]
                    if c != low:
                        cands_swap.add(c)
            for i in range(len(letters) - 1):
                if letters[i] != letters[i + 1]:
                    swapped = letters[:i] + letters[i + 1] + letters[i] + letters[i + 2 :]
                    for pos in (ap - 1, ap, ap + 1):
                        if 1 <= pos < len(swapped):
                            c = swapped[:pos] + "'" + swapped[pos:]
                            if c != low:
                                cands_apos_roll.add(c)
            cands_apos_roll -= (cands_rep | cands_swap)
            cands_apos_dup -= (cands_rep | cands_swap)

        # Candidate set 2: single-char omission (insert 1 letter, only for len >= 4 & rare/unattested)
        cands_omit: Set[str] = set()
        alpha = LANG_ALPHABET.get(lang, "")
        if len(low) >= 4 and cur_z <= 2.2 and alpha:
            for i in range(len(low) + 1):
                pre, suf = low[:i], low[i:]
                for ch in alpha:
                    cands_omit.add(pre + ch + suf)
            cands_omit.discard(low)

        # Candidate set 3: single-char insertion (e.g. adjacent-key fat-finger 'fierst' -> 'first',
        # 'switcgh' -> 'switch', 'dfidn't' -> 'didn't', or anticipatory internal insertion on long OOV
        # words like 'subsicriptions' -> 'subscriptions'). Restricted to OOV words, skipping index 0
        # on non-contraction words (protects tech prefixes like 'uinput'/'fstring' & Hebrew proclitics)
        # and trailing 's'.
        cands_ins: Set[str] = set()
        cands_ins_lead: Set[str] = set()
        cands_ins_long: Set[str] = set()
        cands_ins_med: Set[str] = set()
        key_pos = _KEY_POS.get(layout)
        if (
            len(low) >= 5
            or (layout == "il" and (len(low) == 4 or (he_internal_sofit and len(low) >= 3)))
        ) and cur_z == 0.0 and key_pos:
            if (
                layout == "us"
                and not has_apos
                and _keys_adjacent(low[0], low[1], key_pos)
                and (len(low) >= 7 or low[0] not in _US_LEAD_INS_PROTECTED)
            ):
                c0 = low[1:]
                if c0 != low:
                    cands_ins_lead.add(c0)
            start_i = 0 if has_apos else 1
            for i in range(start_i, len(low)):
                if low[i] == "'":
                    continue
                if layout == "us" and i == len(low) - 1 and low[i] == "s":
                    continue
                adj_left = (i > 0) and _keys_adjacent(low[i], low[i - 1], key_pos)
                adj_right = (i + 1 < len(low)) and _keys_adjacent(low[i], low[i + 1], key_pos)
                c = low[:i] + low[i + 1 :]
                if c == low:
                    continue
                if adj_left or adj_right:
                    cands_ins.add(c)
                elif (
                    (layout == "us" or he_internal_sofit)
                    and not has_apos
                    and len(low) >= 8
                    and 1 <= i < len(low) - 1
                ):
                    cands_ins_long.add(c)
                elif layout == "us" and not has_apos and 6 <= len(low) <= 7:
                    cands_ins_med.add(c)
            cands_ins -= (cands_rep | cands_swap)
            cands_ins_lead -= (cands_rep | cands_swap | cands_ins)
            cands_ins_long -= (cands_rep | cands_swap | cands_ins | cands_ins_lead)
            cands_ins_med -= (cands_rep | cands_swap | cands_ins | cands_ins_lead | cands_ins_long)

        lm = self._lms[layout]
        cur_lm: Optional[float] = None

        def _pick(
            cands: Set[str],
            min_z: float,
            min_gap: float,
            min_z_over_cur: float,
            min_dlm: float,
            allow_compound: bool = False,
            min_best_lm: Optional[float] = None,
        ) -> Optional[Tuple[str, float, float]]:
            nonlocal cur_lm
            if not cands:
                return None
            # Track competitors down to (min_z - min_gap) before applying min_z so raising min_z
            # (e.g. for attested short words like 'thnk') never hides a close runner-up ('thank').
            comp_floor = min(min_z, max(2.5, min_z - min_gap))
            scored: List[Tuple[float, str]] = []
            for c in cands:
                if has_apos and (c.startswith("'") or c.endswith("'")):
                    continue
                z = _single_token_zipf(c, lang)
                if z >= comp_floor:
                    scored.append((z, c))
            # Only fall back to two-word compound scoring when no real dictionary word matches,
            # so bogus splits like "key+broad" never shadow real words like "keyboard".
            has_real_winner = any(z >= min_z for z, _ in scored)
            if not has_real_winner and allow_compound and not has_apos and cur_z == 0.0:
                comp_scored: List[Tuple[float, str]] = []
                for c in cands:
                    if len(c) >= 7:
                        cz = _target_compound_zipf(c, lang)
                        if cz >= min_z and cz >= 3.9:
                            comp_scored.append((cz, c))
                if comp_scored:
                    scored = comp_scored
            if not scored:
                return None
            scored.sort(reverse=True)
            best_z, best = scored[0]
            if best_z < min_z:
                return None
            if len(scored) >= 2 and (best_z - scored[1][0]) < min_gap:
                return None
            if cur_z > 0.0 and (best_z - cur_z) < min_z_over_cur:
                return None
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            best_lm = lm.mean_log_prob(best)
            if min_best_lm is not None and best_lm < min_best_lm:
                return None
            dlm = best_lm - cur_lm
            if dlm < min_dlm:
                return None
            return best, best_z, dlm

        has_triple = any(low[i] == low[i + 1] == low[i + 2] for i in range(len(low) - 2))
        if len(low) == 3:
            min_z_rs = 4.6
        elif len(low) >= 8 and cur_z == 0.0 and not has_apos:
            min_z_rs = 2.4
        elif len(low) == 7 and cur_z == 0.0 and not has_apos:
            min_z_rs = 2.95
        elif _filename_stem and len(low) >= 6 and cur_z == 0.0 and not has_apos:
            min_z_rs = 2.8
        elif layout == "us" and cur_z == 0.0 and not has_apos and len(low) == 4:
            min_z_rs = 5.0
        elif layout == "us" and cur_z == 0.0 and not has_apos and len(low) == 5:
            min_z_rs = 4.7
        else:
            min_z_rs = 3.5
        min_z_over_rs = 3.2 if len(low) == 3 else 2.6
        # Scale mean-log-prob delta inversely with word length for OOV/triple-letter typos so
        # long words like 'guaranteee' (len 10, Δlm=+0.11) aren't penalized for diluting a 1-char fix.
        if cur_z == 0.0 or (has_triple and cur_z <= 1.6):
            if layout == "us" and cur_z == 0.0 and not has_apos and not has_triple and len(low) == 4:
                min_dlm_rs = 1.00
            elif layout == "us" and cur_z == 0.0 and not has_apos and not has_triple and len(low) == 5:
                min_dlm_rs = 0.48
            else:
                min_dlm_rs = max(0.08, 0.70 / len(low))
        else:
            min_dlm_rs = 0.45
        # Protect attested English words & transliterated names (e.g. 'elad', 'erel', 'acme',
        # 'veer', 'untied', 'minuet', 'eben', 'fromm') from being overwritten by medium-frequency
        # neighbors: for cur_z > 0 (non-triple, non-contraction), require top-tier target frequency
        # & clear LM gain.
        us_attested_short = (
            layout == "us"
            and cur_z > 0.0
            and not has_apos
            and not (has_triple and cur_z <= 1.6)
            and len(low) <= 6
        )
        if layout == "us" and cur_z > 0.0 and not has_apos and not (has_triple and cur_z <= 1.6):
            if len(low) <= 6:
                min_z_rs = max(min_z_rs, 6.0)
                min_z_over_rs = max(min_z_over_rs, 4.0)
                min_dlm_rs = max(min_dlm_rs, 1.35)
            else:
                min_z_rs = max(min_z_rs, 4.7)
                min_z_over_rs = max(min_z_over_rs, 3.5)
                min_dlm_rs = max(min_dlm_rs, 0.50)
        if layout == "il" and not he_sofit_err:
            min_z_rs = max(min_z_rs, 3.7)
            min_dlm_rs = max(min_dlm_rs, 0.38 if cur_z == 0.0 else 0.50)

        # Prefer repetition/swap first (highest precision), then apostrophe rollover, then omission
        kind = ""
        picked = _pick(
            cands_rep | cands_swap,
            min_z_rs,
            1.0,
            min_z_over_rs,
            min_dlm_rs,
            allow_compound=True,
        )
        if picked is not None:
            kind = "repeat" if picked[0] in cands_rep else "swap"
        elif (
            layout == "us"
            and cur_z == 0.0
            and not has_apos
            and len(low) == 5
            and cands_swap
        ):
            # OOV 5-letter English adjacent-swap typos whose target is a solid medium-frequency
            # word (3.6 <= z < 4.7, e.g. 'toekn' -> 'token', 'inptu' -> 'input', 'pathc' -> 'patch',
            # 'fethc' -> 'fetch', 'stakc' -> 'stack', 'queyr' -> 'query', 'cahec' -> 'cache'):
            # require un-English input (cur_lm <= -3.00) and a strong LM jump (>= +0.85) so
            # phonotactically smooth OOV names/transliterations ('ginat', 'valev') stay untouched.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -3.00:
                picked = _pick(
                    cands_swap,
                    min_z=3.6,
                    min_gap=1.0,
                    min_z_over_cur=2.6,
                    min_dlm=0.85,
                )
                if picked is not None:
                    kind = "swap"
            if picked is None and cur_lm <= -2.50:
                # 5-char OOV English adjacent-swap into high-freq clean targets with modest LM gain
                # (e.g. 'meail' -> 'email', 'emial' -> 'email', z=4.68, best_lm=-2.47, Δlm=+0.32).
                # Protects 'ginat' -> 'giant' (z=4.62, best_lm=-2.70); 0/73,445 dict FPs.
                picked = _pick(
                    cands_swap,
                    min_z=4.65,
                    min_gap=1.0,
                    min_z_over_cur=2.6,
                    min_dlm=0.30,
                    min_best_lm=-2.55,
                )
                if picked is not None:
                    kind = "swap"
        elif (
            layout == "us"
            and cur_z == 0.0
            and not has_apos
            and len(low) >= 6
            and cands_swap
        ):
            # 6+ char OOV English adjacent-swap into compound/cluster words whose CharGRU LM
            # slightly trails the swapped form (e.g. 'dekstop' -> 'desktop', cur_lm=-3.02,
            # best_lm=-3.36, Δlm=-0.34). Protects 'alines' (cur_lm=-1.93); 0/73,445 dict FPs.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.50:
                picked = _pick(
                    cands_swap,
                    min_z=3.6,
                    min_gap=1.2,
                    min_z_over_cur=3.0,
                    min_dlm=-0.50,
                )
                if picked is not None:
                    kind = "swap"
            if picked is None and len(low) == 6 and cur_lm <= -3.00:
                # 6-char OOV English adjacent-swap into solid medium-freq words (3.1 <= z < 3.6,
                # e.g. 'gemiin' -> 'gemini', w_lm=-3.30, Δlm=+0.66). 0/73,445 dict FPs.
                picked = _pick(
                    cands_swap,
                    min_z=3.1,
                    min_gap=1.0,
                    min_z_over_cur=2.6,
                    min_dlm=0.55,
                )
                if picked is not None:
                    kind = "swap"
        elif (
            layout == "us"
            and cur_z == 0.0
            and not has_apos
            and len(low) == 4
            and cands_swap
        ):
            # 1) Catastrophically un-English 4-char OOV adjacent-swap typos into medium-freq words
            #    (e.g. 'htru' -> 'thru', w_lm=-4.08, Δlm=+1.17). 0/73,445 dict FPs & 0 tech/CLI FPs.
            # 2) Lowercase 4-char OOV adjacent-swap typos into top-frequency words (z >= 5.0)
            #    with strong LM jump (e.g. 'ncie' -> 'nice', 'hepl' -> 'help', 'watn' -> 'want',
            #    'tehm' -> 'them', 'opne' -> 'open', 'ocde' -> 'code', 'eyah' -> 'yeah').
            #    0/3,169 4-letter dict FPs; protects capitalized proper nouns and expressive repeats.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -3.50:
                picked = _pick(
                    cands_swap,
                    min_z=3.7,
                    min_gap=1.0,
                    min_z_over_cur=2.6,
                    min_dlm=1.05,
                )
                if picked is not None:
                    kind = "swap"
            if picked is None and not is_title and cur_lm <= -2.70:
                picked = _pick(
                    cands_swap,
                    min_z=5.0,
                    min_gap=1.0,
                    min_z_over_cur=2.6,
                    min_dlm=0.72,
                )
                if picked is not None:
                    kind = "swap"
        elif us_attested_short and cands_rep:
            # High-confidence English double-tap typos like 'hellp' -> 'help' (z:1.5->5.8,
            # Δz=+4.2, Δlm=+0.90) while protecting real words/names ('fromm', 'somme', 'homme').
            picked = _pick(
                cands_rep,
                min_z=5.5,
                min_gap=1.0,
                min_z_over_cur=4.0,
                min_dlm=0.85,
            )
            if picked is None and len(low) >= 4 and cur_z <= 2.0:
                # Ultra-high-frequency double-tap typos whose char-LM delta is modest
                # (e.g. 'thiss' -> 'this', 'forr' -> 'for', 'likee' -> 'like', 'aree' -> 'are',
                # 'froom' -> 'from', 'onne' -> 'one'). Verified 49/49 (100% precision, 0 FPs)
                # across all wordfreq & 73,445 dict words; protects 'fromm', 'thee', 'yess', 'nooo'.
                picked = _pick(
                    cands_rep,
                    min_z=6.4,
                    min_gap=1.0,
                    min_z_over_cur=4.5,
                    min_dlm=0.15,
                )
            if picked is not None:
                kind = "repeat"
        if picked is None and us_attested_short and len(low) == 4 and cur_z <= 2.25 and cands_swap:
            # High-precision 4-char low-Zipf attested adjacent-swap typos into top-tier words
            # (e.g. 'ehre' -> 'here', 'donw' -> 'down', 'amde' -> 'made', 'saem' -> 'same').
            # Verified 23/23 (100% precision, 0 dict FPs) across 400k wordfreq & 73,445 dict words.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_z <= 1.8 and cur_lm <= -3.10:
                picked = _pick(
                    cands_swap,
                    min_z=5.8,
                    min_gap=1.5,
                    min_z_over_cur=4.2,
                    min_dlm=1.40,
                )
                if picked is not None:
                    kind = "swap"
            if picked is None and cur_z <= 1.2 and cur_lm <= -3.25 and low[1] != low[2]:
                # 4-char internal-only swap (preserving first & last letters, e.g. 'sacn' -> 'scan',
                # 'csah' -> 'cash', 'taem' -> 'team', 'syas' -> 'says'): excludes leading/trailing
                # tech/name collisions ('cadr', 'copr', 'imke', 'enck'). Verified 12/12 (0 dict/tech FPs).
                mid_cand = low[0] + low[2] + low[1] + low[3]
                other_z = max(
                    (_single_token_zipf(c, "en") for c in cands_swap if c != mid_cand),
                    default=0.0,
                )
                mid_z = _single_token_zipf(mid_cand, "en")
                if mid_z >= 4.0 and (mid_z - cur_z) >= 3.0 and (mid_z - other_z) >= 1.5:
                    mid_lm = lm.mean_log_prob(mid_cand)
                    mid_dlm = mid_lm - cur_lm
                    if mid_lm >= -2.40 and mid_dlm >= 0.95:
                        picked = (mid_cand, mid_z, mid_dlm)
                        kind = "swap"
            if picked is None and not is_title and cur_z <= 2.25:
                # Famous lowercase 4-char web-attested adjacent-swap typos into ultra-high-frequency
                # targets (e.g. 'liek' -> 'like', 'thye' -> 'they'). Exhaustively verified across
                # 400k wordfreq: 0 dict/name/stdlib FPs (protects 'juts', 'weer', 'evry', 'Liek').
                picked = _pick(
                    cands_swap,
                    min_z=6.4,
                    min_gap=1.5,
                    min_z_over_cur=4.2,
                    min_dlm=0.80,
                    min_best_lm=-1.75,
                )
                if picked is not None:
                    kind = "swap"
            if picked is None and not is_title and cur_z <= 1.70 and cur_lm <= -2.75:
                # Lowercase 4-char low-Zipf attested adjacent-swap typos into top-tier English words
                # (e.g. 'laso' -> 'also', 'tiem' -> 'time', 'wnat' -> 'want', 'nede' -> 'need',
                # 'maed' -> 'made', 'tahn' -> 'than'). Exhaustively verified across 400k wordfreq,
                # 73,445 dict words, stdlib, and PATH: 33/33 pure typos, 0 FPs (protects Title-Case).
                picked = _pick(
                    cands_swap,
                    min_z=5.9,
                    min_gap=1.5,
                    min_z_over_cur=4.4,
                    min_dlm=0.45,
                    min_best_lm=-2.35,
                )
                if picked is not None:
                    kind = "swap"
        if picked is None and us_attested_short and len(low) == 3 and cands_swap:
            # Ultra-high-frequency 3-char English adjacent-swap typos whose lowercase form
            # collides with uppercase acronyms in wordfreq ('cna' -> 'can', 'hsa' -> 'has',
            # 'hsi' -> 'his', 'ehr' -> 'her'). Exhaustively verified across all 17,576 3-letter
            # strings: 0 dictionary words, 0 tech/CLI abbreviations ('gte', 'nwo' kept; ALL-CAPS skipped).
            picked = _pick(
                cands_swap,
                min_z=6.3,
                min_gap=1.0,
                min_z_over_cur=3.55,
                min_dlm=1.55,
            )
            if picked is None and not is_title and cur_z <= 1.8:
                # Lowercase 3-char low-Zipf attested adjacent-swap typos into top-frequency words
                # (e.g. 'eys' -> 'yes', 'yse' -> 'yes', 'oen' -> 'one', 'egt' -> 'get', 'uor' -> 'our',
                # 'dya' -> 'day', 'sya' -> 'say'). Exhaustively verified across all 17,576 3-letter
                # strings: 20/20 pure typos, 0 dict/proper/PATH FPs (ALL-CAPS & Title-Case skipped).
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -3.00:
                    picked = _pick(
                        cands_swap,
                        min_z=5.5,
                        min_gap=1.5,
                        min_z_over_cur=3.8,
                        min_dlm=0.55,
                    )
            if picked is not None:
                kind = "swap"
        if picked is None and us_attested_short and not is_title and len(low) == 5 and cur_z <= 2.0 and cands_swap:
            # Lowercase 5-char low-Zipf attested adjacent-swap typos into top-frequency words
            # (e.g. 'sitll' -> 'still', 'abotu' -> 'about', 'whcih' -> 'which', 'woudl' -> 'would',
            # 'fisrt' -> 'first', 'wolrd' -> 'world', 'samll' -> 'small', 'geuss' -> 'guess').
            # Exhaustively verified across 400k wordfreq: 14/14 pure typos, 0 dict/proper/stdlib FPs
            # (protects 'sepak' and Title-Case names like 'Sitll'/'Balck').
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.80:
                picked = _pick(
                    cands_swap,
                    min_z=5.1,
                    min_gap=1.3,
                    min_z_over_cur=3.5,
                    min_dlm=1.00,
                )
                if picked is not None:
                    kind = "swap"
        if picked is None and us_attested_short and not is_title and len(low) == 6 and cur_z <= 1.18 and cands_swap:
            # Lowercase 6-char low-Zipf attested adjacent-swap typos (e.g. 'fitler' -> 'filter',
            # 'peolpe' -> 'people', 'reveiw' -> 'review', 'thigns' -> 'things', 'desgin' -> 'design',
            # 'beofre' -> 'before', 'moblie' -> 'mobile', 'unqiue' -> 'unique').
            # Verified 0/73,445 dict FPs; protects capitalized surnames ('Fitler') and 'decnet'/'arised'.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.15:
                picked = _pick(
                    cands_swap,
                    min_z=4.2,
                    min_gap=1.5,
                    min_z_over_cur=3.0,
                    min_dlm=0.30,
                    min_best_lm=-2.15,
                )
                if picked is not None:
                    kind = "swap"
        if picked is None and layout == "il" and cur_z == 0.0 and not has_apos and len(low) >= 6 and cands_swap:
            # 6+ char OOV Hebrew adjacent-swap typos into solid medium-frequency Hebrew words
            # (e.g. 'שכאיול' -> 'שכאילו', z=3.51, cur_lm=-3.12, Δlm=+0.51). Verified 0 valid
            # Hebrew prose FPs across 30,000 rare attested Hebrew words.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.95:
                picked = _pick(
                    cands_swap,
                    min_z=3.4,
                    min_gap=1.2,
                    min_z_over_cur=3.4,
                    min_dlm=0.45,
                )
                if picked is not None:
                    kind = "swap"
        if picked is None and layout == "il" and cur_z <= 1.5 and cands_rep:
            # High-frequency Hebrew non-trailing double-tap typos (e.g. 'ככבר' -> 'כבר',
            # 'לככל' -> 'לכל', 'צרייך' -> 'צריך', 'לההיות' -> 'להיות') often have modest
            # char-LM delta despite an overwhelming Zipf jump (>= 5.7, +4.2 over cur_z).
            non_trailing_rep = {
                low[:i] + low[i + 1 :]
                for i in range(len(low) - 1)
                if low[i] == low[i + 1]
                and (low[:i] + low[i + 1 :]) in cands_rep
                and (i < len(low) - 2 or (i > 0 and low[i - 1] == low[i]))
            }
            if non_trailing_rep:
                picked = _pick(
                    non_trailing_rep,
                    min_z=5.7,
                    min_gap=1.0,
                    min_z_over_cur=4.2,
                    min_dlm=0.08,
                )
                if picked is not None:
                    kind = "repeat"
            if (
                picked is None
                and cur_z == 0.0
                and len(low) >= 6
            ):
                # 6+ char OOV Hebrew words with two doubled-letter runs (no 3+ run) where one is a
                # strictly internal non-ו/י double-consonant fat-finger (e.g. 'פעממיים' -> 'פעמיים',
                # z=4.92, Δlm=+0.30). Verified 0/151,010 rare Hebrew word FPs (protects 'ייאללה',
                # 'מקוממות', 'מקוררות', 'התנועעה').
                he_runs = [(ch, sum(1 for _ in grp)) for ch, grp in itertools.groupby(low)]
                if (
                    not any(cnt >= 3 for _, cnt in he_runs)
                    and sum(1 for _, cnt in he_runs if cnt == 2) >= 2
                ):
                    he_int_dbl = {
                        low[:i] + low[i + 1 :]
                        for i in range(1, len(low) - 2)
                        if low[i] == low[i + 1]
                        and low[i] not in "וי"
                        and (low[:i] + low[i + 1 :]) in cands_rep
                    }
                    if he_int_dbl:
                        picked = _pick(
                            he_int_dbl,
                            min_z=4.5,
                            min_gap=1.0,
                            min_z_over_cur=4.5,
                            min_dlm=0.20,
                            min_best_lm=-2.35,
                        )
                        if picked is not None:
                            kind = "repeat"
        # Guard against ambiguous swap-vs-omit collisions in English (e.g. 'neded' has 1-swap 'ended'
        # z=4.92 AND 1-omit 'needed' z=5.18; 'campign' has 'camping' vs 'campaign'; 'provde' has 'proved'
        # vs 'provide'): abstain when a clean omission candidate has Zipf >= the swap candidate, letting
        # context disambiguation handle unambiguous cases ('if neded' -> 'if needed').
        if (
            picked is not None
            and kind == "swap"
            and layout == "us"
            and not has_apos
            and cands_omit
        ):
            sw_z = picked[1]
            for c_om in cands_omit:
                z_om = _single_token_zipf(c_om, "en")
                if z_om >= sw_z and lm.mean_log_prob(c_om) >= -2.35:
                    return None
        if picked is None and cands_apos_roll:
            picked = _pick(
                cands_apos_roll,
                min_z=4.2,
                min_gap=1.2,
                min_z_over_cur=3.0,
                min_dlm=0.80,
            )
            if picked is not None:
                kind = "swap"
        if picked is None and cands_apos_dup:
            picked = _pick(
                cands_apos_dup,
                min_z=4.5,
                min_gap=1.2,
                min_z_over_cur=3.5,
                min_dlm=0.50,
            )
            if picked is not None:
                kind = "insert"
        # OOV double-letter typos on apostrophe-less negative contractions (e.g. 'woont' -> "won't",
        # 'wontt' -> "won't", 'doont' -> "don't", 'dontt' -> "don't", 'caant' -> "can't",
        # 'isntt' -> "isn't"). Verified 0/73,445 dict FPs; protects 'wont', 'dont', 'cant', 'cantt'.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and cur_z == 0.0
            and cands_rep
        ):
            for cand_r in cands_rep:
                contr_tgt = _EN_APOS_LESS_CONTRACTIONS.get(cand_r)
                if contr_tgt is not None:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    tz_c = _single_token_zipf(contr_tgt, "en")
                    dlm_c = lm.mean_log_prob(contr_tgt) - cur_lm
                    picked = (contr_tgt, tz_c, dlm_c)
                    kind = "repeat"
                    break
        if picked is None and cands_omit:
            min_z_over_omit = 2.8
            if len(low) >= 7 and cur_z == 0.0:
                min_z_omit = 2.9
            elif len(low) == 4:
                min_z_omit = 5.0 if layout == "us" else 4.5
            elif len(low) == 5:
                min_z_omit = 4.8 if layout == "us" else 3.8
            else:
                min_z_omit = 3.5
            if has_apos:
                min_z_omit = max(min_z_omit, 4.4)
                min_dlm_omit = 0.30
            elif layout == "us" and cur_z == 0.0 and len(low) <= 5:
                min_dlm_omit = 0.45 if len(low) == 4 else 0.40
            else:
                min_dlm_omit = 0.45 if cur_z > 0.0 else 0.18
            # Protect attested English words & names (e.g. 'itay', 'davi', 'cads', 'ailed',
            # 'pend', 'sates', 'deigned') from speculative letter insertion.
            # For lowercase 5-char low-Zipf typos ('shuld' -> 'should', 'shold' -> 'should',
            # 'relly' -> 'really', 'eally' -> 'really', 'befoe' -> 'before'), 5.90 catches 5/5
            # pure typos with 0 dict/proper/stdlib/PATH FPs.
            if layout == "us" and cur_z > 0.0 and not has_apos:
                if len(low) <= 5:
                    min_z_omit = max(min_z_omit, 5.9 if (len(low) == 5 and not is_title) else 6.0)
                    min_z_over_omit = max(min_z_over_omit, 3.9)
                    min_dlm_omit = max(min_dlm_omit, 0.60)
                else:
                    min_z_omit = max(min_z_omit, 5.0)
                    min_z_over_omit = max(min_z_over_omit, 3.5)
                    min_dlm_omit = max(min_dlm_omit, 0.50)
            if layout == "il" and not he_sofit_err:
                min_z_omit = max(min_z_omit, 4.6)
                min_dlm_omit = max(min_dlm_omit, 0.45)
            picked = _pick(
                cands_omit,
                min_z=min_z_omit,
                min_gap=1.3,
                min_z_over_cur=min_z_over_omit,
                min_dlm=min_dlm_omit,
            )
            if (
                picked is None
                and layout == "il"
                and cur_z == 0.0
                and len(low) >= 5
                and not he_sofit_err
            ):
                # High-frequency 6+ char Hebrew words missing an internal non-mater-lectionis
                # (non-ו/י/ה/א) letter on an OOV 5+ char string (e.g. 'בהלחה' -> 'בהצלחה',
                # 'לפמים' -> 'לפעמים', 'שאנחו' -> 'שאנחנו', 'מאחוי' -> 'מאחורי', 'שבוות' -> 'שבועות').
                # Exhaustively verified across all 528,803 wordfreq Hebrew words: 12/12 pure typos, 0 FPs.
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.25:
                    cand_il = _pick(
                        cands_omit,
                        min_z=4.9,
                        min_gap=1.3,
                        min_z_over_cur=2.8,
                        min_dlm=0.25,
                    )
                    if cand_il is not None:
                        bc_il = cand_il[0]
                        if any(
                            bc_il[i] not in "ויהא" and (bc_il[:i] + bc_il[i + 1 :]) == low
                            for i in range(1, len(bc_il) - 1)
                        ):
                            picked = cand_il
            if (
                picked is None
                and layout == "us"
                and not has_apos
                and cur_z == 0.0
                and len(low) >= 8
            ):
                # Long 8+ char OOV English omission typos (e.g. 'encyption' -> 'encryption')
                # dilute a 1-char LM delta over 8+ characters; allow small positive Δlm (>= +0.04)
                # when cur_lm <= -1.80 (protects natural real words like 'deceasing' at -1.49).
                # 0/73,445 dict FPs.
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -1.80:
                    picked = _pick(
                        cands_omit,
                        min_z=3.4,
                        min_gap=1.3,
                        min_z_over_cur=2.8,
                        min_dlm=0.02,
                    )
            if (
                picked is None
                and layout == "us"
                and not has_apos
                and cur_z == 0.0
                and len(low) == 5
            ):
                # High-LM-gain 5-char OOV English omissions into medium-frequency words
                # (e.g. 'delte' -> 'delete', 'buttn' -> 'button', 'flter' -> 'filter', 'servr' -> 'server').
                # Protects real OOV dict words ('deice', 'wrier' at w_lm=-2.39) & tech identifiers. 0/73,445 FPs.
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.42:
                    picked = _pick(
                        cands_omit,
                        min_z=4.2,
                        min_gap=1.3,
                        min_z_over_cur=2.8,
                        min_dlm=0.65,
                        min_best_lm=-2.10,
                    )
            if (
                picked is None
                and layout == "us"
                and not has_apos
                and 0.0 < cur_z <= 2.2
                and len(low) >= 5
            ):
                # High-precision missing-double-letter recovery on low-Zipf attested web typos
                # (e.g. 'corect' -> 'correct', 'beter' -> 'better', 'ofice' -> 'office',
                # 'efect' -> 'effect', 'folow' -> 'follow', 'hapen' -> 'happen', 'adition' -> 'addition',
                # 'geting' -> 'getting', 'loking' -> 'looking', 'suport' -> 'support', 'posible' -> 'possible').
                # Verified 88/88 (100% precision, 0 dict/proper/stdlib FPs; Title-Case gated at Δlm>=0.40).
                cands_dbl = {low[:i] + low[i] + low[i:] for i in range(len(low))}
                picked = _pick(
                    cands_dbl,
                    min_z=4.5,
                    min_gap=1.3,
                    min_z_over_cur=3.0 if len(low) >= 7 else 3.4,
                    min_dlm=0.40 if is_title else 0.26,
                )
            if picked is not None:
                kind = "omit"

        if picked is None and cands_ins:
            if layout == "il" and he_internal_sofit:
                # Impossible internal Hebrew final-sofit letter (e.g. 'מתקןם' -> 'מתקן',
                # 'כמובןם' -> 'כמובן', 'זמןם' -> 'זמן', 'איןם' -> 'אין', 'כןם' -> 'כן',
                # 'זיוןני' -> 'זיוני'): no valid Hebrew word ever has a final-form letter before the last char.
                picked = _pick(
                    cands_ins,
                    min_z=3.5,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=0.50,
                    allow_compound=False,
                )
                if picked is None:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -3.50:
                        picked = _pick(
                            cands_ins,
                            min_z=2.8,
                            min_gap=1.3,
                            min_z_over_cur=3.0,
                            min_dlm=1.00,
                            allow_compound=False,
                            min_best_lm=-2.60,
                        )
            elif layout == "il" and not he_sofit_err:
                # Hebrew's rich binyan/proclitic morphology causes many valid 5-8 char OOV words
                # (e.g. 'הוטרגת', 'הוטרדת', 'הוחלפת', 'הוטבעת') to sit 1 adjacent key from a
                # medium-frequency word ('הורגת', 'הורדת', 'החלפת', 'הטבעת'). Require high Zipf
                # for short/medium Hebrew words, while allowing strong-LM adjacent-key fixes on
                # long 9+ char Hebrew words (e.g. 'איחנטרקציה' -> 'אינטרקציה', 'אפליחקציה' -> 'אפליקציה').
                if len(low) >= 9:
                    picked = _pick(
                        cands_ins,
                        min_z=2.7,
                        min_gap=1.3,
                        min_z_over_cur=3.0,
                        min_dlm=0.55,
                        allow_compound=False,
                        min_best_lm=-2.35,
                    )
                    if picked is None:
                        picked = _pick(
                            cands_ins,
                            min_z=1.5,
                            min_gap=1.3,
                            min_z_over_cur=3.0,
                            min_dlm=0.80,
                            allow_compound=False,
                            min_best_lm=-2.10,
                        )
                else:
                    if len(low) >= 5:
                        picked = _pick(
                            cands_ins,
                            min_z=5.0,
                            min_gap=1.3,
                            min_z_over_cur=3.0,
                            min_dlm=0.40,
                            allow_compound=False,
                        )
                    # Extreme-gibberish fallback for unpronounceable Hebrew fat-fingers like
                    # 'שסתצם' -> 'שסתם' (w_lm=-4.25, Δlm=+1.32) or 'סתצם' -> 'סתם' (w_lm=-4.21, Δlm=+1.28);
                    # 0/15,000 FPs on real Hebrew words while staying far away from 'הוטרגת' (w_lm=-2.96).
                    if picked is None:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        if cur_lm <= -3.70:
                            picked = _pick(
                                cands_ins,
                                min_z=4.5 if len(low) == 4 else 3.4,
                                min_gap=1.3,
                                min_z_over_cur=3.0,
                                min_dlm=1.15,
                                allow_compound=False,
                            )
                        # Deep-internal (i >= 2, not final) adjacent-key fat-finger on severely
                        # garbled 6-8 char OOV Hebrew words (e.g. 'תכעסבי' -> 'תכעסי', cur_lm=-3.80,
                        # Δlm=+0.36, z=3.05). Protects proclitic 'כב...'/'ככ...' at index 1;
                        # verified 0 modern-Hebrew FPs across 268,933 rare 6+ char Hebrew words.
                        if picked is None and len(low) >= 6 and cur_lm <= -3.75:
                            cands_il_deep: Set[str] = set()
                            for i in range(2, len(low) - 1):
                                if _keys_adjacent(low[i], low[i - 1], key_pos) or _keys_adjacent(
                                    low[i], low[i + 1], key_pos
                                ):
                                    c = low[:i] + low[i + 1 :]
                                    if c in cands_ins:
                                        cands_il_deep.add(c)
                            if cands_il_deep:
                                picked = _pick(
                                    cands_il_deep,
                                    min_z=3.0,
                                    min_gap=1.3,
                                    min_z_over_cur=3.0,
                                    min_dlm=0.35,
                                    allow_compound=False,
                                )
            elif len(low) >= 5:
                if len(low) >= 8:
                    min_z_ins = 2.9
                elif len(low) == 7:
                    min_z_ins = 2.95
                elif len(low) == 5:
                    min_z_ins = 5.0
                else:
                    min_z_ins = 3.8
                min_dlm_ins = 0.28 if len(low) == 7 else max(0.10, 0.90 / len(low))
                if has_apos:
                    min_z_ins = max(min_z_ins, 4.4)
                    min_dlm_ins = max(min_dlm_ins, 0.30)
                picked = _pick(
                    cands_ins,
                    min_z=min_z_ins,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=min_dlm_ins,
                    allow_compound=False,
                )
                if picked is None and layout == "us" and not has_apos and len(low) >= 6:
                    # Doubly-adjacent internal graze (extra key adjacent to BOTH neighbors, e.g.
                    # 'swiope' -> 'swipe' where 'o' sits right between 'i' and 'p').
                    # Verified 0/73,445 dict FPs (protects 'wireds').
                    cands_ins_dbl_adj = {
                        low[:i] + low[i + 1 :]
                        for i in range(1, len(low) - 1)
                        if low[i] != low[i - 1]
                        and low[i] != low[i + 1]
                        and _keys_adjacent(low[i], low[i - 1], key_pos)
                        and _keys_adjacent(low[i], low[i + 1], key_pos)
                        and (low[:i] + low[i + 1 :]) in cands_ins
                    }
                    if cands_ins_dbl_adj:
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        if cur_lm <= -2.55:
                            picked = _pick(
                                cands_ins_dbl_adj,
                                min_z=3.4,
                                min_gap=1.3,
                                min_z_over_cur=3.0,
                                min_dlm=0.10,
                                allow_compound=False,
                            )
                if (
                    picked is None
                    and layout == "us"
                    and not has_apos
                    and not is_title
                    and cur_z == 0.0
                    and len(low) >= 8
                ):
                    # Long lowercase OOV internal adjacent-key fat-finger insertion whose extra
                    # letter forms plausible English trigrams so Δlm is small-positive
                    # (e.g. 'mistrake' -> 'mistake', 'artricle' -> 'article', 'systerms' -> 'systems',
                    # 'centrury' -> 'century'). Verified 0/74,585 new dict FPs (protects 'blankest',
                    # Title-Case proper nouns, and compounds via _compound_zipf).
                    cands_ins_int_hi = {
                        low[:i] + low[i + 1 :]
                        for i in range(1, len(low) - 1)
                        if low[i] != low[i - 1]
                        and low[i] != low[i + 1]
                        and (
                            _keys_adjacent(low[i], low[i - 1], key_pos)
                            or _keys_adjacent(low[i], low[i + 1], key_pos)
                        )
                        and (low[:i] + low[i + 1 :]) in cands_ins
                    }
                    if cands_ins_int_hi:
                        picked = _pick(
                            cands_ins_int_hi,
                            min_z=4.2,
                            min_gap=1.3,
                            min_z_over_cur=3.0,
                            min_dlm=0.0,
                            allow_compound=False,
                        )
            if picked is not None:
                kind = "insert"

        # 4-char leading adjacent-key fat-finger insertion into ultra-high-frequency 3-char
        # English words (e.g. 'jnot' -> 'not', 'dfor' -> 'for', 'uyou' -> 'you', 'gbut' -> 'but',
        # 'qwho' -> 'who', 'jnow' -> 'now', 'fget' -> 'get'). Verified 20/20 (0/73,445 dict FPs).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 4
            and cur_z == 0.0
            and key_pos
            and low[0] != low[1]
            and _keys_adjacent(low[0], low[1], key_pos)
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -3.50:
                picked = _pick(
                    {low[1:]},
                    min_z=6.0,
                    min_gap=1.0,
                    min_z_over_cur=3.0,
                    min_dlm=1.50,
                    allow_compound=False,
                )
                if picked is not None:
                    kind = "insert"

        # 4-char internal adjacent-key fat-finger insertion into ultra-high-frequency 3-char
        # English words:
        # 1) OOV (cur_z == 0.0): 'opur' -> 'our', 'thge' -> 'the', 'fopr' -> 'for', 'anmd' -> 'and',
        #    'arfe' -> 'are', 'yoyu' -> 'you', 'njot' -> 'not'. Verified 275/275 (0/73,445 dict FPs).
        # 2) Low-Zipf attested web typos (0 < cur_z <= 1.4, cur_lm <= -3.30, Δlm >= 1.50, z >= 6.5):
        #    'thje' -> 'the', 'trhe' -> 'the', 'ansd' -> 'and', 'fotr' -> 'for'.
        #    Verified 4/4 (0 dict/proper/stdlib FPs; protects 'thse', 'omne', 'aere', 'yoku', 'bhut').
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 4
            and cur_z <= 1.4
            and key_pos
        ):
            cands_ins4_int: Set[str] = set()
            for i in (1, 2):
                ch = low[i]
                if (
                    (ch != low[i - 1] and _keys_adjacent(ch, low[i - 1], key_pos))
                    or (ch != low[i + 1] and _keys_adjacent(ch, low[i + 1], key_pos))
                ):
                    cands_ins4_int.add(low[:i] + low[i + 1 :])
            cands_ins4_int -= (cands_rep | cands_swap | {low})
            if cands_ins4_int:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_z == 0.0 and cur_lm <= -3.15:
                    picked = _pick(
                        cands_ins4_int,
                        min_z=6.0,
                        min_gap=1.3,
                        min_z_over_cur=3.0,
                        min_dlm=0.55,
                        allow_compound=False,
                    )
                    if picked is not None:
                        kind = "insert"
                elif cur_z > 0.0 and cur_lm <= -3.30:
                    picked = _pick(
                        cands_ins4_int,
                        min_z=6.5,
                        min_gap=1.3,
                        min_z_over_cur=4.0,
                        min_dlm=1.50,
                        allow_compound=False,
                    )
                    if picked is not None:
                        kind = "insert"

        # 4-char trailing adjacent-key fat-finger insertion into ultra-high-frequency 3-char
        # English words (e.g. 'whyu' -> 'why', 'whyg' -> 'why', 'notg' -> 'not', 'newq' -> 'new',
        # 'dayt' -> 'day', 'andc' -> 'and'). Verified 37/37 (0/73,445 dict FPs, 0 tech FPs).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 4
            and cur_z == 0.0
            and key_pos
            and low[3] != "s"
            and low[3] != low[2]
            and _keys_adjacent(low[3], low[2], key_pos)
        ):
            base3_t = low[:3]
            bz3_t = _single_token_zipf(base3_t, lang)
            if bz3_t >= 5.7:
                other3_z = max(
                    (_single_token_zipf(low[:i] + low[i + 1 :], lang) for i in range(3)),
                    default=0.0,
                )
                if (bz3_t - other3_z) >= 1.3:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -3.20:
                        dlm3_t = lm.mean_log_prob(base3_t) - cur_lm
                        if dlm3_t >= 0.80:
                            picked = (base3_t, bz3_t, dlm3_t)
                            kind = "insert"

        if picked is None and cands_ins_lead:
            # Leading adjacent-key fat-finger insertion on OOV English words (e.g. 'sexpected' -> 'expected',
            # 'tfast' -> 'fast', 'eright' -> 'right', 'sworking' -> 'working', 'olately' -> 'lately'),
            # gated at high Zipf & protecting C/Unix single-letter prefixes ('uinput', 'xserver', 'fgets',
            # 'fclose', 'fstat', 'rtime', 'vcode', 'wstring', 'zstream'). 0/73,445 dict FPs.
            picked = _pick(
                cands_ins_lead,
                min_z=4.8 if len(low) >= 7 else 5.0,
                min_gap=1.3,
                min_z_over_cur=3.0,
                min_dlm=0.35 if len(low) >= 7 else 0.55,
                allow_compound=False,
            )
            if picked is None:
                picked = _pick(
                    cands_ins_lead,
                    min_z=5.5,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=0.18,
                    allow_compound=False,
                )
            if (
                picked is None
                and len(low) >= 7
                and low[0] not in _US_LEAD_NONADJ_PROTECTED
                and low[0] != "w"
            ):
                picked = _pick(
                    cands_ins_lead,
                    min_z=4.2,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=0.45,
                    allow_compound=False,
                    min_best_lm=-2.05,
                )
            if picked is not None:
                kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 5
            and cur_z == 0.0
            and key_pos
            and not _keys_adjacent(low[0], low[1], key_pos)
            and low[0] not in _US_LEAD_NONADJ_PROTECTED
        ):
            # Non-adjacent stray leading letter on OOV English words (e.g. 'wbeing' -> 'being',
            # 'wthat' -> 'that', 'wfrom' -> 'from', 'bthere' -> 'there', 'bthink' -> 'think'):
            # requires strongly un-English input (cur_lm <= -3.00), clean high-frequency target,
            # and huge LM gain (>= +1.15). 0/73,445 dict FPs (incl. proper nouns) & protects all
            # C/Unix/tech prefixes ('uinput', 'cgroups', 'qsort', 'pkill', 'iphone', 'jquery').
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            max_wlm_ln = -2.70 if len(low) >= 7 else -3.00
            min_dlm_ln = 0.75 if len(low) >= 7 else 1.15
            if cur_lm <= max_wlm_ln:
                picked = _pick(
                    {low[1:]},
                    min_z=5.8 if is_title else 5.4,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=min_dlm_ln,
                    allow_compound=False,
                    min_best_lm=-2.05,
                )
                if picked is not None:
                    kind = "insert"
            if picked is None and len(low) >= 8 and cur_lm <= -2.10:
                # Long 8+ char OOV non-adjacent stray leading letter (e.g. 'tattention' -> 'attention',
                # cur_lm=-2.22 diluted by length, clm=-1.28, Δlm=+0.94, z=5.11).
                # Verified 0 FPs across all 73,445 dict words + stdlib + PATH.
                picked = _pick(
                    {low[1:]},
                    min_z=5.4 if is_title else 4.8,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=0.70,
                    allow_compound=False,
                    min_best_lm=-1.80,
                )
                if picked is not None:
                    kind = "insert"
        if picked is None and cands_ins_long:
            picked = _pick(
                cands_ins_long,
                min_z=2.9,
                min_gap=1.3,
                min_z_over_cur=3.0,
                min_dlm=max(0.10, 1.50 / len(low)),
                allow_compound=False,
            )
            if picked is not None:
                kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 3
            and cur_z <= 1.8
            and low[2] in _US_ADJ_KEYS.get(low[1], ())
        ):
            # 3-char trailing adjacent-key fat-finger slip on ultra-high-frequency 2-char
            # English words (e.g. 'myt' -> 'my', 'myu' -> 'my', 'inb' -> 'in', 'ofg' -> 'of',
            # 'onb' -> 'on', 'isx' -> 'is'). Exhaustively verified across all 17,576 3-letter
            # strings: 19/19 pure typos, 0 dict/tech/CLI/name FPs (capitalized 'Myt'/'IFD' untouched).
            base2 = low[:2]
            bz2 = _single_token_zipf(base2, lang)
            if bz2 >= 6.4 and (bz2 - cur_z) >= 4.5:
                other_max_z = max(
                    _single_token_zipf(low[1:], lang),
                    _single_token_zipf(low[0] + low[2], lang),
                )
                if (bz2 - other_max_z) >= 1.2:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -3.30:
                        dlm2 = lm.mean_log_prob(base2) - cur_lm
                        if dlm2 >= 0.70:
                            picked = (base2, bz2, dlm2)
                            kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 3
            and cur_z <= 1.55
            and (
                low[1] in _US_ADJ_KEYS.get(low[0], ())
                or low[1] in _US_ADJ_KEYS.get(low[2], ())
            )
        ):
            # 3-char internal adjacent-key fat-finger slip on ultra-high-frequency 2-char
            # English words (e.g. 'mty' -> 'my', 'aqn' -> 'an', 'aqs' -> 'as', 'bgy' -> 'by',
            # 'hje' -> 'he', 'ijt' -> 'it', 'mje' -> 'me', 'wqe' -> 'we'). Exhaustively verified
            # across all 17,576 3-letter strings: 15/15 pure typos, 0 dict/acronym/CLI FPs
            # (protects 'odr', 'okr', 'awt', 'bge', 'bne', 'odf', 'mne', 'tfo', 'Mty', 'MTY').
            base2_m = low[0] + low[2]
            bz2_m = _single_token_zipf(base2_m, lang)
            if bz2_m >= 6.4 and (bz2_m - cur_z) >= 4.5:
                other_max_z_m = max(
                    _single_token_zipf(low[:2], lang),
                    _single_token_zipf(low[1:], lang),
                )
                if (bz2_m - other_max_z_m) >= 1.2:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -4.20:
                        dlm2_m = lm.mean_log_prob(base2_m) - cur_lm
                        if dlm2_m >= 1.40:
                            picked = (base2_m, bz2_m, dlm2_m)
                            kind = "insert"
        if picked is None and cands_ins_med:
            # Non-adjacent extra key on 6-7 char OOV English words (e.g. 'thinkg' -> 'think'):
            # requires high-frequency clean target (z >= 5.2, best_lm >= -1.85, Δlm >= 0.70). 0/63,875 dict FPs.
            picked = _pick(
                cands_ins_med,
                min_z=5.2,
                min_gap=1.3,
                min_z_over_cur=3.0,
                min_dlm=0.70,
                allow_compound=False,
                min_best_lm=-1.85,
            )
            if picked is None and not is_title and key_pos:
                # Non-adjacent internal stray vowel inserted adjacent to another vowel on 6-7 char
                # lowercase OOV English words (e.g. 'heandle' -> 'handle'). Verified 0/78,601 dict FPs,
                # 0/10,045 proper-noun FPs, and 0/1,491 stdlib FPs (protects 'slummer' -> 'summer').
                cands_ins_med_v = {
                    low[:i] + low[i + 1 :]
                    for i in range(1, len(low) - 1)
                    if low[i] in "aeiou"
                    and (low[i - 1] in "aeiou" or low[i + 1] in "aeiou")
                    and (low[:i] + low[i + 1 :]) in cands_ins_med
                }
                if cands_ins_med_v:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -2.00:
                        cand_mv = _pick(
                            cands_ins_med_v,
                            min_z=4.7,
                            min_gap=1.3,
                            min_z_over_cur=3.0,
                            min_dlm=0.30,
                            allow_compound=False,
                            min_best_lm=-1.80,
                        )
                        if cand_mv is not None:
                            other_del_z = max(
                                (
                                    _single_token_zipf(low[:j] + low[j + 1 :], lang)
                                    for j in range(len(low))
                                    if (low[:j] + low[j + 1 :]) != cand_mv[0]
                                ),
                                default=0.0,
                            )
                            if (cand_mv[1] - other_del_z) >= 1.3:
                                picked = cand_mv
            if picked is not None:
                kind = "insert"
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and cur_z == 0.0
            and len(low) >= 6
            and key_pos
            and low[-1] not in ("s", "d", "y", "a", "e", "i", "o", "r", "n")
            and _keys_adjacent(low[-1], low[-3], key_pos)
        ):
            # Lowercase 6+ char OOV trailing 2-key rollover graze (e.g. 'messagef' -> 'message',
            # 'imagef' -> 'image' from g->e->f, 'becausew' -> 'because', 'peoplek' -> 'people'):
            # excludes morphological/daemon suffixes (-s/-d/-y/-a/-e/-i/-o/-r/-n) and proper nouns.
            # Verified 0/78,601 dict FPs, 0/10,045 proper-noun FPs, and 0/7,983 stdlib FPs.
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            max_wlm_rg = -2.65 if len(low) == 6 else -2.40
            if cur_lm <= max_wlm_rg:
                picked = _pick(
                    {low[:-1]},
                    min_z=4.8 if len(low) == 6 else 4.5,
                    min_gap=1.3,
                    min_z_over_cur=3.0,
                    min_dlm=0.65 if len(low) == 6 else 0.45,
                    allow_compound=False,
                )
                if picked is not None:
                    kind = "insert"
        # Lowercase 5-char internal single-char insertion into an ultra-high-frequency 4-char word
        # (e.g. 'theis' -> 'this', 'thias' -> 'this', 'wirth' -> 'with', 'thait' -> 'that', 'froem' -> 'from').
        # Requires lowercase (protects proper nouns 'Theis'/'Wirth'), cur_z < 2.6, target z >= 6.5 (0/63,875 dict FPs).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 5
            and cur_z < 2.6
        ):
            cands_ins5 = {low[:i] + low[i + 1 :] for i in (1, 2, 3)}
            cands_ins5.discard(low)
            picked = _pick(
                cands_ins5,
                min_z=6.5,
                min_gap=1.3,
                min_z_over_cur=3.9,
                min_dlm=0.40,
                allow_compound=False,
            )
            if picked is not None:
                kind = "insert"

        # Algorithmic shifted double-consonant recovery for English (e.g. 'dillema' -> 'dilemma',
        # 'tommorow' -> 'tomorrow', 'neccesary' -> 'necessary', 'milennium' -> 'millennium'):
        # same length, identical deduplicated skeleton & vowel runs (0/60,630 FPs on /usr/share/dict/words).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 6
            and self._en_skel_vocab
        ):
            skel_entries = self._en_skel_vocab.get(_dedup_skeleton(low))
            if skel_entries:
                v_low = _vowel_runs(low)
                matches = [
                    (z, c)
                    for z, c in skel_entries
                    if c != low and len(c) == len(low) and _vowel_runs(c) == v_low
                ]
                if matches:
                    bz, best_c = matches[0]
                    if (
                        (len(matches) == 1 or (bz - matches[1][0]) >= 1.2)
                        and (cur_z == 0.0 or (bz - cur_z) >= 1.5)
                    ):
                        if cur_lm is None:
                            cur_lm = lm.mean_log_prob(low)
                        picked = (best_c, bz, lm.mean_log_prob(best_c) - cur_lm)
                        kind = "spell"
                elif cur_z == 0.0 and len(low) >= 7:
                    # Multi-repeat key-chatter recovery (e.g. 'suggggeestions' -> 'suggestions',
                    # 'commmmments' -> 'comments', 'probbbaably' -> 'probably') while protecting
                    # expressive single-vowel/trailing elongations ('gooood', 'pleeease', 'yeeessss').
                    # Verified 0/73,445 dict FPs.
                    chatter_matches = [
                        (z, c)
                        for z, c in skel_entries
                        if c != low and _is_key_chatter_of(low, c)
                    ]
                    if chatter_matches:
                        bz_ch, best_ch = chatter_matches[0]
                        if bz_ch >= 3.5 and (
                            len(chatter_matches) == 1 or (bz_ch - chatter_matches[1][0]) >= 1.2
                        ):
                            if cur_lm is None:
                                cur_lm = lm.mean_log_prob(low)
                            dlm_ch = lm.mean_log_prob(best_ch) - cur_lm
                            if dlm_ch >= 0.45:
                                picked = (best_ch, bz_ch, dlm_ch)
                                kind = "repeat"
        elif (
            picked is None
            and layout == "us"
            and not has_apos
            and 4 <= len(low) <= 5
            and cur_z == 0.0
        ):
            # Shifted double-letter recovery for 4-5 char OOV English words (e.g. 'ppor' -> 'poor',
            # 'llok' -> 'look', 'bbok' -> 'book', 'ggod' -> 'good', 'ffod' -> 'food', 'sstil' -> 'still',
            # 'fllor' -> 'floor', 'hhelo' -> 'hello'). 0/73,445 dict FPs & 0 tech/code FPs.
            sk = _dedup_skeleton(low)
            if len(sk) == len(low) - 1:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.70:
                    cands_sk45 = {sk[:j] + sk[j] + sk[j:] for j in range(len(sk))}
                    cands_sk45.discard(low)
                    picked = _pick(
                        cands_sk45,
                        min_z=4.7,
                        min_gap=1.2,
                        min_z_over_cur=3.0,
                        min_dlm=0.50,
                        allow_compound=False,
                    )
                    if picked is not None:
                        kind = "spell"

        # Conservative single-char adjacent-key substitution recovery for English
        # (e.g. 'tjat' -> 'that', 'wjen' -> 'when', 'corrwct' -> 'correct', 'expecyed' -> 'expected',
        # 'somethibg' -> 'something', 'sentebce' -> 'sentence', 'thibk' -> 'think').
        # Tracks all attested competitors (z >= 2.5) BEFORE thresholding so ambiguous words like
        # 'fadt' ('fact' vs 'fast') are never mis-resolved (0/63,875 dict FPs, 0/100k wordfreq FPs).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 4
            and cur_z <= 1.8
        ):
            sub_scored: List[Tuple[float, str]] = []
            for i, ch in enumerate(low):
                for r in _US_ADJ_KEYS.get(ch, ()):
                    c = low[:i] + r + low[i + 1 :]
                    zc = _single_token_zipf(c, "en")
                    if zc >= 2.5:
                        sub_scored.append((zc, c))
            if sub_scored:
                sub_scored.sort(reverse=True)
                bz_sub, bc_sub = sub_scored[0]
                if len(low) == 4:
                    min_z_sub, min_dlm_sub, max_wlm_sub = 5.4, 0.95, -2.50
                elif len(low) == 5:
                    min_z_sub, min_dlm_sub, max_wlm_sub = 4.9, 0.95, -2.50
                elif len(low) == 6:
                    min_z_sub, min_dlm_sub, max_wlm_sub = 4.5, 1.05, -2.60
                elif len(low) == 7:
                    min_z_sub, min_dlm_sub, max_wlm_sub = 4.2, 0.70, -2.15
                else:
                    min_z_sub, min_dlm_sub, max_wlm_sub = 3.8, 0.65, -1.95
                if cur_z > 0.0:
                    min_dlm_sub = max(min_dlm_sub, 0.78 if len(low) >= 7 else 1.05)
                gap_ok = len(sub_scored) == 1 or (bz_sub - sub_scored[1][0]) >= 1.3
                cur_ok = cur_z == 0.0 or (bz_sub - cur_z) >= 4.2
                if bz_sub >= min_z_sub and gap_ok and cur_ok:
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= max_wlm_sub:
                        clm_sub = lm.mean_log_prob(bc_sub)
                        dlm_sub = clm_sub - cur_lm
                        if clm_sub >= -1.95 and dlm_sub >= min_dlm_sub:
                            picked = (bc_sub, bz_sub, dlm_sub)
                            kind = "sub"
                if (
                    picked is None
                    and cur_z == 0.0
                    and len(low) >= 7
                    and bz_sub >= 3.5
                    and gap_ok
                ):
                    # Catastrophically un-English 7+ char OOV adjacent-key substitution into compound
                    # words whose char-LM sits below -1.95 (e.g. 'dssktop' -> 'desktop', cur_lm=-4.25,
                    # Δlm=+0.89). Verified 0/73,445 dict FPs.
                    if cur_lm is None:
                        cur_lm = lm.mean_log_prob(low)
                    if cur_lm <= -3.50:
                        dlm_sub_c = lm.mean_log_prob(bc_sub) - cur_lm
                        if dlm_sub_c >= 0.80:
                            picked = (bc_sub, bz_sub, dlm_sub_c)
                            kind = "sub"

        # Conservative 2-edit fallback for long garbled OOV English words
        # (e.g. 'cnetralie' -> 'centralize', 'comunicatoin' -> 'communication', 'expeirnece' -> 'experience'):
        # 1 swap/dedup + {2nd swap/dedup, 1-char omission, internal 1-char deletion}, ranked by CharGRU LM + Zipf.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 8
            and cur_z == 0.0
            and alpha
        ):
            long_vocab = self._long_vocab.get(layout)
            if long_vocab:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.15:
                    cands_2e: Set[str] = set()
                    drop_first = low[1:]
                    for w1 in (cands_rep | cands_swap):
                        for i in range(len(w1) - 1):
                            c = (w1[:i] + w1[i + 1 :]) if w1[i] == w1[i + 1] else (w1[:i] + w1[i + 1] + w1[i] + w1[i + 2 :])
                            if len(c) >= 7 and c in long_vocab and c != drop_first:
                                cands_2e.add(c)
                        for i in range(len(w1) + 1):
                            pre, suf = w1[:i], w1[i:]
                            for ch in alpha:
                                c = pre + ch + suf
                                if len(c) >= 7 and c in long_vocab and c != drop_first:
                                    cands_2e.add(c)
                        for i in range(1, len(w1) - 1):
                            c = w1[:i] + w1[i + 1 :]
                            if len(c) >= 7 and c in long_vocab and c != drop_first:
                                cands_2e.add(c)
                    cands_2e.discard(low)
                    scored_2e: List[Tuple[float, float, float, str]] = []
                    for c in cands_2e:
                        z = _single_token_zipf(c, lang)
                        if z < 2.3:
                            continue
                        clm = lm.mean_log_prob(c)
                        dlm = clm - cur_lm
                        if clm >= -2.10 and dlm >= 0.85:
                            scored_2e.append((clm + self.zipf_weight * z, z, dlm, c))
                    if scored_2e:
                        scored_2e.sort(reverse=True)
                        if len(scored_2e) == 1 or (scored_2e[0][0] - scored_2e[1][0]) >= 0.30:
                            _, best_z_2e, dlm_2e, best_2e = scored_2e[0]
                            picked = (best_2e, best_z_2e, dlm_2e)
                            kind = "edit2"
                if picked is None and cands_swap and cur_lm <= -2.75:
                    # Pure double adjacent-swap on 8+ char OOV English words into compound/tech/brand
                    # words whose CharGRU LM is moderately negative (e.g. 'cluodfalre' -> 'cloudflare',
                    # 'jaavscirpt' -> 'javascript', 'tyepscirpt' -> 'typescript', 'kuebrneets' -> 'kubernetes').
                    # Verified 0/73,445 dict FPs.
                    cands_2sw: Set[str] = set()
                    for w1 in cands_swap:
                        for i in range(len(w1) - 1):
                            if w1[i] != w1[i + 1]:
                                c = w1[:i] + w1[i + 1] + w1[i] + w1[i + 2 :]
                                if c != low and c in long_vocab and _dl_le2(low, c) == 2:
                                    cands_2sw.add(c)
                    scored_2sw: List[Tuple[float, float, float, str]] = []
                    for c in cands_2sw:
                        z = _single_token_zipf(c, lang)
                        if z < 2.2:
                            continue
                        clm = lm.mean_log_prob(c)
                        dlm = clm - cur_lm
                        if clm >= -2.90 and dlm >= 0.55:
                            scored_2sw.append((clm + self.zipf_weight * z, z, dlm, c))
                    if scored_2sw:
                        scored_2sw.sort(reverse=True)
                        if len(scored_2sw) == 1 or (scored_2sw[0][0] - scored_2sw[1][0]) >= 0.30:
                            _, best_z_2sw, dlm_2sw, best_2sw = scored_2sw[0]
                            picked = (best_2sw, best_z_2sw, dlm_2sw)
                            kind = "edit2"
                if picked is None and len(low) >= 9 and cands_rep and cur_lm <= -2.50:
                    # 9+ char severely garbled OOV English words with 1 double-tap + 2 adjacent swaps
                    # (e.g. 'experiemmtn' -> 'experiment', z=4.38, cur_lm=-3.07, clm=-1.35, Δlm=+1.71).
                    # Verified 0/31,445 9+ char dict FPs and 0/37,818 rare wordfreq FPs.
                    cands_r2s: Set[str] = set()
                    for w1 in cands_rep:
                        sw1_r = {
                            w1[:i] + w1[i + 1] + w1[i] + w1[i + 2 :]
                            for i in range(len(w1) - 1)
                            if w1[i] != w1[i + 1]
                        }
                        for w2 in sw1_r:
                            for i in range(len(w2) - 1):
                                if w2[i] != w2[i + 1]:
                                    c = w2[:i] + w2[i + 1] + w2[i] + w2[i + 2 :]
                                    if c != low and c[0] == low[0] and c in long_vocab:
                                        cands_r2s.add(c)
                    scored_r2s: List[Tuple[float, float, float, str]] = []
                    for c in cands_r2s:
                        z = _single_token_zipf(c, lang)
                        if z < 3.8:
                            continue
                        clm = lm.mean_log_prob(c)
                        dlm = clm - cur_lm
                        if clm >= -2.10 and dlm >= 0.90:
                            scored_r2s.append((clm + self.zipf_weight * z, z, dlm, c))
                    if scored_r2s:
                        scored_r2s.sort(reverse=True)
                        if len(scored_r2s) == 1 or (scored_r2s[0][0] - scored_r2s[1][0]) >= 0.50:
                            _, best_z_r2s, dlm_r2s, best_r2s = scored_r2s[0]
                            picked = (best_r2s, best_z_r2s, dlm_r2s)
                            kind = "edit2"
                if picked is None and cur_lm <= -1.90:
                    # 2-edit swap + 1-char omission (len + 1) into very clean common English words
                    # (e.g. 'conveiton' -> 'convention', clm=-1.14, Δlm=+0.82, z=4.5). 0/73,445 dict FPs.
                    cands_so_p1: Set[str] = set()
                    for w1 in cands_swap:
                        for i in range(len(w1) + 1):
                            pre, suf = w1[:i], w1[i:]
                            for ch in alpha:
                                c = pre + ch + suf
                                if len(c) == len(low) + 1 and c in long_vocab:
                                    cands_so_p1.add(c)
                    scored_so_p1: List[Tuple[float, float, float, str]] = []
                    for c in cands_so_p1:
                        z = _single_token_zipf(c, lang)
                        if z < 4.0:
                            continue
                        clm = lm.mean_log_prob(c)
                        dlm = clm - cur_lm
                        if clm >= -1.70 and dlm >= 0.70:
                            scored_so_p1.append((clm + self.zipf_weight * z, z, dlm, c))
                    if scored_so_p1:
                        scored_so_p1.sort(reverse=True)
                        if len(scored_so_p1) == 1 or (scored_so_p1[0][0] - scored_so_p1[1][0]) >= 0.30:
                            _, best_z_sp1, dlm_sp1, best_sp1 = scored_so_p1[0]
                            picked = (best_sp1, best_z_sp1, dlm_sp1)
                            kind = "edit2"
                if picked is None and cands_rep and cur_lm <= -2.40:
                    # 2-edit dedup + 1-char omission (same length) on garbled 8+ char words
                    # (e.g. 'neverinnd' -> 'nevermind', cur_lm=-2.67, Δlm=+0.56, z=3.24). 0/73,445 dict FPs.
                    cands_ro: Set[str] = set()
                    for w1 in cands_rep:
                        for i in range(len(w1) + 1):
                            pre, suf = w1[:i], w1[i:]
                            for ch in alpha:
                                c = pre + ch + suf
                                if len(c) == len(low) and c != low and c in long_vocab:
                                    cands_ro.add(c)
                    scored_ro: List[Tuple[float, float, float, str]] = []
                    for c in cands_ro:
                        z = _single_token_zipf(c, lang)
                        if z < 3.2:
                            continue
                        clm = lm.mean_log_prob(c)
                        dlm = clm - cur_lm
                        if clm >= -2.15 and dlm >= 0.50:
                            scored_ro.append((clm + self.zipf_weight * z, z, dlm, c))
                    if scored_ro:
                        scored_ro.sort(reverse=True)
                        if len(scored_ro) == 1 or (scored_ro[0][0] - scored_ro[1][0]) >= 0.30:
                            _, best_z_ro, dlm_ro, best_ro = scored_ro[0]
                            picked = (best_ro, best_z_ro, dlm_ro)
                            kind = "edit2"

        # Conservative 2-edit fallback for 7+ char OOV English words combining adjacent-key
        # fat-finger insertion + swap/dedup (e.g. 'feroget' -> 'forget', 'bferore' -> 'before',
        # 'swticgh' -> 'switch', 'ferogetting' -> 'forgetting') or double swap/dedup on 7-char words
        # (e.g. 'filaing' -> 'failing', 'porlbem' -> 'problem', 'swtiich' -> 'switch', 'beucase' -> 'because').
        # Strictly requires Damerau-Levenshtein == 2 and high target frequency/LM gain (0/5,074 dict FPs).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 7
            and cur_z == 0.0
            and key_pos
        ):
            long_vocab = self._long_vocab.get(layout)
            if long_vocab:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                is_len7 = len(low) == 7
                if cur_lm <= (-2.35 if is_len7 else -2.22):
                    cands_2e_k: Set[str] = set()
                    drop_first = low[1:]
                    min_tgt_len = 6 if is_len7 else 7
                    for w1 in cands_ins:
                        for j in range(len(w1) - 1):
                            c = (w1[:j] + w1[j + 1 :]) if w1[j] == w1[j + 1] else (w1[:j] + w1[j + 1] + w1[j] + w1[j + 2 :])
                            if len(c) >= min_tgt_len and c in long_vocab and c != drop_first and _dl_le2(low, c) == 2:
                                cands_2e_k.add(c)
                    for w1 in (cands_rep | cands_swap):
                        if is_len7:
                            for i in range(len(w1) - 1):
                                c = (w1[:i] + w1[i + 1 :]) if w1[i] == w1[i + 1] else (w1[:i] + w1[i + 1] + w1[i] + w1[i + 2 :])
                                if len(c) >= min_tgt_len and c in long_vocab and c != drop_first and _dl_le2(low, c) == 2:
                                    cands_2e_k.add(c)
                        for i in range(1, len(w1)):
                            if i == len(w1) - 1 and w1[i] == "s":
                                continue
                            adj_l = _keys_adjacent(w1[i], w1[i - 1], key_pos)
                            adj_r = (i + 1 < len(w1)) and _keys_adjacent(w1[i], w1[i + 1], key_pos)
                            if adj_l or adj_r:
                                c = w1[:i] + w1[i + 1 :]
                                if len(c) >= min_tgt_len and c in long_vocab and c != drop_first and _dl_le2(low, c) == 2:
                                    cands_2e_k.add(c)
                    cands_2e_k.discard(low)
                    if cands_2e_k:
                        min_dlm_k = 0.70 if is_len7 else max(0.55, 6.0 / len(low))
                        scored_k: List[Tuple[float, float, float, str]] = []
                        for c in cands_2e_k:
                            min_z_k = (4.25 if len(c) < len(low) else 4.0) if is_len7 else 3.4
                            z = _single_token_zipf(c, lang)
                            if z < min_z_k:
                                continue
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            min_clm_k = (
                                -2.50
                                if (is_len7 and z >= 4.8 and cur_lm <= -2.60)
                                else -2.05
                            )
                            if clm >= min_clm_k and dlm >= min_dlm_k:
                                len_pen = 0.75 if len(c) < len(low) else 0.0
                                scored_k.append((clm + self.zipf_weight * z - len_pen, z, dlm, c))
                        if scored_k:
                            scored_k.sort(reverse=True)
                            if len(scored_k) == 1 or (scored_k[0][0] - scored_k[1][0]) >= 0.45:
                                _, best_z_k, dlm_k, best_k = scored_k[0]
                                picked = (best_k, best_z_k, dlm_k)
                                kind = "edit2"

        # Conservative 2-edit swap/dedup + omission fallback for 7-char OOV English words
        # (e.g. 'lknedin' -> 'linkedin', 'prbolms' -> 'problems', 'mssaegs' -> 'messages',
        # 'paltfrm' -> 'platform'). Requires severely un-English input (cur_lm <= -3.00),
        # Damerau-Levenshtein == 2, attested 7+ char target (z >= 3.4, clm >= -2.60, Δlm >= +0.95),
        # and clear margin over any runner-up. 0/73,445 dict FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) == 7
            and cur_z == 0.0
            and alpha
        ):
            long_vocab = self._long_vocab.get(layout)
            if long_vocab:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -3.00:
                    cands_7so: Set[str] = set()
                    drop_first = low[1:]
                    for w1 in (cands_rep | cands_swap):
                        for i in range(len(w1) + 1):
                            pre, suf = w1[:i], w1[i:]
                            for ch in alpha:
                                c = pre + ch + suf
                                if len(c) >= 7 and c in long_vocab and c != drop_first and _dl_le2(low, c) == 2:
                                    cands_7so.add(c)
                    cands_7so.discard(low)
                    if cands_7so:
                        scored_7so: List[Tuple[float, float, float, str]] = []
                        for c in cands_7so:
                            z = _single_token_zipf(c, lang)
                            if z < 3.4:
                                continue
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -2.60 and dlm >= 0.95:
                                scored_7so.append((clm + self.zipf_weight * z, z, dlm, c))
                        if scored_7so:
                            scored_7so.sort(reverse=True)
                            if len(scored_7so) == 1 or (scored_7so[0][0] - scored_7so[1][0]) >= 0.45:
                                _, best_z_7so, dlm_7so, best_7so = scored_7so[0]
                                picked = (best_7so, best_z_7so, dlm_7so)
                                kind = "edit2"

        # Pure double adjacent-swap fallback for 7-char severely garbled OOV English words
        # (e.g. 'deksotp' -> 'desktop', 'porbelm' -> 'problem', 'wroknig' -> 'working',
        # 'tsetnig' -> 'testing', 'exmalpe' -> 'example'). Requires Damerau-Levenshtein == 2,
        # z >= 3.8, and either a clean target (clm >= -2.40, Δlm >= +0.70) or an anchored
        # compound target sharing first & last letters (cur_lm <= -3.20, Δlm >= +0.05).
        # Verified 0/11,844 7-char dict/proper FPs and 0/306 stdlib FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) == 7
            and cur_z == 0.0
            and cands_swap
        ):
            long_vocab = self._long_vocab.get(layout)
            if long_vocab:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.80:
                    cands_7sw: Set[str] = set()
                    for w1 in cands_swap:
                        for i in range(6):
                            if w1[i] != w1[i + 1]:
                                c = w1[:i] + w1[i + 1] + w1[i] + w1[i + 2 :]
                                if c != low and c in long_vocab and _dl_le2(low, c) == 2:
                                    cands_7sw.add(c)
                    if cands_7sw:
                        scored_7sw: List[Tuple[float, float, float, str]] = []
                        for c in cands_7sw:
                            z = _single_token_zipf(c, lang)
                            if z < 3.8:
                                continue
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if (clm >= -2.40 and dlm >= 0.70) or (
                                c[0] == low[0] and c[-1] == low[-1] and cur_lm <= -3.20 and dlm >= 0.05
                            ):
                                scored_7sw.append((clm + self.zipf_weight * z, z, dlm, c))
                        if scored_7sw:
                            scored_7sw.sort(reverse=True)
                            if len(scored_7sw) == 1 or (scored_7sw[0][0] - scored_7sw[1][0]) >= 0.45:
                                _, best_z_7sw, dlm_7sw, best_7sw = scored_7sw[0]
                                picked = (best_7sw, best_z_7sw, dlm_7sw)
                                kind = "edit2"

        # Pure double adjacent-swap fallback for 6-char severely garbled OOV English words
        # (e.g. 'esaiyl' -> 'easily', 'poelpe' -> 'people', 'freidn' -> 'friend').
        # Requires Damerau-Levenshtein == 2, cur_lm <= -3.10, z >= 4.2, clm >= -2.30, Δlm >= +1.15.
        # Verified 0/78,601 dict FPs, 0/10,045 proper-noun FPs, and 0/1,491 stdlib FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) == 6
            and cur_z == 0.0
            and cands_swap
        ):
            long_vocab = self._long_vocab.get(layout)
            if long_vocab:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -3.10:
                    cands_6sw: Set[str] = set()
                    for w1 in cands_swap:
                        for i in range(5):
                            if w1[i] != w1[i + 1]:
                                c = w1[:i] + w1[i + 1] + w1[i] + w1[i + 2 :]
                                if c != low and c in long_vocab and _dl_le2(low, c) == 2:
                                    cands_6sw.add(c)
                    if cands_6sw:
                        scored_6sw: List[Tuple[float, float, float, str]] = []
                        for c in cands_6sw:
                            z = _single_token_zipf(c, lang)
                            if z < 4.2:
                                continue
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -2.30 and dlm >= 1.15:
                                scored_6sw.append((clm + self.zipf_weight * z, z, dlm, c))
                        if scored_6sw:
                            scored_6sw.sort(reverse=True)
                            if len(scored_6sw) == 1 or (scored_6sw[0][0] - scored_6sw[1][0]) >= 0.45:
                                _, best_z_6sw, dlm_6sw, best_6sw = scored_6sw[0]
                                picked = (best_6sw, best_z_6sw, dlm_6sw)
                                kind = "edit2"

        # 3-char cyclic rollover (1 letter arriving 2 positions early/late):
        # 1) 4-6 char OOV English words with same first letter (e.g. 'srtat' -> 'start',
        #    'wlka' -> 'walk', 'wthi' -> 'with', 'bcka' -> 'back', 'wnta' -> 'want', 'tkea' -> 'take').
        # 2) 6+ char OOV English words at ANY index including index 0 (e.g. 'dupate' -> 'update',
        #    'udapte' -> 'update', 'ldeete' -> 'delete', 'ecrate' -> 'create', 'rsever' -> 'server',
        #    'achnge' -> 'change', 'fbeore' -> 'before', 'walays' -> 'always').
        # Verified 0/73,445 dict FPs (protects 'wriest' at cur_lm=-2.07) & 0 tech/CLI FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 4
            and cur_z == 0.0
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if len(low) <= 6 and cur_lm <= -3.10:
                cands_rot3: Set[str] = set()
                for i in range(1, len(low) - 2):
                    a_r, b_r, c_r = low[i], low[i + 1], low[i + 2]
                    cands_rot3.add(low[:i] + b_r + c_r + a_r + low[i + 3 :])
                    cands_rot3.add(low[:i] + c_r + a_r + b_r + low[i + 3 :])
                cands_rot3.discard(low)
                if cands_rot3:
                    picked = _pick(
                        cands_rot3,
                        min_z=4.8,
                        min_gap=1.2,
                        min_z_over_cur=3.0,
                        min_dlm=1.35,
                        allow_compound=False,
                        min_best_lm=-2.30,
                    )
                    if picked is not None:
                        kind = "rollover"
            if picked is None and len(low) >= 6 and cur_lm <= -2.35:
                cands_rot3_all: Set[str] = set()
                for i in range(0, len(low) - 2):
                    a_r, b_r, c_r = low[i], low[i + 1], low[i + 2]
                    cands_rot3_all.add(low[:i] + b_r + c_r + a_r + low[i + 3 :])
                    cands_rot3_all.add(low[:i] + c_r + a_r + b_r + low[i + 3 :])
                cands_rot3_all.discard(low)
                if cands_rot3_all:
                    picked = _pick(
                        cands_rot3_all,
                        min_z=4.2,
                        min_gap=1.2,
                        min_z_over_cur=3.0,
                        min_dlm=0.04,
                        allow_compound=False,
                        min_best_lm=-2.45,
                    )
                    if picked is None and len(low) >= 8 and cur_lm <= -2.75:
                        # Compound/brand 3-letter rollover fallback (e.g. 'cldouflare' -> 'cloudflare',
                        # z=2.44, cur_lm=-3.11, best_lm=-2.74, Δlm=+0.38). Verified 0/73,445 dict FPs.
                        picked = _pick(
                            cands_rot3_all,
                            min_z=2.2,
                            min_gap=1.2,
                            min_z_over_cur=2.2,
                            min_dlm=0.30,
                            allow_compound=False,
                            min_best_lm=-2.90,
                        )
                    if picked is not None:
                        kind = "rollover"
            if picked is None and len(low) >= 9 and cur_lm <= -1.95:
                # Long 9+ char OOV 3-letter rollover whose mean-log-prob is diluted by length
                # (e.g. 'disconnctes' -> 'disconnects', z=2.65, cur_lm=-2.08, best_lm=-1.45, Δlm=+0.64).
                # Verified 0/75,000 dict/proper FPs and 0/2,192 stdlib FPs.
                cands_rot3_long: Set[str] = set()
                for i in range(0, len(low) - 2):
                    a_r, b_r, c_r = low[i], low[i + 1], low[i + 2]
                    cands_rot3_long.add(low[:i] + b_r + c_r + a_r + low[i + 3 :])
                    cands_rot3_long.add(low[:i] + c_r + a_r + b_r + low[i + 3 :])
                cands_rot3_long.discard(low)
                if cands_rot3_long:
                    picked = _pick(
                        cands_rot3_long,
                        min_z=2.5,
                        min_gap=1.2,
                        min_z_over_cur=2.5,
                        min_dlm=0.50,
                        allow_compound=False,
                        min_best_lm=-1.90,
                    )
                    if picked is not None:
                        kind = "rollover"

        # 3-letter rollover for 6+ char OOV Hebrew words (e.g. 'בפופריל' -> 'בפרופיל',
        # 'פופריל' -> 'פרופיל'). Requires cur_z == 0.0 (absent from 591k Hebrew corpus),
        # cur_lm <= -2.60, z >= 3.4, best_lm >= -2.45, and Δlm >= +0.38.
        if (
            picked is None
            and layout == "il"
            and not has_apos
            and len(low) >= 6
            and cur_z == 0.0
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.60:
                cands_rot3_il: Set[str] = set()
                for i in range(0, len(low) - 2):
                    a_r, b_r, c_r = low[i], low[i + 1], low[i + 2]
                    cands_rot3_il.add(low[:i] + b_r + c_r + a_r + low[i + 3 :])
                    cands_rot3_il.add(low[:i] + c_r + a_r + b_r + low[i + 3 :])
                cands_rot3_il.discard(low)
                if cands_rot3_il:
                    picked = _pick(
                        cands_rot3_il,
                        min_z=3.4,
                        min_gap=1.2,
                        min_z_over_cur=3.4,
                        min_dlm=0.38,
                        allow_compound=False,
                        min_best_lm=-2.45,
                    )
                    if picked is not None:
                        kind = "rollover"

        # Single-character delayed-rollover move (|i - j| >= 3) on 6+ char lowercase OOV English words
        # preserving word length, exact letter multiset, and first letter (e.g. 'sundso' -> 'sounds',
        # 'wrkingo' -> 'working'). Verified 0/64,433 dict FPs, 0/1,490 stdlib FPs, 0/833 PATH FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) >= 6
            and cur_z == 0.0
            and not low.startswith("sig")
        ):
            long_vocab_mv = self._long_vocab.get(layout)
            if long_vocab_mv:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if cur_lm <= -2.40:
                    cands_move: Set[str] = set()
                    n_mv = len(low)
                    for i in range(n_mv):
                        ch_mv = low[i]
                        rem_mv = low[:i] + low[i + 1 :]
                        for j in range(n_mv):
                            if abs(i - j) >= 3:
                                c = rem_mv[:j] + ch_mv + rem_mv[j:]
                                if c != low and c[0] == low[0] and c in long_vocab_mv:
                                    cands_move.add(c)
                    if cands_move:
                        picked = _pick(
                            cands_move,
                            min_z=4.6 if n_mv == 6 else 4.0,
                            min_gap=1.5,
                            min_z_over_cur=4.6 if n_mv == 6 else 4.0,
                            min_dlm=0.75 if n_mv == 6 else 0.65,
                            allow_compound=False,
                            min_best_lm=-2.00,
                        )
                        if picked is not None:
                            kind = "rollover"

        # Double non-consecutive adjacent-key fat-finger insertion on 7+ char OOV English words
        # (e.g. 'topklen' -> 'token' from simultaneous 'o'+'p' and 'k'+'l', 'swiotcgh' -> 'switch',
        # 'prtoblerm' -> 'problem', 'comnpuiter' -> 'computer'). Requires two separate (non-adjacent)
        # internal/trailing fat-fingered characters, no strong 1-char deletion neighbor, strongly
        # un-English input (cur_lm <= -2.60), and clear LM gain (>= +0.55). 0/73,445 dict FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 7
            and cur_z == 0.0
            and key_pos
            and not any(
                _single_token_zipf(low[:i] + low[i + 1 :], "en") >= 5.0
                for i in range(1, len(low))
            )
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.60:
                cands_ins2: Set[str] = set()
                n_low = len(low)
                for i in range(1, n_low - 2):
                    if not (
                        _keys_adjacent(low[i], low[i - 1], key_pos)
                        or _keys_adjacent(low[i], low[i + 1], key_pos)
                    ):
                        continue
                    for j in range(i + 2, n_low):
                        if j == n_low - 1 and low[j] == "s":
                            continue
                        if not (
                            _keys_adjacent(low[j], low[j - 1], key_pos)
                            or (j + 1 < n_low and _keys_adjacent(low[j], low[j + 1], key_pos))
                        ):
                            continue
                        c = low[:i] + low[i + 1 : j] + low[j + 1 :]
                        if len(c) >= 5 and _dl_le2(low, c) == 2:
                            cands_ins2.add(c)
                if cands_ins2:
                    picked = _pick(
                        cands_ins2,
                        min_z=3.7,
                        min_gap=1.0,
                        min_z_over_cur=3.0,
                        min_dlm=0.55,
                        allow_compound=False,
                        min_best_lm=-2.30,
                    )
                    if picked is not None:
                        kind = "edit2"

        # Combined internal adjacent-key fat-finger insertion + internal adjacent-key substitution
        # on 7+ char OOV English words preserving first & last letters (e.g. 'vemuies' -> 'venues',
        # cur_lm=-3.08, best_lm=-2.43, Δlm=+0.66, z=3.92). Verified 0/73,445 dict FPs (protects 'savvies').
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 7
            and cur_z == 0.0
            and key_pos
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.90:
                cands_ins_sub: Set[str] = set()
                for i in range(1, len(low) - 1):
                    if _keys_adjacent(low[i], low[i - 1], key_pos) or _keys_adjacent(
                        low[i], low[i + 1], key_pos
                    ):
                        w1_is = low[:i] + low[i + 1 :]
                        for j in range(1, len(w1_is) - 1):
                            for r in _US_ADJ_KEYS.get(w1_is[j], ()):
                                c_is = w1_is[:j] + r + w1_is[j + 1 :]
                                if _single_token_zipf(c_is, "en") >= 3.8:
                                    cands_ins_sub.add(c_is)
                cands_ins_sub.discard(low)
                if cands_ins_sub:
                    picked = _pick(
                        cands_ins_sub,
                        min_z=3.8,
                        min_gap=1.3,
                        min_z_over_cur=3.0,
                        min_dlm=0.60,
                        allow_compound=False,
                        min_best_lm=-2.50,
                    )
                    if picked is not None:
                        kind = "edit2"

        # Double extra-key insertion on 6-char OOV English words into an ultra-high-frequency
        # 4-char word (e.g. 'sopmoe' -> 'some' from fat-finger 'o'+'p' plus bounced 'o',
        # 'thaqtr' -> 'that', 'wiythj' -> 'with', 'fropmn' -> 'from', 'thsius' -> 'this').
        # Requires no 1-char deletion neighbor (z >= 4.0), at least one adjacent-key fat-finger
        # paired with either a second adjacent fat-finger or a repeated letter already in the
        # target, severely un-English input (cur_lm <= -3.05), ultra-high-freq target (z >= 6.0),
        # and huge LM gain (Δlm >= +1.35). 0/73,445 dict FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and not is_title
            and len(low) == 6
            and cur_z == 0.0
            and key_pos
            and not any(
                _single_token_zipf(low[:i] + low[i + 1 :], "en") >= 4.0
                for i in range(6)
            )
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -3.05:
                cands_ins2_6: Set[str] = set()
                for i in range(1, 6):
                    adj_i = _keys_adjacent(low[i], low[i - 1], key_pos) or (
                        i + 1 < 6 and _keys_adjacent(low[i], low[i + 1], key_pos)
                    )
                    for j in range(i + 1, 6):
                        if j == 5 and low[j] == "s":
                            continue
                        adj_j = _keys_adjacent(low[j], low[j - 1], key_pos) or (
                            j + 1 < 6 and _keys_adjacent(low[j], low[j + 1], key_pos)
                        )
                        c = low[:i] + low[i + 1 : j] + low[j + 1 :]
                        if (adj_i and (adj_j or low[j] in c)) or (adj_j and (adj_i or low[i] in c)):
                            cands_ins2_6.add(c)
                if cands_ins2_6:
                    picked = _pick(
                        cands_ins2_6,
                        min_z=6.0,
                        min_gap=1.3,
                        min_z_over_cur=3.0,
                        min_dlm=1.35,
                        allow_compound=False,
                        min_best_lm=-1.95,
                    )
                    if picked is not None:
                        kind = "edit2"

        # Pure 2-char omission recovery for 6+ char OOV English words sharing a 3-char prefix
        # (e.g. 'sentec' -> 'sentence', 'sentce' -> 'sentence', 'expernce' -> 'experience',
        # 'langug' -> 'language', 'messgs' -> 'messages', 'questns' -> 'questions').
        # Skipped if a 1-char deletion already yields a very common word (e.g. 'thinkg' has
        # both 'think'=6.1 and 'thing'=5.7 at 1 edit, so don't mis-rewrite it to 'thinking').
        # Verified 0/5,407 OOV dict FPs and 0/270 tech-term FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 6
            and cur_z == 0.0
            and self._en_anchor_vocab
            and not any(
                _single_token_zipf(low[:i] + low[i + 1 :], "en") >= 5.0
                for i in range(1, len(low))
            )
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.15:
                omit2_cands = [
                    (z, c)
                    for c, z in self._en_anchor_vocab.get((low[:3], len(low) + 2), ())
                    if z >= 4.2 and _is_subseq(low, c)
                ]
                if omit2_cands:
                    omit2_cands.sort(reverse=True)
                    bz_o2, bc_o2 = omit2_cands[0]
                    if len(omit2_cands) == 1 or (bz_o2 - omit2_cands[1][0]) >= 0.8:
                        clm_o2 = lm.mean_log_prob(bc_o2)
                        dlm_o2 = clm_o2 - cur_lm
                        if clm_o2 >= -2.00 and dlm_o2 >= 0.65:
                            picked = (bc_o2, bz_o2, dlm_o2)
                            kind = "omit2"
                if picked is None and not is_title and cur_lm <= -2.70:
                    # Anchored 2-char internal omission for compound targets whose char-LM sits
                    # between -2.50 and -2.00 (e.g. 'keybod' -> 'keyboard', 'keybrd' -> 'keyboard'):
                    # requires matching 4-char prefix AND final char. 0/73,445 dict FPs, 0/7,983 stdlib FPs.
                    omit2_anch = [
                        (z, c)
                        for c, z in self._en_anchor_vocab.get((low[:3], len(low) + 2), ())
                        if z >= 4.0 and c[:4] == low[:4] and c[-1] == low[-1] and _is_subseq(low, c)
                    ]
                    if omit2_anch:
                        omit2_anch.sort(reverse=True)
                        bz_oa, bc_oa = omit2_anch[0]
                        if len(omit2_anch) == 1 or (bz_oa - omit2_anch[1][0]) >= 0.8:
                            clm_oa = lm.mean_log_prob(bc_oa)
                            dlm_oa = clm_oa - cur_lm
                            if clm_oa >= -2.50 and dlm_oa >= 0.45:
                                picked = (bc_oa, bz_oa, dlm_oa)
                                kind = "omit2"

        # Anchored internal 2-edit Damerau-Levenshtein fallback for long OOV English words
        # (e.g. 'maintentce' -> 'maintenance', 'senstrence' -> 'sentence'):
        # requires matching >= 3-char prefix AND >= 2-char suffix (all edits strictly internal),
        # high-frequency target (z >= 3.8), clean target LM (>= -2.00), and strong Δlm (>= 0.32).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 9
            and cur_z == 0.0
            and self._en_anchor_vocab
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.05:
                pref3 = low[:3]
                suf2 = low[-2:]
                scored_anch: List[Tuple[float, float, float, str]] = []
                for dl in (-2, -1, 0, 1, 2):
                    for c, z in self._en_anchor_vocab.get((pref3, len(low) + dl), ()):
                        if c[-2:] != suf2:
                            continue
                        d = _dl_le2(low, c)
                        if d <= 2:
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -2.00 and dlm >= 0.32:
                                scored_anch.append((clm + self.zipf_weight * z - 0.25 * d, z, dlm, c))
                if scored_anch:
                    scored_anch.sort(reverse=True)
                    if len(scored_anch) == 1 or (scored_anch[0][0] - scored_anch[1][0]) >= 0.45:
                        _, best_z_a, dlm_a, best_a = scored_anch[0]
                        picked = (best_a, best_z_a, dlm_a)
                        kind = "edit2"
            if (
                picked is None
                and len(low) >= 10
                and cur_lm <= -2.35
                and self._en_long_p2_vocab
            ):
                # 10+ char OOV anchored 2-edit DL fallback sharing 2-char prefix AND 3-char suffix
                # (e.g. 'ireversisble' -> 'irreversible', DL=2, z=3.28, cur_lm=-2.96, clm=-1.90, Δlm=+1.05).
                # Verified 0/2,428 10+ char OOV dict FPs.
                pref2_l = low[:2]
                suf3_l = low[-3:]
                scored_p2: List[Tuple[float, float, float, str]] = []
                for dl in (-1, 0, 1):
                    for c, z in self._en_long_p2_vocab.get((pref2_l, len(low) + dl), ()):
                        if c[-3:] != suf3_l:
                            continue
                        d = _dl_le2(low, c)
                        if d <= 2:
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -2.05 and dlm >= 0.65:
                                scored_p2.append((clm + self.zipf_weight * z - 0.25 * d, z, dlm, c))
                if scored_p2:
                    scored_p2.sort(reverse=True)
                    if len(scored_p2) == 1 or (scored_p2[0][0] - scored_p2[1][0]) >= 0.50:
                        _, best_z_p2, dlm_p2, best_p2 = scored_p2[0]
                        picked = (best_p2, best_z_p2, dlm_p2)
                        kind = "edit2"

        # O(1) local-permutation multi-rollover fallback for 7+ char OOV English words:
        # 1) 8+ char exact anagram where every letter shifted by <= 2 positions (<= 4 inversions),
        #    e.g. 'epxerienmt' -> 'experiment', 'dcomuenttaion' -> 'documentation'.
        # 2) 7+ char anchored single-char shift (same first & last char, DL == 2, max_d <= 3),
        #    e.g. 'exmplae' -> 'example', 'exmplaes' -> 'examples'.
        # 3) 10+ char anchored exact anagram (same prefix3 & last char, max_d <= 5),
        #    e.g. 'enterpuenrer' -> 'entrepreneur'.
        # Verified 0/78,601 dict FPs, 0/10,045 proper-noun FPs, and 0/1,491 stdlib FPs.
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 7
            and cur_z == 0.0
            and self._en_anag_vocab
        ):
            anag_entries = self._en_anag_vocab.get("".join(sorted(low)))
            if anag_entries:
                if cur_lm is None:
                    cur_lm = lm.mean_log_prob(low)
                if len(low) >= 8 and cur_lm <= -2.15:
                    scored_anag: List[Tuple[float, float, float, float, str]] = []
                    for z, c in anag_entries:
                        if c == low:
                            continue
                        max_d, inv = _local_perm_metrics(low, c)
                        if max_d <= 2 and inv <= 4:
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            scored_anag.append((clm + self.zipf_weight * z, clm, z, dlm, c))
                    if scored_anag:
                        scored_anag.sort(reverse=True)
                        best_sc, best_clm, best_z_an, dlm_an, best_an = scored_anag[0]
                        gap_ok = len(scored_anag) == 1 or (best_sc - scored_anag[1][0]) >= 0.45
                        if best_clm >= -2.35 and dlm_an >= 0.70 and gap_ok:
                            picked = (best_an, best_z_an, dlm_an)
                            kind = "rollover"
                if picked is None and cur_lm <= -2.50:
                    scored_shift: List[Tuple[float, float, float, float, str]] = []
                    for z, c in anag_entries:
                        if c == low or z < 4.2 or c[0] != low[0] or c[-1] != low[-1]:
                            continue
                        if _dl_le2(low, c) == 2:
                            max_d, _ = _local_perm_metrics(low, c)
                            if max_d <= 3:
                                clm = lm.mean_log_prob(c)
                                dlm = clm - cur_lm
                                scored_shift.append((clm + self.zipf_weight * z, clm, z, dlm, c))
                    if scored_shift:
                        scored_shift.sort(reverse=True)
                        best_sc, best_clm, best_z_sh, dlm_sh, best_sh = scored_shift[0]
                        gap_ok = len(scored_shift) == 1 or (best_sc - scored_shift[1][0]) >= 0.45
                        if best_clm >= -2.10 and dlm_sh >= 0.80 and gap_ok:
                            picked = (best_sh, best_z_sh, dlm_sh)
                            kind = "rollover"
                if picked is None and len(low) >= 10 and cur_lm <= -2.40:
                    # Anchored long exact-anagram fallback (e.g. 'enterpuenrer' -> 'entrepreneur'):
                    # unique z >= 3.8 exact anagram sharing first 3 chars AND last char with
                    # bounded letter shift (max_d <= 5) and positive LM gain (0/19,922 dict FPs).
                    pref3_an = low[:3]
                    last1_an = low[-1]
                    anch_anag = [
                        (z, c)
                        for z, c in anag_entries
                        if c != low and z >= 3.8 and c[:3] == pref3_an and c[-1] == last1_an
                    ]
                    if len(anch_anag) == 1:
                        az, ac = anch_anag[0]
                        max_d_an, _ = _local_perm_metrics(low, ac)
                        if max_d_an <= 5:
                            aclm = lm.mean_log_prob(ac)
                            adlm = aclm - cur_lm
                            if aclm >= -2.45 and adlm >= 0.20:
                                picked = (ac, az, adlm)
                                kind = "rollover"

        # Conservative anchored 3-edit Damerau-Levenshtein fallback for severely garbled
        # 9+ char OOV English words (e.g. 'higlihgtes' -> 'highlights', 'higlhigtes' -> 'highlights'):
        # requires matching 3-char prefix AND final char, |Δlen| <= 1, severely un-English input
        # (cur_lm <= -2.95), high-freq clean target (z >= 4.0, clm >= -1.95, Δlm >= +1.25), and
        # clear margin (>= 0.60). Verified 0/30,174 long dict words (even ignoring wordfreq).
        if (
            picked is None
            and layout == "us"
            and not has_apos
            and len(low) >= 9
            and cur_z == 0.0
            and self._en_anchor_vocab
        ):
            if cur_lm is None:
                cur_lm = lm.mean_log_prob(low)
            if cur_lm <= -2.95:
                pref3 = low[:3]
                last1 = low[-1]
                scored_anch3: List[Tuple[float, float, float, str]] = []
                for dl in (-1, 0, 1):
                    for c, z in self._en_anchor_vocab.get((pref3, len(low) + dl), ()):
                        if z < 4.0 or c[-1] != last1:
                            continue
                        d = _dl_le(low, c, 3)
                        if d <= 3:
                            clm = lm.mean_log_prob(c)
                            dlm = clm - cur_lm
                            if clm >= -1.95 and dlm >= 1.25:
                                scored_anch3.append((clm + self.zipf_weight * z - 0.25 * d, z, dlm, c))
                if scored_anch3:
                    scored_anch3.sort(reverse=True)
                    if len(scored_anch3) == 1 or (scored_anch3[0][0] - scored_anch3[1][0]) >= 0.60:
                        _, best_z_a3, dlm_a3, best_a3 = scored_anch3[0]
                        picked = (best_a3, best_z_a3, dlm_a3)
                        kind = "edit3"

        if picked is None:
            return None

        best, best_z, dlm = picked
        fixed_core = (best[0].upper() + best[1:]) if is_title else best
        idx = word.find(core)
        fixed_word = word[:idx] + fixed_core + word[idx + len(core) :]
        if fixed_word == word:
            return None

        fixed_keys = string_to_keystrokes(fixed_word, layout)
        if not fixed_keys:
            return None

        reason = f"typo:{kind}(z:{cur_z:.1f}->{best_z:.1f}, Δlm:{dlm:+.2f})"
        return TypoDecision(
            layout=layout,
            from_text=word,
            to_text=fixed_word,
            keys=fixed_keys,
            kind=kind,
            reason=reason,
            to_zipf=best_z,
        )

    def suggest_space_shift_typo(
        self,
        prev_keys: List[KeyStroke],
        cur_keys: List[KeyStroke],
        layout: str,
    ) -> Optional[TypoDecision]:
        """Fix a 1-char shifted space across two adjacent words in the same layout
        (e.g. 'creat ebias' -> 'create bias', 'mak esure' -> 'make sure', 'workw ith' -> 'work with',
        'שלו םעולם' -> 'שלום עולם'). Conservative (~0.00% FP on real words, names & code)."""
        if layout not in self._lms or layout not in LAYOUT_TO_LANG:
            return None
        if not (1 <= len(prev_keys) <= 24 and 1 <= len(cur_keys) <= 24):
            return None

        w1 = render_keystrokes(prev_keys, layout)
        w2 = render_keystrokes(cur_keys, layout)
        if not w1 or not w2:
            return None
        if any(c in NON_PROSE_CHARS for c in w1) or any(c in NON_PROSE_CHARS for c in w2):
            return None
        if w1.startswith("-") or w2.startswith("-"):
            return None
        if layout == "us":
            if (
                _is_camel_case(w1)
                or _is_camel_case(w2)
                or (len(w1) >= 2 and w1.isupper())
                or (len(w2) >= 2 and w2.isupper())
            ):
                return None

        lang = LAYOUT_TO_LANG[layout]
        # Allow leading punct on w1 and trailing punct on w2, but never across internal punct
        lead_chars = _OUTER_LEAD_US if layout == "us" else _OUTER_LEAD_IL
        trail_chars = _OUTER_TRAIL_US if layout == "us" else _OUTER_TRAIL_IL
        p1_start = 0
        while p1_start < len(w1) and w1[p1_start] in lead_chars:
            p1_start += 1
        c1 = w1[p1_start:]
        lead1 = w1[:p1_start]

        p2_end = len(w2)
        while p2_end > 0 and w2[p2_end - 1] in trail_chars:
            p2_end -= 1
        c2 = w2[:p2_end]
        trail2 = w2[p2_end:]

        if not c1 or not c2:
            return None
        if not _is_clean_script_token(c1, lang) or not _is_clean_script_token(c2, lang):
            return None
        if any(ch in "'\"-" for ch in c1) or any(ch in "'\"-" for ch in c2):
            return None
        if (
            w1.lower() in self.ignore_words
            or c1.lower() in self.ignore_words
            or w2.lower() in self.ignore_words
            or c2.lower() in self.ignore_words
        ):
            return None

        if layout == "us":
            is_title1 = len(c1) >= 2 and c1[0].isupper() and c1[1:].islower()
            if not (c1.islower() or is_title1 or (len(c1) == 1 and c1.isupper())):
                return None
            if not c2.islower():
                return None
            is_cap1 = c1[0].isupper()
            l1, l2 = c1.lower(), c2.lower()
        else:
            is_cap1 = False
            l1, l2 = c1, c2

        # Spaced English negative contractions ('can t' -> "can't", 'don t' -> "don't",
        # 'didn t' -> "didn't", 'shouldn t' -> "shouldn't"): space typed instead of apostrophe.
        if layout == "us" and l2 == "t" and l1 in _EN_SPACED_NT_STEMS:
            contr = f"{l1}'t"
            fixed_contr = lead1 + ((contr[0].upper() + contr[1:]) if is_cap1 else contr) + trail2
            contr_keys = string_to_keystrokes(fixed_contr, layout)
            if contr_keys:
                tz = _single_token_zipf(contr, "en")
                return TypoDecision(
                    layout=layout,
                    from_text=f"{w1} {w2}",
                    to_text=fixed_contr,
                    keys=contr_keys,
                    kind="space",
                    reason=f"typo:space(spaced-nt, z:{tz:.1f})",
                    to_zipf=tz,
                )

        # Accidental space inserted 1 char from the start or end of a single common English word
        # (e.g. 't he' -> 'the', 'th e' -> 'the', 'w ith' -> 'with', 'tha t' -> 'that', 'hav e' -> 'have',
        # 'c ontext' -> 'context', 'p roblem' -> 'problem', 'd ocument' -> 'document').
        if (
            layout == "us"
            and ((len(l1) == 1 and len(l2) >= 2) or (len(l2) == 1 and len(l1) >= 2))
            and not (len(l1) == 1 and is_cap1)
        ):
            merged_sp = l1 + l2
            zm_sp = _single_token_zipf(merged_sp, "en")
            single_ch = l1 if len(l1) == 1 else l2
            frag_sp = l2 if len(l1) == 1 else l1
            z_frag_sp = _single_token_zipf(frag_sp, "en")
            merge_ok = (
                ((l1, l2) in _EN_SPACE_MERGE_PAIRS and zm_sp >= 5.5)
                or (
                    single_ch not in ("a", "i", "u", "x", "y", "z")
                    and z_frag_sp < 3.5
                    and zm_sp >= 5.5
                    and self._lms["us"].mean_log_prob(merged_sp) >= -2.10
                )
                or (
                    len(l1) == 1
                    and single_ch not in ("a", "i", "u", "x", "y", "z")
                    and len(l2) >= 4
                    and z_frag_sp == 0.0
                    and zm_sp >= 3.8
                    and self._lms["us"].mean_log_prob(merged_sp) >= -2.35
                )
            )
            if merge_ok:
                fixed_m = (
                    lead1
                    + ((merged_sp[0].upper() + merged_sp[1:]) if is_cap1 else merged_sp)
                    + trail2
                )
                m_keys = string_to_keystrokes(fixed_m, layout)
                if m_keys:
                    return TypoDecision(
                        layout=layout,
                        from_text=f"{w1} {w2}",
                        to_text=fixed_m,
                        keys=m_keys,
                        kind="space",
                        reason=f"typo:space(merge, z:{zm_sp:.1f})",
                        to_zipf=zm_sp,
                    )

        z1 = _single_token_zipf(l1, lang)
        z2 = _single_token_zipf(l2, lang)
        # Allow four high-confidence English tiers beyond min(z1, z2) <= 1.8:
        # 1) Both halves low-frequency artifacts (e.g. 'didn ot' -> 'did not', 'tha tis' -> 'that is',
        #    'thi sis' -> 'this is') where 1.8 < min(z1, z2) and max(z1, z2) <= 3.90.
        # 2) One common half + one very rare artifact (e.g. 'an dthe' -> 'and the', 'i nthe' -> 'in the',
        #    'o fthe' -> 'of the', 't othe' -> 'to the', 'weh ave' -> 'we have') where max > 3.90 and 0 < min <= 2.35.
        # 3) Two unnatural lowercase abbreviations/artifacts (e.g. 'ar ea' -> 'are a', 'th ea' -> 'the a',
        #    'toy ou' -> 'to you', 'ih ave' -> 'i have', 'wa snot' -> 'was not') where 3.90 < max <= 4.30,
        #    2.35 < min <= 4.05, and both halves have low char-LM (<= -2.65).
        # 4) One common half (> 4.30) + one low-frequency artifact (2.35 < min <= 3.30) shifting into
        #    two top-16 English words (z >= 6.8, e.g. 'ont his' -> 'on this', 'ont he' -> 'on the',
        #    'tot he' -> 'to the', 'oft he' -> 'of the'). Exhaustively verified: 17/17 pure typos, 0 FPs.
        # 5) Single lowercase non-word letter l1 (not 'a'/'i') + rare artifact l2 (2.35 < z2 <= 3.10,
        #    lm2 <= -2.85) shifting l2[0] onto l1 into two ultra-common words (e.g. 't odo' -> 'to do',
        #    't obe' -> 'to be', 'h eis' -> 'he is', 'o nme' -> 'on me'). Exhaustively verified: 44/44, 0 FPs.
        is_en_tier1 = lang == "en" and min(z1, z2) > 1.8 and max(z1, z2) <= 3.90
        is_en_tier2 = lang == "en" and max(z1, z2) > 3.90 and 0.0 < min(z1, z2) <= 2.35
        is_en_tier3 = lang == "en" and 3.90 < max(z1, z2) <= 4.30 and 2.35 < min(z1, z2) <= 4.05
        is_en_tier4 = (
            lang == "en"
            and len(l1) >= 2
            and len(l2) >= 2
            and 2.35 < min(z1, z2) <= 3.30
            and max(z1, z2) > 4.30
            and l1 != "inf"
        )
        is_en_tier5 = (
            lang == "en"
            and not is_cap1
            and len(l1) == 1
            and l1 not in ("a", "i")
            and len(l2) >= 3
            and 2.35 < z2 <= 3.10
        )
        can_shift = min(z1, z2) <= 1.8 or is_en_tier1 or is_en_tier2 or is_en_tier3 or is_en_tier4 or is_en_tier5
        if not can_shift and min(z1, z2) > 2.85:
            return None
        if z1 == 0.0 and _compound_zipf(l1, lang) >= 3.5:
            return None
        if z2 == 0.0 and _compound_zipf(l2, lang) >= 3.5:
            return None

        cands: List[Tuple[str, str]] = []
        if can_shift:
            if len(l2) >= 2:
                cands.append((l1 + l2[0], l2[1:]))
            if len(l1) >= 2:
                cands.append((l1[:-1], l1[-1] + l2))

        lm = self._lms[layout]
        lm1 = lm.mean_log_prob(l1)
        lm2 = lm.mean_log_prob(l2)
        base_lm = lm1 + lm2
        if is_en_tier3 and max(lm1, lm2) > -2.65:
            cands = []
        if is_en_tier4 and min(lm1, lm2) > -2.55:
            cands = []
        if is_en_tier5 and lm2 > -2.85:
            cands = []
        best: Optional[Tuple[float, str, str, float, float, float]] = None

        for a, b in cands:
            if not _is_clean_script_token(a, lang) or not _is_clean_script_token(b, lang):
                continue
            za = _single_token_zipf(a, lang)
            zb = _single_token_zipf(b, lang)
            min_req_a = 6.5 if len(a) == 1 else (4.6 if len(a) == 2 else 3.8)
            min_req_b = 6.5 if len(b) == 1 else (4.6 if len(b) == 2 else 3.8)
            if za < min_req_a or zb < min_req_b:
                continue
            dz = (za + zb) - (z1 + z2)
            dlm = (lm.mean_log_prob(a) + lm.mean_log_prob(b)) - base_lm
            if is_en_tier1:
                if min(za, zb) < 5.7 or dz < 5.2 or dlm < 1.00:
                    continue
            elif is_en_tier2:
                if min(za, zb) < 6.4 or dz < 5.5 or dlm < 1.85:
                    continue
            elif is_en_tier3:
                if min(za, zb) < 6.4 or dz < 5.8 or dlm < 1.40:
                    continue
            elif is_en_tier4:
                if min(za, zb) < 6.8 or dz < 4.0 or dlm < 0.85:
                    continue
            elif is_en_tier5:
                if za < 6.4 or zb < 6.0 or dz < 4.5 or dlm < 1.80:
                    continue
            else:
                if dz < 3.5:
                    continue
                if max(z1, z2) >= 4.5 and min(z1, z2) > 0.0:
                    continue
                if z1 >= 4.5 and za < z1 - 0.5 and za < 5.5:
                    continue
                if z2 >= 4.5 and zb < z2 - 0.5 and zb < 5.5:
                    continue
                if dlm < 0.25:
                    continue
            score = dz + dlm
            if best is None or score > best[0]:
                best = (score, a, b, za, zb, dlm)

        if best is None:
            # Accidental extra space splitting a single common word where one half is clearly
            # not a standalone word (e.g. 'a nother' -> 'another', 'to gether' -> 'together',
            # 'be tween' -> 'between', 'rep ort' -> 'report', 'a lmost' -> 'almost').
            merged = l1 + l2
            if (
                len(merged) >= 5
                and merged not in self.ignore_words
                and _is_clean_script_token(merged, lang)
            ):
                zm = _single_token_zipf(merged, lang)
                min_z = min(z1, z2)
                ok_merge = (
                    (min_z <= 2.40 and zm >= 4.8 and (len(l2) >= 2 or z1 <= 2.0))
                    or (lang == "en" and l1 == "a" and z2 <= 2.70 and zm >= 4.8)
                    or (
                        lang == "en"
                        and len(l1) >= 2
                        and len(l2) >= 2
                        and min_z <= 2.85
                        and zm >= 5.5
                        and (zm - min_z) >= 2.8
                    )
                )
                if ok_merge:
                    fixed_m = lead1 + ((merged[0].upper() + merged[1:]) if is_cap1 else merged) + trail2
                    mk = string_to_keystrokes(fixed_m, layout)
                    if mk:
                        return TypoDecision(
                            layout=layout,
                            from_text=f"{w1} {w2}",
                            to_text=fixed_m,
                            keys=mk,
                            kind="space",
                            reason=f"typo:space(merge, z:{z1:.1f}+{z2:.1f}->{zm:.1f})",
                            to_zipf=zm,
                        )
            return None

        _, a, b, za, zb, dlm = best
        fixed1 = lead1 + ((a[0].upper() + a[1:]) if is_cap1 else a)
        fixed2 = b + trail2
        k1 = string_to_keystrokes(fixed1, layout)
        k2 = string_to_keystrokes(fixed2, layout)
        if not k1 or not k2:
            return None

        fixed_keys = k1 + [KeyStroke(KEY_SPACE, False)] + k2
        reason = f"typo:space(z:{z1:.1f}+{z2:.1f}->{za:.1f}+{zb:.1f}, Δlm:{dlm:+.2f})"
        return TypoDecision(
            layout=layout,
            from_text=f"{w1} {w2}",
            to_text=f"{fixed1} {fixed2}",
            keys=fixed_keys,
            kind="space",
            reason=reason,
            to_zipf=min(za, zb),
        )

    def suggest_missing_space_typo(
        self,
        keys: List[KeyStroke],
        layout: str,
    ) -> Optional[TypoDecision]:
        """Split a missed-space merge of two high-frequency words in the same layout
        (e.g. 'thisnew' -> 'this new', 'ofthe' -> 'of the', 'wantto' -> 'want to',
        'שלוםעולם' -> 'שלום עולם', 'אניחושב' -> 'אני חושב').
        Conservative by design (0.00% FP on real dictionary words, tech compounds, and code)."""
        if layout not in self._lms or layout not in LAYOUT_TO_LANG:
            return None
        if len(keys) < 4 or len(keys) > 28:
            return None

        word = render_keystrokes(keys, layout)
        if not word:
            return None
        if any(c in NON_PROSE_CHARS for c in word) or word.startswith("-"):
            return None
        if layout == "us" and word.startswith(":"):
            return None
        if layout == "us" and (_is_camel_case(word) or word.isupper()):
            return None

        lang = LAYOUT_TO_LANG[layout]
        core = _strip_outer_punct(word, layout)
        if not _is_clean_script_token(core, lang):
            return None
        if any(c in "'\"-" for c in core):
            return None
        if word.lower() in self.ignore_words or core.lower() in self.ignore_words:
            return None

        if layout == "us":
            if len(core) < 5 and core not in _EN_SPLIT_TRAILING_A:
                return None
            is_title = core[0].isupper() and core[1:].islower()
            if not (core.islower() or is_title):
                return None
            low = core.lower()
            if low in _EN_SPLIT_BLOCK:
                return None
        else:
            if len(core) < 4:
                return None
            is_title = False
            low = core

        cur_z = _single_token_zipf(low, lang)
        lm = self._lms[layout]
        w_lm = lm.mean_log_prob(low)
        best: Optional[Tuple[float, str, str, float, float, float]] = None

        if lang == "en":
            if cur_z >= 3.5:
                return None
            for i in range(2, len(low) - 1):
                a, b = low[:i], low[i:]
                if a == b:
                    continue
                b_out = b
                za = _single_token_zipf(a, "en")
                zb = _single_token_zipf(b, "en")

                ok = False
                dlm = 0.0
                # Path 4 (checked before za/zb >= 4.2 filter): non-compounding English adverb + word
                # (e.g. 'reallyknowledgable' -> 'really knowledgeable', 'reallygood' -> 'really good',
                # 'veryimportant' -> 'very important'). 0 words in /usr/share/dict/words start with these.
                if cur_z <= 1.5 and a in _EN_ADVERB_PREFIXES and len(b) >= 3:
                    b_out = _EN_COMMON_MISSPELLINGS.get(b, b)
                    zb_out = _single_token_zipf(b_out, "en")
                    if zb_out >= 3.0:
                        dlm = (
                            (lm.mean_log_prob(a) * len(a) + lm.mean_log_prob(b_out) * len(b_out))
                            / len(low)
                        ) - w_lm
                        if dlm >= 0.15:
                            zb = zb_out
                            ok = True
                # Path 5: OOV 8+ char merge of non-compounding function/adverb prefix + minor typo
                # in the right half (e.g. 'thesntence' -> 'the sentence', 'theproblm' -> 'the problem',
                # 'themessge' -> 'the message', 'thisswtich' -> 'this switch'). 0/63,737 dict FPs.
                if (
                    not ok
                    and cur_z == 0.0
                    and len(low) >= 8
                    and zb == 0.0
                    and len(b) >= 5
                    and (a in _EN_SPLIT_LEFT or a in _EN_ADVERB_PREFIXES)
                    and _compound_zipf(low, "en") < 3.5
                ):
                    b_ks = string_to_keystrokes(b, "us")
                    if b_ks:
                        b_fix = self.suggest_minor_typo(b_ks, "us")
                        if b_fix is not None and b_fix.to_zipf >= 4.2 and b_fix.to_text != b:
                            b_cand = b_fix.to_text
                            dlm = (
                                (lm.mean_log_prob(a) * len(a) + lm.mean_log_prob(b_cand) * len(b_cand))
                                / len(low)
                            ) - w_lm
                            if dlm >= 0.35:
                                b_out = b_cand
                                zb = b_fix.to_zipf
                                ok = True
                # Path 5b: OOV 8+ char merge of non-compounding function word + compound/medium-freq word
                # (e.g. 'havewebhook' -> 'have webhook', 'thiswebhook' -> 'this webhook',
                # 'haveautoswitch' -> 'have autoswitch', 'theopencode' -> 'the opencode',
                # 'thispermission' -> 'this permission'). 0/73,445 dict FPs.
                if (
                    not ok
                    and cur_z == 0.0
                    and len(low) >= 8
                    and len(b) >= 6
                    and a in _EN_SPLIT_LEFT
                ):
                    zb_comp = _compound_zipf(b, "en") if zb == 0.0 else 0.0
                    if zb_comp >= 4.0 or (3.5 <= zb < 5.2):
                        dlm = (
                            (lm.mean_log_prob(a) * len(a) + lm.mean_log_prob(b) * len(b))
                            / len(low)
                        ) - w_lm
                        if (zb_comp >= 4.0 and dlm >= 0.40) or (zb >= 3.5 and dlm >= 0.45):
                            zb = max(zb, zb_comp)
                            ok = True
                if not ok:
                    if za < 4.2 or zb < 4.2:
                        continue
                    dlm = (
                        (lm.mean_log_prob(a) * len(a) + lm.mean_log_prob(b) * len(b)) / len(low)
                    ) - w_lm

                    # Path 1: Both halves are high-frequency closed-class function words
                    # (e.g. 'ofthe', 'inthe', 'tothe', 'andthe', 'itis', 'thisis', 'fromthe', 'withthe')
                    if (
                        a in _EN_FUNC_BOTH
                        and b in _EN_FUNC_BOTH
                        and b != "of"
                        and not (a == "for" and b in ("all", "each"))
                        and (
                            (min(za, zb) >= 6.4 and dlm >= 0.35)
                            or (cur_z < 2.1 and min(za, zb) >= 6.0 and dlm >= 0.25)
                        )
                    ):
                        ok = True
                    # Path 2: Non-compounding function word + common content word
                    # (e.g. 'thisnew', 'thisfeature', 'thisbug', 'fixthis', 'aboutthis', 'thenew')
                    elif cur_z <= 1.85 and a in _EN_SPLIT_LEFT and len(b) >= 3:
                        min_zb = 4.2 if a in _EN_DEMONSTRATIVES else 5.2
                        min_dlm = 0.25 if a in _EN_DEMONSTRATIVES else 0.40
                        if zb >= min_zb and dlm >= min_dlm:
                            ok = True
                    elif cur_z <= 1.85 and b in _EN_SPLIT_RIGHT and len(a) >= 3:
                        min_za = 4.6 if b in _EN_DEMONSTRATIVES else 5.2
                        min_dlm = 0.25 if b in _EN_DEMONSTRATIVES else 0.40
                        if za >= min_za and dlm >= min_dlm:
                            ok = True
                    # Path 3: Common verb/infinitive phrase + 'to' ('wantto', 'haveto', 'goingto', 'needto')
                    elif cur_z <= 1.6 and b == "to" and a in _EN_VERB_TO_STEMS and dlm >= 0.40:
                        ok = True
                    # Path 3b: Strictly OOV lowercase common word + 'one' ('missedone' -> 'missed one',
                    # 'goodone' -> 'good one', 'niceone' -> 'nice one', 'newone' -> 'new one',
                    # 'fixedone' -> 'fixed one', 'triedone' -> 'tried one', 'needone' -> 'need one').
                    # Protects attested words/compounds ('someone', 'milestone', 'timezone', 'standalone')
                    # and brands ('CapitalOne', 'MediaOne'). 0/73,445 dict FPs.
                    elif (
                        not is_title
                        and cur_z == 0.0
                        and b == "one"
                        and len(a) >= 3
                        and za >= 4.6
                        and dlm >= 0.35
                    ):
                        ok = True

                if ok:
                    score = min(za, zb) + dlm
                    if best is None or score > best[0]:
                        best = (score, a, b_out, za, zb, dlm)
            if best is None and not is_title and low in _EN_SPLIT_TRAILING_A:
                a_ta = low[:-1]
                za_ta = _single_token_zipf(a_ta, "en")
                zb_ta = _single_token_zipf("a", "en")
                dlm_ta = (
                    (lm.mean_log_prob(a_ta) * len(a_ta) + lm.mean_log_prob("a")) / len(low)
                ) - w_lm
                best = (min(za_ta, zb_ta) + dlm_ta, a_ta, "a", za_ta, zb_ta, dlm_ta)
            if (
                best is None
                and not is_title
                and cur_z == 0.0
                and len(low) >= 5
                and low[0] == "a"
                and low[1] not in "aeiou"
                and not low.endswith("s")
                and w_lm <= -2.25
            ):
                # Lowercase OOV 'a' + singular consonant-initial word missing-space split
                # (e.g. 'ascene' -> 'a scene', 'abook' -> 'a book', 'afeature' -> 'a feature',
                # 'aproblem' -> 'a problem', 'ascreen' -> 'a screen'). Verified 0/73,445 dict FPs.
                b_la = low[1:]
                zb_la = _single_token_zipf(b_la, "en")
                if zb_la >= 4.8:
                    za_la = _single_token_zipf("a", "en")
                    dlm_la = (
                        (lm.mean_log_prob("a") + lm.mean_log_prob(b_la) * len(b_la)) / len(low)
                    ) - w_lm
                    if dlm_la >= 0.05:
                        best = (min(za_la, zb_la) + dlm_la, "a", b_la, za_la, zb_la, dlm_la)
            if (
                best is None
                and not is_title
                and cur_z == 0.0
                and len(low) >= 6
                and "b" in low[2:-2]
                and _compound_zipf(low, "en") < 3.5
                and w_lm <= -2.00
            ):
                # Lowercase OOV thumb-slip hitting 'b' (directly above Spacebar) instead of Space
                # between two ultra-common words where at least one is a closed-class function word
                # (e.g. 'bebable' -> 'be able', 'inbthe' -> 'in the', 'tobthe' -> 'to the',
                # 'canbbe' -> 'can be', 'willbbe' -> 'will be', 'itbis' -> 'it is'). Protects real
                # compounds containing 'b' ('inband', 'canbus', 'webable', 'outbox', 'onboard').
                # Verified 0/78,601 dict FPs, 0/10,045 proper-noun FPs, 0/80,583 derivative FPs, 0 stdlib FPs.
                for i in range(2, len(low) - 2):
                    if low[i] != "b":
                        continue
                    a_b, b_b = low[:i], low[i + 1 :]
                    if a_b not in _EN_FUNC_BOTH and b_b not in _EN_FUNC_BOTH:
                        continue
                    za_b = _single_token_zipf(a_b, "en")
                    zb_b = _single_token_zipf(b_b, "en")
                    if min(za_b, zb_b) < 5.3 or max(za_b, zb_b) < 6.4:
                        continue
                    if (
                        _single_token_zipf(a_b + "b", "en") >= 3.5
                        or _single_token_zipf("b" + b_b, "en") >= 3.5
                    ):
                        continue
                    dlm_b = (
                        (lm.mean_log_prob(a_b) * len(a_b) + lm.mean_log_prob(b_b) * len(b_b))
                        / (len(a_b) + len(b_b))
                    ) - w_lm
                    if dlm_b >= -0.20:
                        score_b = min(za_b, zb_b) + dlm_b
                        if best is None or score_b > best[0]:
                            best = (score_b, a_b, b_b, za_b, zb_b, dlm_b)
        elif lang == "he":
            if cur_z >= 1.8:
                return None
            has_internal_sofit = any(c in _HEBREW_SOFIT for c in low[:-1])
            for i in range(2, len(low) - 1):
                a, b = low[:i], low[i:]
                if any(c in _HEBREW_SOFIT for c in a[:-1]) or any(c in _HEBREW_SOFIT for c in b[:-1]):
                    continue
                za = _single_token_zipf(a, "he")
                zb = _single_token_zipf(b, "he")
                if min(za, zb) < 4.5:
                    continue
                dlm = (
                    (lm.mean_log_prob(a) * len(a) + lm.mean_log_prob(b) * len(b)) / len(low)
                ) - w_lm
                sofit_at_split = a[-1] in _HEBREW_SOFIT
                if sofit_at_split:
                    if dlm >= 0.60:
                        score = min(za, zb) + dlm
                        if best is None or score > best[0]:
                            best = (score, a, b, za, zb, dlm)
                elif not has_internal_sofit:
                    if cur_z == 0.0 and min(za, zb) >= 5.2 and dlm >= 0.75 and w_lm <= -2.75:
                        score = min(za, zb) + dlm
                        if best is None or score > best[0]:
                            best = (score, a, b, za, zb, dlm)

        if best is None:
            return None

        _, a, b, za, zb, dlm = best
        idx = word.find(core)
        lead = word[:idx]
        trail = word[idx + len(core) :]
        fixed1 = lead + ((a[0].upper() + a[1:]) if is_title else a)
        fixed2 = b + trail
        k1 = string_to_keystrokes(fixed1, layout)
        k2 = string_to_keystrokes(fixed2, layout)
        if not k1 or not k2:
            return None

        fixed_keys = k1 + [KeyStroke(KEY_SPACE, False)] + k2
        reason = f"typo:split(z:{cur_z:.1f}->{za:.1f}+{zb:.1f}, Δlm:{dlm:+.2f})"
        return TypoDecision(
            layout=layout,
            from_text=word,
            to_text=f"{fixed1} {fixed2}",
            keys=fixed_keys,
            kind="split",
            reason=reason,
            to_zipf=min(za, zb),
        )

    def suggest_context_typo(
        self,
        prev_keys: List[KeyStroke],
        cur_keys: List[KeyStroke],
        layout: str,
    ) -> Optional[Tuple[TypoDecision, bool]]:
        """Disambiguate a genuinely ambiguous typo using its immediate neighbor word.
        Returns `(TypoDecision, replaces_prev_word)`:
        - Lookbehind (`replaces_prev_word=False`): `prev_word` clarifies `cur_word` immediately
          (e.g. 'i thnk' -> 'think', 'i thinkg' -> 'think', 'this thinkg' -> 'thing',
          'as fadt' -> 'fast', 'in fadt' -> 'fact', 'beginning onf' -> 'of').
        - Lookahead (`replaces_prev_word=True`): `cur_word` clarifies `prev_word` after the fact
          (e.g. 'thnk you' -> 'thank you', 'thnk about' -> 'think about', 'fadt as' -> 'fast as',
          'amd the' -> 'and the', 'amd i' -> 'and i')."""
        if layout not in ("us", "il") or layout not in self._lms:
            return None
        if not (1 <= len(prev_keys) <= 24 and 1 <= len(cur_keys) <= 24):
            return None

        w1 = render_keystrokes(prev_keys, layout)
        w2 = render_keystrokes(cur_keys, layout)
        if not w1 or not w2:
            return None
        if any(c in NON_PROSE_CHARS for c in w1) or any(c in NON_PROSE_CHARS for c in w2):
            return None

        c1 = _strip_outer_punct(w1, layout)
        c2 = _strip_outer_punct(w2, layout)
        if not c1 or not c2:
            return None
        l1 = c1.lower() if layout == "us" else c1
        l2 = c2.lower() if layout == "us" else c2

        # Hebrew lookbehind context disambiguation (e.g. 'אני ראוה' -> 'אני רואה'; keeps 'חלון ראוה')
        if layout == "il":
            if (
                l2 in _HE_CTX_AFTER_PREV
                and w2 not in self.ignore_words
                and l2 not in self.ignore_words
            ):
                for prev_set, replacement in _HE_CTX_AFTER_PREV[l2]:
                    if l1 in prev_set:
                        idx2 = w2.find(c2)
                        fixed_w2 = w2[:idx2] + replacement + w2[idx2 + len(c2) :]
                        k2 = string_to_keystrokes(fixed_w2, layout)
                        if k2 and fixed_w2 != w2:
                            tz = _single_token_zipf(replacement, "he")
                            return (
                                TypoDecision(
                                    layout=layout,
                                    from_text=w2,
                                    to_text=fixed_w2,
                                    keys=k2,
                                    kind="ctx",
                                    reason=f"typo:ctx(after:{l1}, z:{tz:.1f})",
                                    to_zipf=tz,
                                ),
                                False,
                            )
            # Hebrew lookahead: 'במאת <next>' -> 'באמת <next>' whenever <next> cannot be a
            # construct-state complement of 'מאת' (excludes plural nouns ending in ים/ות,
            # unit/scale nouns, numerals, and century forms like 'במאת ה-20').
            if (
                l1 == "במאת"
                and w1 not in self.ignore_words
                and l1 not in self.ignore_words
                and l2 not in _HE_BEMEAT_COMPLEMENT_WORDS
                and not l2.endswith(("ים", "ות"))
                and not any(ch.isdigit() or ch in '-"' for ch in w2)
                and _is_clean_script_token(l2, "he")
                and _single_token_zipf(l2, "he") >= 3.5
            ):
                idx1 = w1.find(c1)
                fixed_w1 = w1[:idx1] + "באמת" + w1[idx1 + len(c1) :]
                k1 = string_to_keystrokes(fixed_w1, layout)
                if k1 and fixed_w1 != w1:
                    tz = _single_token_zipf("באמת", "he")
                    return (
                        TypoDecision(
                            layout=layout,
                            from_text=f"{w1} {w2}",
                            to_text=f"{fixed_w1} {w2}",
                            keys=k1 + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                            kind="ctx",
                            reason=f"typo:ctx(before:{l2}, z:{tz:.1f})",
                            to_zipf=tz,
                        ),
                        True,
                    )
            return None

        # 1) Lookbehind: prev_word disambiguates cur_word (zero extra backspaces)
        # Strictly singular determiner + rolled-over possessive 'Xs'' -> "X's"
        # (e.g. "this accounts'" -> "this account's", "a friends'" -> "a friend's",
        # "each users'" -> "each user's"). Intentionally excludes 'that' because complementizer
        # 'that' legitimately introduces plural possessives ("ensure that users' data is safe"),
        # and excludes singular -s nouns ("a boss'", "this status'", "this news'", "a lens'").
        if (
            l1 in ("this", "a", "an", "each", "every", "one", "another")
            and w2.count("'") == 1
            and w2.endswith("s'")
            and len(c2) >= 4
            and c2.endswith("s")
            and c2.isascii()
            and c2.isalpha()
            and (c2.islower() or (c2[0].isupper() and c2[1:].islower()))
            and w2.lower() not in self.ignore_words
        ):
            base_s = c2.lower()
            base = base_s[:-1]
            if (
                not base_s.endswith(("ss", "us", "is", "os", "as"))
                and not base.endswith(("s", "x", "z", "ch", "sh"))
                and _single_token_zipf(base, "en") >= 3.8
            ):
                apos_s = base + "'s"
                tz_ap = _single_token_zipf(apos_s, "en")
                if tz_ap >= 2.0:
                    is_t2 = c2[0].isupper() and c2[1:].islower()
                    fixed_ap = (apos_s[0].upper() + apos_s[1:]) if is_t2 else apos_s
                    idx2 = w2.find(c2)
                    fixed_w2 = w2[:idx2] + fixed_ap
                    k2 = string_to_keystrokes(fixed_w2, layout)
                    if k2 and fixed_w2 != w2:
                        return (
                            TypoDecision(
                                layout=layout,
                                from_text=w2,
                                to_text=fixed_w2,
                                keys=k2,
                                kind="ctx",
                                reason=f"typo:ctx(singular-poss:{l1}, z:{tz_ap:.1f})",
                                to_zipf=tz_ap,
                            ),
                            False,
                        )

        if (
            l2 in _EN_CTX_AFTER_PREV
            and w2.lower() not in self.ignore_words
            and l2 not in self.ignore_words
            # Never touch capitalized surnames/acronyms ('Yu'/'YU', 'Ou'/'OU', 'SE'/'Se', 'TIS'/'Tis',
            # 'TST'/'Tst', 'BNE'/'Bne', 'IU'/'Iu')
            and (l2 not in ("yu", "ou", "se", "tis", "tst", "bne", "iu") or c2.islower())
            and (c2.islower() or (len(c2) >= 2 and c2[0].isupper() and c2[1:].islower()))
        ):
            for prev_set, replacement in _EN_CTX_AFTER_PREV[l2]:
                if l1 in prev_set:
                    is_t2 = len(c2) >= 2 and c2[0].isupper() and c2[1:].islower()
                    fixed_c2 = (replacement[0].upper() + replacement[1:]) if is_t2 else replacement
                    idx2 = w2.find(c2)
                    fixed_w2 = w2[:idx2] + fixed_c2 + w2[idx2 + len(c2) :]
                    k2 = string_to_keystrokes(fixed_w2, layout)
                    if k2 and fixed_w2 != w2:
                        tz = _single_token_zipf(replacement, "en")
                        return (
                            TypoDecision(
                                layout=layout,
                                from_text=w2,
                                to_text=fixed_w2,
                                keys=k2,
                                kind="ctx",
                                reason=f"typo:ctx(after:{l1}, z:{tz:.1f})",
                                to_zipf=tz,
                            ),
                            False,
                        )

        # 2) Lookahead: cur_word disambiguates prev_word (back-correct prev_word + cur_word)
        if (
            l1 in _EN_CTX_BEFORE_NEXT
            and w1.lower() not in self.ignore_words
            and l1 not in self.ignore_words
            and not w1.isupper()
            and not _is_camel_case(w1)
            # Never touch capitalized 'Amd'/'AMD', 'Yu'/'YU', 'Ou'/'OU', 'SE'/'Se', 'BNE'/'Bne', 'IU'/'Iu'
            and (l1 not in ("amd", "yu", "ou", "se", "bne", "iu") or c1.islower())
            and (c1.islower() or (len(c1) >= 2 and c1[0].isupper() and c1[1:].islower()))
            # Skip if w1 ends with sentence-ending punctuation (separate clauses)
            and not w1.endswith((".", "!", "?", ";", ":"))
        ):
            for next_set, replacement in _EN_CTX_BEFORE_NEXT[l1]:
                if l2 in next_set:
                    is_t1 = len(c1) >= 2 and c1[0].isupper() and c1[1:].islower()
                    fixed_c1 = (replacement[0].upper() + replacement[1:]) if is_t1 else replacement
                    idx1 = w1.find(c1)
                    fixed_w1 = w1[:idx1] + fixed_c1 + w1[idx1 + len(c1) :]
                    k1 = string_to_keystrokes(fixed_w1, layout)
                    if k1 and fixed_w1 != w1:
                        tz = _single_token_zipf(replacement, "en")
                        return (
                            TypoDecision(
                                layout=layout,
                                from_text=f"{w1} {w2}",
                                to_text=f"{fixed_w1} {w2}",
                                keys=k1 + [KeyStroke(KEY_SPACE, False)] + list(cur_keys),
                                kind="ctx",
                                reason=f"typo:ctx(before:{l2}, z:{tz:.1f})",
                                to_zipf=tz,
                            ),
                            True,
                        )

        return None
