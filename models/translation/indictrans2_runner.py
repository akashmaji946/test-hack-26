"""
CPU-optimized wrapper for IndicTrans2 (ai4bharat/indictrans2-en-indic-1B)
using CTranslate2 backend for efficient inference.
"""

import logging
from typing import Optional

from core.config import INDICTRANS2_MODEL_PATH

logger = logging.getLogger(__name__)

# Language code mapping for IndicTrans2
LANG_CODE_MAP = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "bn": "ben_Beng",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "mr": "mar_Deva",
    "gu": "guj_Gujr",
    "kn": "kan_Knda",
    "ml": "mal_Mlym",
    "pa": "pan_Guru",
    "or": "ory_Orya",
    "as": "asm_Beng",
    "ur": "urd_Arab",
}

_translator = None
_tokenizer = None


def _load_model():
    """Load IndicTrans2 CTranslate2 model and tokenizer."""
    global _translator, _tokenizer
    if _translator is not None:
        return

    try:
        import ctranslate2
        import sentencepiece as spm
    except ImportError as exc:
        raise ImportError(
            "ctranslate2 and sentencepiece are required for IndicTrans2. "
            "pip install ctranslate2 sentencepiece"
        ) from exc

    logger.info("Loading IndicTrans2 from %s", INDICTRANS2_MODEL_PATH)
    _translator = ctranslate2.Translator(
        INDICTRANS2_MODEL_PATH,
        device="cpu",
        compute_type="int8",
    )
    tokenizer_path = f"{INDICTRANS2_MODEL_PATH}/spm_model.model"
    _tokenizer = spm.SentencePieceProcessor(model_file=tokenizer_path)
    logger.info("IndicTrans2 loaded successfully.")


def translate(text: str, src_lang: str, tgt_lang: str) -> str:
    """
    Translate text between supported languages.

    Parameters
    ----------
    text : str
        Input text to translate.
    src_lang : str
        Source language code (e.g., "en", "hi").
    tgt_lang : str
        Target language code.

    Returns
    -------
    str  Translated text.
    """
    _load_model()

    src_code = LANG_CODE_MAP.get(src_lang)
    tgt_code = LANG_CODE_MAP.get(tgt_lang)
    if not src_code or not tgt_code:
        logger.warning("Unsupported lang pair: %s -> %s, returning original", src_lang, tgt_lang)
        return text

    # Tokenize with SentencePiece
    tokens = _tokenizer.encode(text, out_type=str)

    # Prepend language tags as required by IndicTrans2
    tagged_tokens = [f"__{src_code}__", f"__{tgt_code}__"] + tokens

    results = _translator.translate_batch(
        [tagged_tokens],
        beam_size=4,
        max_decoding_length=512,
    )
    translated_tokens = results[0].hypotheses[0]
    translated_text = _tokenizer.decode(translated_tokens)

    return translated_text


def to_canonical(text: str, src_lang: str = "auto") -> tuple[str, str]:
    """
    Translate to canonical language (English).
    If already English, return as-is.

    Returns
    -------
    (canonical_text, detected_canonical_lang)
    """
    if src_lang == "en" or src_lang == "auto":
        # Simple heuristic: if mostly ASCII, assume English
        if src_lang == "auto":
            ascii_ratio = sum(1 for c in text if ord(c) < 128) / max(len(text), 1)
            if ascii_ratio > 0.8:
                return text, "en"
            # Default to Hindi for Devanagari-heavy text
            src_lang = "hi"
        else:
            return text, "en"

    canonical = translate(text, src_lang=src_lang, tgt_lang="en")
    return canonical, "en"


def from_canonical(text: str, target_lang: str) -> str:
    """Translate from English to the target language."""
    if target_lang == "en":
        return text
    return translate(text, src_lang="en", tgt_lang=target_lang)
