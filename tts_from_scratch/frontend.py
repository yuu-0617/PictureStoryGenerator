"""Japanese text normalization, OpenJTalk phonemization, and vocabulary I/O."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import re
from typing import Iterable, Iterator, Mapping, Sequence
import unicodedata


PAD_TOKEN = "<pad>"
UNK_TOKEN = "<unk>"
BOS_TOKEN = "<bos>"
EOS_TOKEN = "<eos>"
SPECIAL_TOKENS: tuple[str, ...] = (PAD_TOKEN, UNK_TOKEN, BOS_TOKEN, EOS_TOKEN)


class FrontendError(ValueError):
    """Raised for invalid text, phonemizer output, or vocabulary files."""


_WHITESPACE_RE = re.compile(r" +")


def normalize_text(text: str) -> str:
    """Normalize Japanese text while retaining punctuation for OpenJTalk.

    NFKC normalization makes full-width ASCII/numerals consistent.  Unicode
    whitespace is collapsed to one ASCII space and invisible control characters
    are removed.
    """

    if not isinstance(text, str):
        raise FrontendError(f"text must be a string, got {type(text).__name__}")
    normalized = unicodedata.normalize("NFKC", text)
    characters: list[str] = []
    for character in normalized:
        if character.isspace():
            characters.append(" ")
        elif unicodedata.category(character).startswith("C"):
            continue
        else:
            characters.append(character)
    normalized = _WHITESPACE_RE.sub(" ", "".join(characters)).strip()
    if not normalized:
        raise FrontendError("text is empty after normalization")
    return normalized


def _load_pyopenjtalk():
    try:
        import pyopenjtalk  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "pyopenjtalk is required for Japanese phonemization; "
            "install it with `python -m pip install pyopenjtalk`"
        ) from exc
    return pyopenjtalk


def phonemize(text: str) -> list[str]:
    """Convert Japanese text to OpenJTalk phoneme tokens."""

    normalized = normalize_text(text)
    pyopenjtalk = _load_pyopenjtalk()
    try:
        output = pyopenjtalk.g2p(normalized, kana=False)
    except Exception as exc:  # pyopenjtalk exposes implementation-specific errors
        raise FrontendError(f"OpenJTalk failed to phonemize {normalized!r}: {exc}") from exc
    if not isinstance(output, str):
        raise FrontendError(f"OpenJTalk returned an unexpected value: {output!r}")
    tokens = output.split()
    if not tokens:
        raise FrontendError(f"OpenJTalk produced no phonemes for {normalized!r}")
    for token in tokens:
        if not token or any(character.isspace() for character in token):
            raise FrontendError(f"OpenJTalk produced an invalid phoneme token: {token!r}")
    return tokens


# A descriptive alias used in the walkthrough.
text_to_phonemes = phonemize


class Vocabulary:
    """Immutable token ordering plus convenient encode/decode methods."""

    FORMAT_VERSION = 1

    def __init__(self, tokens: Sequence[str]) -> None:
        if isinstance(tokens, (str, bytes)):
            raise FrontendError("vocabulary tokens must be a sequence, not a string")
        normalized_tokens = tuple(tokens)
        if len(normalized_tokens) < len(SPECIAL_TOKENS):
            raise FrontendError("vocabulary is missing required special tokens")
        if normalized_tokens[: len(SPECIAL_TOKENS)] != SPECIAL_TOKENS:
            raise FrontendError(
                "the first vocabulary tokens must be " + ", ".join(SPECIAL_TOKENS)
            )
        seen: set[str] = set()
        for index, token in enumerate(normalized_tokens):
            if not isinstance(token, str) or not token:
                raise FrontendError(f"vocabulary token {index} must be a non-empty string")
            if any(character.isspace() for character in token):
                raise FrontendError(f"vocabulary token must not contain whitespace: {token!r}")
            if token in seen:
                raise FrontendError(f"duplicate vocabulary token: {token!r}")
            seen.add(token)
        self.id_to_token: tuple[str, ...] = normalized_tokens
        self.token_to_id: dict[str, int] = {
            token: index for index, token in enumerate(normalized_tokens)
        }

    def __len__(self) -> int:
        return len(self.id_to_token)

    def __iter__(self) -> Iterator[str]:
        return iter(self.id_to_token)

    def __contains__(self, token: object) -> bool:
        return token in self.token_to_id

    @property
    def pad_id(self) -> int:
        return self.token_to_id[PAD_TOKEN]

    @property
    def unk_id(self) -> int:
        return self.token_to_id[UNK_TOKEN]

    @property
    def bos_id(self) -> int:
        return self.token_to_id[BOS_TOKEN]

    @property
    def eos_id(self) -> int:
        return self.token_to_id[EOS_TOKEN]

    def encode(
        self,
        tokens: Sequence[str],
        *,
        add_bos: bool = True,
        add_eos: bool = True,
        add_bos_eos: bool | None = None,
    ) -> list[int]:
        """Map tokens to ids, replacing unseen tokens with ``<unk>``."""

        if isinstance(tokens, (str, bytes)):
            raise FrontendError("encode expects phoneme tokens, not a plain string")
        if add_bos_eos is not None:
            if not isinstance(add_bos_eos, bool):
                raise FrontendError("add_bos_eos must be a boolean")
            add_bos = add_bos_eos
            add_eos = add_bos_eos
        result: list[int] = []
        if add_bos:
            result.append(self.bos_id)
        for token in tokens:
            if not isinstance(token, str):
                raise FrontendError(f"token must be a string, got {token!r}")
            result.append(self.token_to_id.get(token, self.unk_id))
        if add_eos:
            result.append(self.eos_id)
        return result

    def decode(self, ids: Iterable[int], *, skip_special: bool = True) -> list[str]:
        """Map ids back to tokens with bounds checking."""

        result: list[str] = []
        for token_id in ids:
            if isinstance(token_id, bool) or not isinstance(token_id, int):
                raise FrontendError(f"token id must be an integer, got {token_id!r}")
            if token_id < 0 or token_id >= len(self):
                raise FrontendError(f"token id is outside vocabulary: {token_id}")
            token = self.id_to_token[token_id]
            if skip_special and token in SPECIAL_TOKENS:
                continue
            result.append(token)
        return result

    def to_dict(self) -> dict[str, object]:
        return {
            "format_version": self.FORMAT_VERSION,
            "tokens": list(self.id_to_token),
            "special_tokens": {
                "pad": PAD_TOKEN,
                "unk": UNK_TOKEN,
                "bos": BOS_TOKEN,
                "eos": EOS_TOKEN,
            },
        }

    def save(self, path: str | Path) -> None:
        output = Path(path)
        output.parent.mkdir(parents=True, exist_ok=True)
        temporary = output.with_name(output.name + ".tmp")
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                json.dump(self.to_dict(), handle, ensure_ascii=False, indent=2)
                handle.write("\n")
            temporary.replace(output)
        except OSError as exc:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise FrontendError(f"could not save vocabulary {output}: {exc}") from exc

    @classmethod
    def load(cls, path: str | Path) -> "Vocabulary":
        source = Path(path)
        try:
            with source.open("r", encoding="utf-8-sig") as handle:
                raw = json.load(handle)
        except FileNotFoundError as exc:
            raise FrontendError(f"vocabulary file does not exist: {source}") from exc
        except json.JSONDecodeError as exc:
            raise FrontendError(
                f"invalid vocabulary JSON at line {exc.lineno}, column {exc.colno}: {exc.msg}"
            ) from exc
        except OSError as exc:
            raise FrontendError(f"could not read vocabulary {source}: {exc}") from exc
        if isinstance(raw, list):
            tokens = raw
        elif isinstance(raw, Mapping):
            version = raw.get("format_version", cls.FORMAT_VERSION)
            if version != cls.FORMAT_VERSION:
                raise FrontendError(
                    f"unsupported vocabulary format_version {version!r}; expected {cls.FORMAT_VERSION}"
                )
            tokens = raw.get("tokens")
        else:
            tokens = None
        if not isinstance(tokens, list):
            raise FrontendError("vocabulary JSON must contain a 'tokens' array")
        return cls(tokens)

    @classmethod
    def build(
        cls,
        sequences: Iterable[Sequence[str]],
        *,
        min_frequency: int = 1,
    ) -> "Vocabulary":
        """Build a deterministic vocabulary ordered by frequency then token."""

        if isinstance(min_frequency, bool) or not isinstance(min_frequency, int) or min_frequency < 1:
            raise FrontendError("min_frequency must be a positive integer")
        counts: Counter[str] = Counter()
        for sequence in sequences:
            if isinstance(sequence, (str, bytes)):
                raise FrontendError("vocabulary sequences must contain token sequences")
            for token in sequence:
                if not isinstance(token, str) or not token:
                    raise FrontendError(f"invalid token while building vocabulary: {token!r}")
                if token not in SPECIAL_TOKENS:
                    counts[token] += 1
        ordinary = sorted(
            (token for token, count in counts.items() if count >= min_frequency),
            key=lambda token: (-counts[token], token),
        )
        if not ordinary:
            raise FrontendError("cannot build a vocabulary from zero phoneme tokens")
        return cls((*SPECIAL_TOKENS, *ordinary))


class JapaneseFrontend:
    """Small stateful wrapper used by preparation and inference."""

    def __init__(self, vocabulary: Vocabulary | None = None) -> None:
        self.vocabulary = vocabulary

    def normalize(self, text: str) -> str:
        return normalize_text(text)

    def phonemize(self, text: str) -> list[str]:
        return phonemize(text)

    def encode(
        self,
        text: str,
        *,
        add_bos: bool = True,
        add_eos: bool = True,
    ) -> list[int]:
        if self.vocabulary is None:
            raise FrontendError("a Vocabulary is required to encode text")
        return self.vocabulary.encode(
            self.phonemize(text), add_bos=add_bos, add_eos=add_eos
        )


__all__ = [
    "BOS_TOKEN",
    "EOS_TOKEN",
    "FrontendError",
    "JapaneseFrontend",
    "PAD_TOKEN",
    "SPECIAL_TOKENS",
    "UNK_TOKEN",
    "Vocabulary",
    "normalize_text",
    "phonemize",
    "text_to_phonemes",
]
