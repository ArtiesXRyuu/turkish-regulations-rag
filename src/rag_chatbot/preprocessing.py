"""Conservative Unicode cleanup and Turkish article heading detection."""

import re
import unicodedata

ARTICLE = re.compile(r"^[ \t]*[Mm][Aa][Dd][Dd][Ee][ \t]+([0-9]+(?:/[A-Za-zÇĞİÖŞÜçğıöşü]+)?)(?=[ \t:–—.)-]|$)", re.MULTILINE)


def normalize(text: str) -> str:
    if not isinstance(text, str):
        raise TypeError("Expected text")
    text = unicodedata.normalize("NFKC", text.replace("\r\n", "\n").replace("\r", "\n"))
    text = "\n".join(re.sub(r"[^\S\n]+", " ", line).strip() for line in text.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def article_headings(text: str) -> tuple[tuple[int, str], ...]:
    return tuple((match.start(), match[1]) for match in ARTICLE.finditer(text))
