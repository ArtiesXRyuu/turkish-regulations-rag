"""Opt-in acquisition policy. No live resolver or HTTP transport is configured."""

import hashlib
import ipaddress
import re
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Protocol
from urllib.parse import unquote, urljoin, urlsplit, urlunsplit

from .document_input import LimitExceeded, Limits
from .document_parsers import MEDIA, validate_format


def normalize_url(url: str, hosts: tuple[str, ...]) -> str:
    if not isinstance(url, str) or re.search(r"[\s\\\x00-\x1f\x7f]", url):
        raise ValueError("Invalid source URL")
    parsed = urlsplit(url)
    if (parsed.scheme != "https" or parsed.hostname not in hosts or parsed.username is not None
            or parsed.password is not None or parsed.port not in (None, 443) or parsed.fragment):
        raise ValueError("Source URL is outside the HTTPS policy")
    path = parsed.path or "/"
    decoded = unquote(path)
    if (re.search(r"[\\\x00-\x1f\x7f]", decoded) or any(part in {".", ".."} for part in decoded.split("/"))
            or re.search(r"%(?:2f|5c|25)", path, re.I)):
        raise ValueError("Unsafe URL path")
    return urlunsplit(("https", parsed.hostname, path, parsed.query, ""))


def public_addresses(values: Iterable[str]) -> tuple[str, ...]:
    addresses = set()
    for value in values:
        if "%" in value:
            raise ValueError("Scoped address is forbidden")
        addr = ipaddress.ip_address(value)
        if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped:
            addr = addr.ipv4_mapped
        if (not addr.is_global or addr.is_multicast or addr.is_reserved or addr.is_loopback
                or addr.is_private or addr.is_link_local or addr.is_unspecified):
            raise ValueError("Unsafe DNS result")
        if isinstance(addr, ipaddress.IPv6Address) and (
            addr.sixtofour or addr.teredo or addr in ipaddress.ip_network("64:ff9b::/96")
            or addr in ipaddress.ip_network("64:ff9b:1::/48")
        ):
            raise ValueError("IPv6 transition address is forbidden")
        addresses.add(str(addr))
    if not addresses:
        raise ValueError("No verified DNS results")
    return tuple(sorted(addresses))


class Response(Protocol):
    status: int
    headers: dict[str, str]
    peer_ip: str

    def chunks(self, size: int) -> Iterable[bytes]: ...
    def close(self) -> None: ...


class PinnedTransport(Protocol):
    def get(self, url: str, *, ip: str, connect_timeout: float, read_timeout: float) -> Response:
        """Connect to ip without resolving again. Verify TLS for the URL hostname."""


@dataclass(frozen=True, slots=True)
class Download:
    url: str
    filename: str
    sha256: str
    data: bytes


def acquire(url: str, hosts: tuple[str, ...], limits: Limits, *, enabled: bool = False,
            resolver: Callable[[str], Iterable[str]] | None = None,
            transport: PinnedTransport | None = None, redirects: int = 3) -> Download:
    if not enabled or resolver is None or transport is None:
        raise ValueError("Acquisition is disabled without explicit opt-in and a pinned transport")
    if type(redirects) is not int or not 0 <= redirects <= 5:
        raise ValueError("Invalid redirect limit")
    current = url
    for hop in range(redirects + 1):
        current = normalize_url(current, hosts)
        parsed = urlsplit(current)
        pinned = public_addresses(resolver(parsed.hostname))[0]
        response = transport.get(current, ip=pinned, connect_timeout=5, read_timeout=10)
        try:
            if public_addresses((response.peer_ip,)) != (pinned,):
                raise ValueError("Connected address differs from verified address")
            headers = {name.lower(): value for name, value in response.headers.items()}
            if response.status in {301, 302, 303, 307, 308}:
                if hop == redirects or not headers.get("location"):
                    raise ValueError("Invalid or excessive redirect")
                current = urljoin(current, headers["location"])
                continue
            if response.status != 200 or headers.get("content-encoding", "identity").lower() != "identity":
                raise ValueError("Unsupported response")
            extension = parsed.path.rsplit(".", 1)[-1].lower()
            if extension not in {"pdf", "docx", "xlsx"} or headers.get("content-type", "").split(";")[0].strip().lower() != MEDIA[extension]:
                raise ValueError("Unexpected document media type")
            length = headers.get("content-length")
            if length is not None and not re.fullmatch(r"[0-9]{1,12}", length):
                raise ValueError("Invalid Content-Length")
            if length is not None and int(length) > limits.file_bytes:
                raise LimitExceeded("Content-Length exceeds the limit")
            buffer = bytearray()
            for chunk in response.chunks(65536):
                if not chunk or len(buffer) + len(chunk) > limits.file_bytes:
                    raise LimitExceeded("Invalid or excessive response stream")
                buffer.extend(chunk)
            if not buffer or (length is not None and len(buffer) != int(length)):
                raise ValueError("Incomplete response")
            data = bytes(buffer)
            validate_format(data, extension, limits)
            sha256 = hashlib.sha256(data).hexdigest()
            return Download(current, f"{sha256}.{extension}", sha256, data)
        finally:
            response.close()
    raise ValueError("Redirect limit exceeded")
