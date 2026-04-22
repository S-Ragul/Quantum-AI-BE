from __future__ import annotations

import ipaddress
from urllib.parse import urlparse

_BLOCKED_HOSTS = {"localhost", "127.0.0.1", "0.0.0.0", "::1", "::ffff:127.0.0.1"}
_PRIVATE_RANGES = [
    ipaddress.ip_network(r) for r in [
        "10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16",
        "169.254.0.0/16",
        "100.64.0.0/10",
        "fc00::/7",
        "fe80::/10",
    ]
]


def validate_url_safe(url: str) -> None:
    """Raise ValueError if the URL targets a private/internal address (SSRF prevention).

    Checks:
    - Scheme must be http or https
    - Hostname must be present and not in the blocked-host list
    - Literal IP addresses must not be loopback, link-local, multicast, reserved, or private

    Set ENVIRONMENT=development in .env to disable this check for local testing.
    """
    from config.settings import settings
    if settings.ENVIRONMENT == "development":
        return

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError("Only http/https URLs are allowed")
    hostname = (parsed.hostname or "").lower()
    if not hostname:
        raise ValueError("URL must include a valid hostname")
    if hostname in _BLOCKED_HOSTS:
        raise ValueError("Internal/loopback URLs are not allowed")
    try:
        ip = ipaddress.ip_address(hostname)
        if ip.is_loopback or ip.is_link_local or ip.is_multicast or ip.is_reserved:
            raise ValueError("Internal IP addresses are not allowed")
        for net in _PRIVATE_RANGES:
            if ip in net:
                raise ValueError("Private IP ranges are not allowed")
    except ValueError as exc:
        if any(k in str(exc) for k in ("not allowed", "Only http", "must include", "Internal", "Private")):
            raise
