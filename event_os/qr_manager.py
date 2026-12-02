"""Signed QR tokens, optional QR image rendering, and PDF badges.

Token format: EOS1|<reg_id>|<event_id>|<HMAC-SHA256 prefix>.
The HMAC secret comes from EVENT_OS_SECRET; the default is for local demos only.
Image rendering needs the `qrcode` (or `segno`) package. Without either, callers show the
token text instead, and the check-in flow still works by typing or pasting the token.
"""
from __future__ import annotations

import hashlib
import hmac
import io
import os

DEFAULT_SECRET = "dev-only-secret-change-me"


def _secret() -> bytes:
    return os.environ.get("EVENT_OS_SECRET", DEFAULT_SECRET).encode()


def _sig(payload: str) -> str:
    return hmac.new(_secret(), payload.encode(), hashlib.sha256).hexdigest()[:16]


def make_token(reg_id: int, event_id: str) -> str:
    payload = f"EOS1|{int(reg_id)}|{event_id}"
    return f"{payload}|{_sig(payload)}"


def verify_token(token: str) -> tuple[int, str]:
    parts = str(token or "").strip().split("|")
    if len(parts) != 4 or parts[0] != "EOS1":
        raise ValueError("This QR code is not recognised.")
    if not hmac.compare_digest(_sig("|".join(parts[:3])), parts[3]):
        raise ValueError("This QR code failed verification and may have been altered.")
    try:
        return int(parts[1]), parts[2]
    except ValueError:
        raise ValueError("This QR code is not recognised.")


def render_qr_png(token: str) -> bytes | None:
    """PNG bytes for the token, or None when no QR library is installed."""
    try:
        import qrcode
        buf = io.BytesIO()
        qrcode.make(token).save(buf, format="PNG")
        return buf.getvalue()
    except ImportError:
        pass
    try:
        import segno
        buf = io.BytesIO()
        segno.make(token).save(buf, kind="png", scale=6)
        return buf.getvalue()
    except ImportError:
        return None


def badge_pdf(badge: dict) -> bytes:
    """A6 badge PDF with name, company, ticket and the scannable token text."""
    from reportlab.lib.pagesizes import A6
    from reportlab.pdfgen import canvas

    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A6)
    w, h = A6
    c.setFillColorRGB(0.11, 0.23, 0.42)
    c.rect(0, h - 40, w, 40, fill=1, stroke=0)
    c.setFillColorRGB(1, 1, 1)
    c.setFont("Helvetica-Bold", 11)
    c.drawString(14, h - 26, badge.get("event_title", "Event")[:40])
    c.setFillColorRGB(0.1, 0.1, 0.1)
    c.setFont("Helvetica-Bold", 18)
    c.drawString(14, h - 80, str(badge.get("name", ""))[:28])
    c.setFont("Helvetica", 11)
    c.drawString(14, h - 100, f"{badge.get('role', '')} · {badge.get('company', '')}"[:44])
    c.drawString(14, h - 118, f"Ticket: {badge.get('ticket', '')}")
    c.setFont("Courier", 7)
    c.drawString(14, 40, str(badge.get("token", ""))[:60])
    c.setFont("Helvetica", 7)
    c.drawString(14, 26, "Scan or enter this code at check-in.")
    c.showPage()
    c.save()
    return buf.getvalue()
