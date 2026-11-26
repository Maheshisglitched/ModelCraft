"""Safe, opt-in email-draft preparation; never automatically transmits user text."""
from __future__ import annotations
import os
import re
from urllib.parse import quote, urlencode

EMAIL_PATTERN = re.compile(r"^[A-Z0-9.!#$%&'*+/=?^_`{|}~-]+@[A-Z0-9](?:[A-Z0-9-]*[A-Z0-9])?(?:\.[A-Z0-9](?:[A-Z0-9-]*[A-Z0-9])?)+$", re.IGNORECASE)
CATEGORIES = ('Feature suggestion', 'Question about ML', 'Bug report', 'Accessibility or clarity', 'Other feedback')


def valid_email(address: str) -> bool:
    return bool(address and len(address) <= 254 and EMAIL_PATTERN.fullmatch(address.strip()))


def support_email(secrets=None, environ=None) -> str | None:
    """Read maintainer-configured destination; never invent a contact address."""
    env = environ if environ is not None else os.environ
    value = str(env.get('MODELCRAFT_SUPPORT_EMAIL', '')).strip()
    if not value and secrets is not None:
        try:
            value = str(secrets.get('MODELCRAFT_SUPPORT_EMAIL', '')).strip()
        except Exception:  # Streamlit raises a custom exception when no secrets file exists
            value = ''
    return value if valid_email(value) else None


def draft_message(category: str, message: str, reply_email: str = '') -> tuple[str, str]:
    """Return subject/body only; no automatic delivery or app-side persistence."""
    if category not in CATEGORIES:
        raise ValueError('Please choose a feedback category.')
    clean = message.strip()
    if not 10 <= len(clean) <= 1500:
        raise ValueError('Please enter between 10 and 1,500 characters.')
    reply_email = reply_email.strip()
    if reply_email and not valid_email(reply_email):
        raise ValueError('Please enter a valid reply email or leave it blank.')
    subject = f'ModelCraft feedback: {category}'
    body = f'Category: {category}\n\nMessage:\n{clean}\n\n'
    body += 'Reply email: ' + (reply_email or '(not supplied)')
    body += '\n\nSent from the ModelCraft Help & Feedback screen.'
    return subject, body


def mailto_link(recipient: str, subject: str, body: str) -> str:
    """Create a URL that opens the user's email client; it does not send mail."""
    if not valid_email(recipient):
        raise ValueError('A valid recipient email must be configured.')
    return f'mailto:{recipient.strip()}?subject={quote(subject, safe="")}&body={quote(body, safe="")}'


def gmail_compose_link(recipient: str, subject: str, body: str) -> str:
    """Build an HTTPS Gmail compose URL; never sends email automatically."""
    if not valid_email(recipient):
        raise ValueError('A valid recipient email must be configured.')
    query = urlencode({
        'view': 'cm',
        'fs': '1',
        'to': recipient.strip(),
        'su': subject,
        'body': body,
    })
    return 'https://mail.google.com/mail/?' + query
