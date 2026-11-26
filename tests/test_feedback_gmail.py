from urllib.parse import urlsplit, parse_qs
import pytest
from core import support
from pathlib import Path

def test_gmail_compose_direct_url_encodes_draft():
    subject, body = support.draft_message('Feature suggestion', 'Explain F1-score better & show examples!', 'learner@example.com')
    url = support.gmail_compose_link('teacher@example.com', subject, body)
    parsed = urlsplit(url)
    assert parsed.scheme == 'https' and parsed.netloc == 'mail.google.com' and parsed.path == '/mail/'
    fields = parse_qs(parsed.query)
    assert fields['view'] == ['cm']
    assert fields['fs'] == ['1']
    assert fields['to'] == ['teacher@example.com']
    assert fields['su'] == [subject]
    assert fields['body'] == [body]

def test_gmail_rejects_invalid_address():
    with pytest.raises(ValueError):
        support.gmail_compose_link('bad\r\n@example.com', 'Test', 'Hello')

def test_both_open_methods_are_present():
    text = (Path(__file__).resolve().parents[1]/'screens'/'feedback.py').read_text(encoding='utf-8')
    assert 'Compose in Gmail' in text
    assert 'Open email app' in text
    assert 'gmail_compose_link' in text
    assert 'mailto_link' in text
