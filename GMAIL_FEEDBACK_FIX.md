# ModelCraft Gmail feedback fix (3.3.1)

The previous **Open email app** link used a `mailto:` URL, which asks the browser/OS to open the registered default email handler. Some Windows installations open Google Chrome without creating a Gmail draft.

The Help & Feedback page now offers:

1. **Compose in Gmail** — direct HTTPS Gmail compose URL, with recipient, subject and message URL-encoded. Opens in a new browser tab. Requires the learner to be signed in to Gmail; Google sign-in may appear first.
2. **Open email app (Outlook or default)** — original mailto fallback for desktop clients.

Neither option sends email automatically. Learners must review the draft and press Send. Support recipient is read from `MODELCRAFT_SUPPORT_EMAIL` in `.streamlit/secrets.toml` or server environment; no address is hardcoded.

## Update your existing project (no reinstall)

Replace `core/support.py` and `screens/feedback.py` with the two matching files from the small patch ZIP. Keep `.streamlit/secrets.toml` unchanged. Save, then restart Streamlit and test **Help & Feedback → Prepare email → Compose in Gmail**.

## Caveat

A Gmail compose URL only targets Gmail. People using Outlook or another mail client can use the second link. A web login prompt is normal when not signed into Gmail.
