# Connecting ModelCraft to your email

The ModelCraft Help & Feedback screen is built and visible in the sidebar, but **you must configure a real contact address** before visitors can send feedback to you. No address is bundled.

## Local Windows installation (Streamlit)

1. Open your extracted ModelCraft project in VS Code.
2. In `.streamlit`, copy `secrets.toml.example` and name the copy `secrets.toml`.
3. Edit the value:

```toml
MODELCRAFT_SUPPORT_EMAIL = "your_real_email@example.com"
```

4. Replace the placeholder with **an email address you own**.
5. Restart: `python -m streamlit run app.py`.
6. Open **Help & Feedback**. Write a sample feature suggestion, click **Prepare email**, then **Open email app with this message**. Verify that your email program prepares a draft addressed to you. You still need to click **Send** in your email program.

The secrets file is excluded by `.gitignore`; do not commit your private config to GitHub. The support address will be visible to visitors once configured, because they need it to contact you. A separate public support inbox is recommended.

## Streamlit Community Cloud

Open your app's settings / secrets configuration and add:

```toml
MODELCRAFT_SUPPORT_EMAIL = "your_real_email@example.com"
```

Save and restart the deployment. If no address is configured, users can prepare and copy the message, but the application will not display a send link.

## Important limitations

- ModelCraft uses a **mailto link**, not an email-sending API. Nothing is sent without the learner choosing to send in an email client.
- Some visitors may not have a configured email program. In that case, they can copy the message and send it through their webmail.
- No automatic ticket numbers, CRM integration, moderation or persistent feedback database is included.
- Don't ask users to share passwords, private datasets or confidential personal information.
