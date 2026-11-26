# ModelCraft 3.3 — Algorithm reasoning + learner support

- Expanded model recommendations to cover **all compatible algorithms** with reasons, alternatives and cautions. Ranking remains heuristic; final model selection still uses training-fold cross-validation.
- Added **Help & Feedback** page and navigation item. Learners can request clearer explanations, suggest features or report bugs.
- Added an email composer (`mailto:`) that opens the user's mail client instead of pretending to send mail directly.
- Support email configured by owner using `MODELCRAFT_SUPPORT_EMAIL` (server environment or private Streamlit secrets); intentionally no made-up email is supplied.
- Included a safe private secrets template and regression tests for route integration, algorithm coverage, email input and mailto URLs.
- Existing model training, learning, themes, navigation, logo and export remain unchanged.

## Verification note

The automated tests and ZIP integrity checks run in this development environment. Real browser testing of the user's chosen mail client, theme styling and navigation should still be performed before sharing a public deployment.
