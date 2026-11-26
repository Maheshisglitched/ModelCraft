"""Navigation and workflow contracts; no Streamlit state is stored in widget keys."""

PAGES = (
    "Home", "Build Model", "Learning Hub", "Concept Playground",
    "Experiments", "Export & Deploy", "Help & Feedback", "Settings",
)

STEPS = (
    ("Upload", "Load a dataset or use a sample"),
    ("Explore", "Understand columns and distributions"),
    ("Data Quality", "Investigate missing values and warnings"),
    ("Prepare", "Set the target, features and transformations"),
    ("Train", "Fit and compare on validation data"),
    ("Evaluate", "Interpret final test performance"),
    ("Predict", "Use the fitted model on new examples"),
    ("Export", "Download a deployable prediction app"),
)

def can_enter(step: int, has_dataset: bool, has_config: bool, has_model: bool) -> bool:
    if not 0 <= step < len(STEPS):
        return False
    if step == 0:
        return True
    if step <= 3:
        return has_dataset
    if step == 4:
        return has_dataset and has_config
    return has_dataset and has_config and has_model


def maximum_step(has_dataset: bool, has_config: bool, has_model: bool) -> int:
    return max(i for i in range(len(STEPS)) if can_enter(i, has_dataset, has_config, has_model))
