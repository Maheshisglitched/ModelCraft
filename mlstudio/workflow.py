"""One coherent navigation order for guided and advanced machine-learning workflows.

This module intentionally has no Streamlit dependency so order and stage gates can
be tested without starting the browser application.
"""

BEGINNER_PAGES = (
    'Start Here', 'Guided ML Lab', 'Learning Hub', 'Concept Playground',
    'Dataset Manager', 'Dataset Doctor', 'Prediction Studio', 'Export Center',
    'Exhibition Case Study',
)
ADVANCED_PAGES = (
    'Start Here', 'Dataset Manager', 'Data Explorer', 'Data Visualization',
    'Dataset Doctor', 'Data Preprocessing', 'Model Training',
    'Model Evaluation', 'Model Comparison', 'Explainable ML',
    'Prediction Studio', 'Export Center', 'Experiment History',
    'Learning Hub', 'Guided ML Lab', 'Concept Playground',
    'Exhibition Case Study', 'Dashboard', 'Settings / About',
)

PAGE_LABELS = {
    'Start Here': '🏠 Start Here · Workflow',
    'Guided ML Lab': '🧭 Guided Builder · 8 steps',
    'Learning Hub': '🎓 Learn ML Basics',
    'Concept Playground': '🧪 Interactive Concepts',
    'Dataset Manager': '01 · Upload Dataset',
    'Data Explorer': '02 · Explore Dataset',
    'Data Visualization': '02b · Visualize Data',
    'Dataset Doctor': '03 · Check Data Quality',
    'Data Preprocessing': '04 · Prepare Features',
    'Model Training': '05 · Train Models',
    'Model Evaluation': '06 · Evaluate Models',
    'Model Comparison': '06b · Compare Models',
    'Explainable ML': '06c · Explain Predictions',
    'Prediction Studio': '07 · Make Predictions',
    'Export Center': '08 · Export & Deploy',
    'Experiment History': '📋 Experiment History',
    'Exhibition Case Study': '🏆 Example Project',
    'Dashboard': '📊 Analytics Dashboard',
    'Settings / About': '⚙️ Settings & About',
}

LAB_STEPS = (
    'Load a dataset', 'Inspect the data', 'Choose target and features',
    'Select an algorithm', 'Train and validate', 'Evaluate results',
    'Make predictions', 'Export and deploy',
)


def model_matches_configuration(model, dataset_fingerprint: str, config, test_size: float, random_state: int) -> bool:
    """A trained model is current only when its data, pipeline and split match.

    Comparing only the target/features incorrectly unlocks the final wizard stages
    after changing e.g. encoding, scaling or the train/test split.
    """
    return (model.dataset_fingerprint == dataset_fingerprint
            and model.config.to_dict() == config.to_dict()
            and model.problem_type == config.problem_type
            and abs(float(model.test_size) - float(test_size)) < 1e-9
            and int(model.random_state) == int(random_state))


def navigation_for(mode: str) -> tuple[str, ...]:
    return BEGINNER_PAGES if mode == 'Beginner' else ADVANCED_PAGES


def lab_step_allowed(step: int, has_dataset: bool, valid_config: bool,
                     algorithm_selected: bool, trained: bool) -> bool:
    """The prerequisite to *enter* each step (step numbering begins at 0)."""
    if step <= 0:
        return True
    if step <= 2:
        return has_dataset
    if step == 3:
        return has_dataset and valid_config
    if step == 4:
        return has_dataset and valid_config and algorithm_selected
    return has_dataset and valid_config and algorithm_selected and trained


def allowed_furthest_step(has_dataset: bool, valid_config: bool,
                          algorithm_selected: bool, trained: bool) -> int:
    return max(i for i in range(len(LAB_STEPS))
               if lab_step_allowed(i, has_dataset, valid_config, algorithm_selected, trained))
