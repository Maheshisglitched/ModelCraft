"""Safe loading and simple dataset introspection."""
from mlstudio.data_manager import SAMPLES, load_sample, load_uploaded, dataset_fingerprint, DatasetError

MAX_UPLOAD_MB = 20
MAX_PREDICTION_ROWS = 20000


def load_upload(upload):
    return load_uploaded(upload.getvalue(), upload.name, max_mb=MAX_UPLOAD_MB)
