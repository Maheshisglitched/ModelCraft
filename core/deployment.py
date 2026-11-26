"""Model export uses bundled, locally trained artifacts, never untrusted model uploads."""
from mlstudio.deployment import deployable_app_zip
from mlstudio.experiments import make_record
from mlstudio.exports import model_bundle_zip, report_markdown


def deployment_package(model):
    return deployable_app_zip(model)
