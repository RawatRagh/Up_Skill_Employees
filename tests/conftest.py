import warnings


def pytest_configure(config):
    # Suppress DeprecationWarning about datetime.utcnow() / datetime.datetime.utcnow()
    # originating from third-party packages (e.g., openpyxl) on Python 3.12+
    warnings.filterwarnings(
        "ignore",
        message=r".*datetime\.datetime\.utcnow\(\).*",
        category=DeprecationWarning,
        module=r"openpyxl.*",
    )

    warnings.filterwarnings(
        "ignore",
        message=r".*datetime\.utcnow\(\).*",
        category=DeprecationWarning,
    )
    return None

# Apply broad filters at import time so they take effect before other imports.
# Ignore any DeprecationWarning that mentions utcnow (covers datetime.utcnow
# and datetime.datetime.utcnow occurrences coming from third-party libs).
warnings.filterwarnings("ignore", message=r".*utcnow.*", category=DeprecationWarning)
warnings.filterwarnings("ignore", message=r".*datetime\.utcnow.*", category=DeprecationWarning)
warnings.filterwarnings(
    "ignore", message=r".*datetime\.datetime\.utcnow\(\).*", category=DeprecationWarning
)
