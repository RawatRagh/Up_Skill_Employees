"""Minimal compatibility shim for packages that only need get_distribution()."""

from importlib.metadata import version, PackageNotFoundError


class _Distribution:
    def __init__(self, package_name: str):
        try:
            self.version = version(package_name)
        except PackageNotFoundError:
            self.version = "0.0.0"


def get_distribution(package_name: str) -> _Distribution:
    return _Distribution(package_name)
