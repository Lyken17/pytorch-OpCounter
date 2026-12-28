from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("thop")
except PackageNotFoundError:
    # Importing an uninstalled source checkout.
    __version__ = "0+unknown"
