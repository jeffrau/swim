"""Keep old Python calls readable while exposing the current signatures."""
from functools import wraps


def rename(options, names):
    """Translate a private copy of keyword arguments, rejecting ambiguous calls."""
    for old, new in names.items():
        if old in options:
            if new in options:
                raise TypeError(f"Supply either {new} or {old}, not both")
            options[new] = options.pop(old)
    return options


def aliases(**names):
    def decorate(function):
        @wraps(function)
        def call(*args, **kwargs):
            return function(*args, **rename(kwargs, names))
        return call
    return decorate
