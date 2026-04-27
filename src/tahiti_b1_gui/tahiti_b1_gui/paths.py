"""Re-export :class:`WsPaths` from the retarget package.

The canonical implementation now lives in
``tahiti_b1_retarget.paths`` so CLIs and the GUI share one resolver.
This shim keeps existing GUI imports (``from .paths import WsPaths``)
working.
"""
from tahiti_b1_retarget.paths import WsPaths  # noqa: F401

__all__ = ['WsPaths']
