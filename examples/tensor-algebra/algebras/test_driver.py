"""Tests for the optional PyTorch driver. No implementation of the project."""
import sys
import tempfile
from pathlib import Path
import unittest
import torch
from check_project import invoke, cases, load_module


class TestDriver(unittest.TestCase):
    def test_layout_only(self):
        def change(x):
            x.set_(x.contiguous())
            return x

        x = next(row[1] for row in cases() if row[0] == 'strided')
        with self.assertRaisesRegex(AssertionError, 'layout'):
            invoke(change, (x,), x.clone(), 'negative control')

    def test_empty_storage(self):
        def replace(t):
            other = torch.empty(size, dtype=t.dtype)
            t.set_(other.untyped_storage(), 0, t.shape, t.stride())
            return t

        for size in (0, 1):
            with self.subTest(size=size):
                x = torch.empty((0, 2), dtype=torch.float64)
                with self.assertRaisesRegex(AssertionError, 'storage'):
                    invoke(replace, (x,), x.clone(), 'rebound empty')

    def test_empty_resize(self):
        def resize(t):
            t.untyped_storage().resize_(8)
            return t

        x = torch.empty((0, 2), dtype=torch.float64)
        with self.assertRaisesRegex(AssertionError, 'storage'):
            invoke(resize, (x,), x.clone(), 'resized empty')

    def test_empty_view_unchanged(self):
        x = torch.ones((2, 4), dtype=torch.float64)[:0, 1::2]
        invoke(torch.clone, (x,), x.clone(), 'unchanged empty view')

    def test_postponed_annotations(self):
        name = '_tensor_project_submission'
        original = sys.modules.get(name)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)/'reader.py'
            path.write_text("from __future__ import annotations\nfrom dataclasses import dataclass\n"
                            "@dataclass\nclass Params:\n    n: int = 3\n")
            with load_module(path) as module:
                self.assertIs(sys.modules[name], module)
                self.assertEqual(module.Params().n, 3)
        self.assertIs(sys.modules.get(name), original)
