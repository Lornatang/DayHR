# -*- coding: utf-8 -*-
"""Regression tests for the published DayHR defect fixes."""
import importlib.util
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np
import requests


REPO_ROOT = Path(__file__).resolve().parents[1]
RESNET_SRC = (REPO_ROOT / 'Python' / 'AI-ToolBox' / 'computer_vision' /
               'image_classification_tf' / 'resnet50_slim_demo1' / 'src')
DOWNLOAD_TOOL = (REPO_ROOT / 'Python' / 'AI-ToolBox' / 'preprocess ToolBox' /
                 'batch_download_img_tool' / 'download_img_tool.py')
DANBOORU_GRABBER = (REPO_ROOT / 'Python' / 'AI-ToolBox' / 'preprocess ToolBox' /
                    'web_crawler_demo' / 'danbooru_crawler' / 'grabber.py')


def load_download_tool():
    spec = importlib.util.spec_from_file_location('download_img_tool_under_test', DOWNLOAD_TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeResponse:
    def __init__(self, status_code=200, content=b'', content_type='image/jpeg'):
        self.status_code = status_code
        self.content = content
        self.headers = {'Content-Type': content_type} if content_type is not None else {}
        self.raise_for_status_called = False

    def raise_for_status(self):
        self.raise_for_status_called = True
        if self.status_code >= 400:
            raise requests.HTTPError('{} error'.format(self.status_code), response=self)

    def iter_content(self, chunk_size=128):
        for start in range(0, len(self.content), chunk_size):
            yield self.content[start:start + chunk_size]


def png_bytes():
    ok, encoded = cv2.imencode('.png', np.zeros((8, 8, 3), dtype=np.uint8))
    assert ok
    return encoded.tobytes()


class TestPython3Syntax(unittest.TestCase):
    def test_convert_tf_record_compiles_under_python3(self):
        path = RESNET_SRC / 'convert_tf_record.py'
        compile(path.read_bytes(), str(path), 'exec')

    def test_recall_precision_test_compiles_under_python3(self):
        path = RESNET_SRC / 'recall_precision_test.py'
        compile(path.read_bytes(), str(path), 'exec')

    def test_danbooru_grabber_compiles_under_python3(self):
        compile(DANBOORU_GRABBER.read_bytes(), str(DANBOORU_GRABBER), 'exec')


class TestDownloadImage(unittest.TestCase):
    def setUp(self):
        self.tool = load_download_tool()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.save_dir = Path(self.tmp.name)
        self.url = 'https://example.test/images/cat.jpg'
        self.target = self.save_dir / 'cat.jpg'

    def test_http_404_raises_and_writes_nothing(self):
        response = FakeResponse(status_code=404, content=b'<html>Not Found</html>',
                                content_type='text/html')
        with mock.patch.object(self.tool.requests, 'get', return_value=response):
            with self.assertRaises(requests.HTTPError):
                self.tool._get_img_by_url(self.url, str(self.save_dir))
        self.assertTrue(response.raise_for_status_called)
        self.assertEqual(list(self.save_dir.iterdir()), [])

    def test_http_500_raises_and_writes_nothing(self):
        response = FakeResponse(status_code=500, content=b'<html>Boom</html>',
                                content_type='text/html')
        with mock.patch.object(self.tool.requests, 'get', return_value=response):
            with self.assertRaises(requests.HTTPError):
                self.tool._get_img_by_url(self.url, str(self.save_dir))
        self.assertTrue(response.raise_for_status_called)
        self.assertEqual(list(self.save_dir.iterdir()), [])

    def test_non_image_content_type_is_rejected(self):
        response = FakeResponse(content=b'<html>login</html>', content_type='text/html')
        with mock.patch.object(self.tool.requests, 'get', return_value=response):
            with self.assertRaises(ValueError):
                self.tool._get_img_by_url(self.url, str(self.save_dir))
        self.assertTrue(response.raise_for_status_called)
        self.assertEqual(list(self.save_dir.iterdir()), [])

    def test_undecodable_image_bytes_are_rejected(self):
        response = FakeResponse(content=b'not really a jpeg', content_type='image/jpeg')
        with mock.patch.object(self.tool.requests, 'get', return_value=response):
            with self.assertRaises(ValueError):
                self.tool._get_img_by_url(self.url, str(self.save_dir))
        self.assertEqual(list(self.save_dir.iterdir()), [])

    def test_invalid_response_does_not_overwrite_existing_image(self):
        self.target.write_bytes(b'original image bytes')
        response = FakeResponse(status_code=403, content=b'forbidden', content_type='text/html')
        with mock.patch.object(self.tool.requests, 'get', return_value=response):
            with self.assertRaises(requests.HTTPError):
                self.tool._get_img_by_url(self.url, str(self.save_dir))
        self.assertEqual(self.target.read_bytes(), b'original image bytes')
        self.assertEqual([p.name for p in self.save_dir.iterdir()], ['cat.jpg'])

    def test_valid_image_is_checked_then_saved_without_temp_files(self):
        body = png_bytes()
        response = FakeResponse(content=body, content_type='image/png')
        with mock.patch.object(self.tool.requests, 'get', return_value=response) as get:
            self.tool._get_img_by_url(self.url, str(self.save_dir))
        get.assert_called_once_with(self.url, timeout=1)
        self.assertTrue(response.raise_for_status_called)
        self.assertEqual(self.target.read_bytes(), body)
        self.assertEqual([p.name for p in self.save_dir.iterdir()], ['cat.jpg'])

    def test_write_failure_leaves_no_target_or_temp_file(self):
        body = png_bytes()
        response = FakeResponse(content=body, content_type='image/png')
        with mock.patch.object(self.tool.requests, 'get', return_value=response):
            with mock.patch.object(self.tool.os, 'replace', side_effect=OSError('disk full')):
                with self.assertRaises(OSError):
                    self.tool._get_img_by_url(self.url, str(self.save_dir))
        self.assertEqual(list(self.save_dir.iterdir()), [])


if __name__ == '__main__':
    unittest.main()
