"""
Copyright (c) 2026 Analog Devices, Inc. All Rights Reserved.
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    https://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.

Unit tests for ``utils`` module.
"""

# Disabled for tests as interfaces implemented as per UML spec
# pylint: disable=too-few-public-methods

# Disabling to allow unit testing of Interfaces
# pylint: disable=abstract-class-instantiated

from unittest.mock import Mock, patch, MagicMock

import pytest
import numpy as np

from adi_sensors import utils as utils_module  # type: ignore

call_once = utils_module.call_once
deprecated = utils_module.deprecated
omni = utils_module.omni
to_numpy = utils_module.to_numpy
is_newton_backend = utils_module.is_newton_backend
quat_to_wxyz = utils_module.quat_to_wxyz


class TestUtils:
    """Test cases for utility functions."""

    def test_call_once_decorator(self):
        """Test that ``call_once`` decorator works correctly."""

        class TestClass:
            """Class w/ function decorated by ``call_once``."""

            @call_once
            def test_method(self):
                """Function that can only be called once."""
                return "called"

        obj = TestClass()
        assert obj.test_method() == "called"

        with pytest.raises(RuntimeError, match="can only be called once"):
            obj.test_method()

    def test_omni_log_fallback(self, capsys):
        """Test ``omni.log`` fallback when ``omni`` is not available."""
        omni.log.info("test info message")
        omni.log.error("test error message")

        captured = capsys.readouterr()
        assert "test info message" in captured.out
        assert "test error message" in captured.out

    def test_deprecated_decorator(self, capsys):
        """Test ``deprecated`` decorator logs warning and delegates call."""

        class MyClass:
            """Class with deprecated method."""

            @deprecated("Use new_method instead.")
            def old_method(self):
                """Deprecated method."""
                return "result"

        obj = MyClass()

        # first call should log a warning and return normally
        result = obj.old_method()
        assert result == "result"
        captured = capsys.readouterr()
        assert "deprecated" in captured.out.lower()
        assert "Use new_method instead." in captured.out

        # second call on same instance should NOT warn again
        result = obj.old_method()
        assert result == "result"
        captured = capsys.readouterr()
        assert "deprecated" not in captured.out.lower()

    def test_deprecated_decorator_no_reason(self, capsys):
        """Test ``deprecated`` decorator with no reason string."""

        class _DeprecatedHelper:
            """Class with deprecated method."""

            @deprecated()
            def old_method(self):
                """Deprecated method."""
                return "ok"

        obj = _DeprecatedHelper()
        result = obj.old_method()
        assert result == "ok"
        captured = capsys.readouterr()
        assert "deprecated" in captured.out.lower()

    def test_to_numpy_torch_tensor(self):
        """Test ``to_numpy`` with a torch-like tensor (has ``.cpu().numpy()``)."""
        mock_tensor = Mock()
        expected = np.array([1.0, 2.0, 3.0])
        mock_tensor.cpu.return_value.numpy.return_value = expected
        result = to_numpy(mock_tensor)
        np.testing.assert_array_equal(result, expected)

    def test_to_numpy_warp_array(self):
        """Test ``to_numpy`` with a warp-like array (has ``.numpy()`` but no ``.cpu()``)."""
        mock_array = Mock(spec=["numpy"])
        expected = np.array([4.0, 5.0, 6.0])
        mock_array.numpy.return_value = expected
        result = to_numpy(mock_array)
        np.testing.assert_array_equal(result, expected)

    def test_to_numpy_ndarray(self):
        """Test ``to_numpy`` with a plain ``numpy`` array (passthrough)."""
        arr = np.array([7.0, 8.0, 9.0])
        result = to_numpy(arr)
        assert result is arr

    def test_is_newton_backend(self):
        """Test ``is_newton_backend`` returns ``True`` for Newton data."""
        mock_data = Mock()
        mock_data.__backend_name__ = "newton"
        assert is_newton_backend(mock_data) is True

    def test_is_newton_backend_missing_attr(self):
        """Test ``is_newton_backend`` returns ``False`` when attr is missing."""
        mock_data = Mock(spec=[])
        assert is_newton_backend(mock_data) is False

    def test_quat_to_wxyz_physx(self):
        """Test ``quat_to_wxyz`` is a no-op for PhysX backend."""
        quat = np.array([1.0, 0.0, 0.0, 0.0])
        mock_data = Mock(spec=[])
        result = quat_to_wxyz(quat, mock_data)
        np.testing.assert_array_equal(result, quat)

    def test_quat_to_wxyz_newton(self):
        """Test ``quat_to_wxyz`` reorders ``(x,y,z,w)`` -> ``(w,x,y,z)`` for Newton."""
        quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0])
        mock_data = Mock()
        mock_data.__backend_name__ = "newton"
        result = quat_to_wxyz(quat_xyzw, mock_data)
        np.testing.assert_array_equal(result, np.array([1.0, 0.0, 0.0, 0.0]))

    def test_quat_to_wxyz_newton_batch(self):
        """Test ``quat_to_wxyz`` handles batched quaternions for Newton."""
        quat_xyzw = np.array(
            [
                [0.0, 0.0, 0.0, 1.0],
                [1.0, 0.0, 0.0, 0.0],
            ]
        )
        mock_data = Mock()
        mock_data.__backend_name__ = "newton"
        result = quat_to_wxyz(quat_xyzw, mock_data)
        expected = np.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
            ]
        )
        np.testing.assert_array_equal(result, expected)

    def test_to_numpy_warp_array_branch(self):
        """Test ``to_numpy`` uses ``_wp.to_torch`` when warp is available and tensor
        is a ``wp.array``."""

        # mock wp array class so isinstance(tensor, mock_wp.array) works correctly
        class FakeWpArray:  # pylint: disable=too-few-public-methods
            """Stand-in for ``warp.array`` for ``isinstance`` checks."""

        expected = np.array([1.0, 2.0, 3.0])
        mock_wp = MagicMock()
        mock_wp.array = FakeWpArray
        mock_wp.to_torch.return_value.cpu.return_value.numpy.return_value = expected
        mock_array = FakeWpArray()

        with patch.object(utils_module, "_wp", mock_wp):
            result = utils_module.to_numpy(mock_array)

        np.testing.assert_array_equal(result, expected)
        mock_wp.to_torch.assert_called_once_with(mock_array)

    def test_to_numpy_asarray_fallback(self):
        """Test ``to_numpy`` falls back to ``np.asarray`` for plain values with no array API."""

        result = to_numpy(42)
        np.testing.assert_array_equal(result, np.asarray(42))

    def test_quat_to_wxyz_xyzw_convention_non_newton(self):
        """Test ``quat_to_wxyz`` reorders when XYZW convention is active for non-Newton data."""

        quat = np.array([0.0, 0.0, 0.0, 1.0])  # xyzw
        mock_data = Mock(spec=[])  # not Newton backend

        with patch.object(utils_module, "_XYZW_CONVENTION", True):
            result = utils_module.quat_to_wxyz(quat, mock_data)

        np.testing.assert_array_equal(result, np.array([1.0, 0.0, 0.0, 0.0]))
