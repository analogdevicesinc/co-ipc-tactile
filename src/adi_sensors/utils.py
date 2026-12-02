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
"""

import numpy as np

try:  # check if warp is availablepre
    import warp as _wp  # type: ignore
except ImportError:
    _wp = None

try:
    # pylint: disable=unused-import
    # check whether articulation data is available
    from isaaclab.assets.articulation.base_articulation_data import (  # type: ignore
        BaseArticulationData,
    )

    _XYZW_CONVENTION = True
except ImportError:
    _XYZW_CONVENTION = False

try:
    #  pylint: disable=unused-import
    import omni.log  # type: ignore

    # trying to import omni for logging
    # unused in this file but used when imported
except ImportError:  # no omni, define placeholders

    class omni:  # pylint: disable=invalid-name, missing-class-docstring, missing-function-docstring, too-few-public-methods
        # pylint warnings disabled as omni.log is just a placeholder if imports
        # are unsucessfull
        class log:
            @staticmethod
            def info(msg):
                print(msg)

            @staticmethod
            def error(msg):
                print(f"\033[1;31m{msg}\033[0m")  # print msg in red

            @staticmethod
            def warn(msg):
                print(f"\033[1;33m{msg}\033[0m")  # print msg in yellow


def deprecated(reason: str = "") -> callable:  # deprecated warn
    """Decorator to mark a method as deprecated using ``omni.log.warn``.
    Logs a deprecation warning (once per method) when the decorated method is called.

    Parameters
    ----------
    reason : str
        Explanation of what to use instead.
    """

    def decorator(func: callable) -> callable:
        """Decorator to log a deprecation warning when the decorated method is called.

        Parameters
        ----------
        func : callable
            The method to be decorated.
        """

        warned = set()

        def wrapper(self, *args, **kwargs) -> callable:
            key = id(self)
            if key not in warned:
                warned.add(key)
                msg = f"{func.__qualname__} is deprecated."
                if reason:
                    msg += f" {reason}"
                omni.log.warn(msg)
            return func(self, *args, **kwargs)

        wrapper.__name__ = func.__name__
        wrapper.__doc__ = func.__doc__
        return wrapper

    return decorator


def call_once(func: callable) -> callable:  # function-level singleton decorator
    """Decorator to ensure a method can only be called once per instance.

    Parameters
    ----------
    func : callable
        The method to be decorated.
    """

    def wrapper(self, *args, **kwargs) -> callable:
        """Wrapper to ensure the decorated method can only be called once per instance.

        Parameters
        ----------
        self : object
            The instance on which the method is called."""

        attr_name = f"_{func.__name__}_called"
        if hasattr(self, attr_name):
            raise RuntimeError(f"{func.__name__} can only be called once")
        setattr(self, attr_name, True)
        return func(self, *args, **kwargs)

    return wrapper


def log_str_id(cls: type) -> str:  # logging utility
    """Generate a standardized string ID for logging from class.

    Parameters
    ----------
    cls : type
        The class for which to generate the log string ID.
    """

    module = cls.__module__.replace(".", "_")
    class_name = cls.__name__.lower()
    return f"[{module}.{class_name}] "


def to_numpy(tensor) -> "np.ndarray":
    """Convert a tensor (``torch``, ``warp``, or ``numpy``) to a ``numpy`` array.

    Parameters
    ----------
    tensor : torch.Tensor | warp.array | np.ndarray
        Input tensor from any supported backend.

    Returns
    -------
    np.ndarray
    """

    if isinstance(tensor, np.ndarray):
        return tensor
    # warp's .cpu() may not sync the stream that wrote the data??
    if _wp is not None and isinstance(tensor, _wp.array):
        return _wp.to_torch(tensor).cpu().numpy()
    if hasattr(tensor, "cpu"):
        return tensor.cpu().numpy()
    if hasattr(tensor, "numpy"):
        return tensor.numpy()
    return np.asarray(tensor)


def is_newton_backend(articulation_data) -> bool:
    """Check if the articulation data comes from the Newton physics backend.

    Parameters
    ----------
    articulation_data : ArticulationData
        The articulation's data container.

    Returns
    -------
    bool
        ``True`` if the backend is Newton, ``False`` otherwise.
    """

    return getattr(articulation_data, "__backend_name__", None) == "newton"


def _is_xyzw_convention():
    """Return ``True`` if the IsaacLab version uses ``(x,y,z,w)`` quaternions for all backends.

    IsaacLab 3.x / Isaac Sim 6 uses ``(x,y,z,w)``.
    Older versions used ``(w,x,y,z)``.
    """

    return _XYZW_CONVENTION


def quat_to_wxyz(quat: "np.ndarray", articulation_data=None) -> "np.ndarray":
    """Return quaternion(s) in ``(w, x, y, z)`` order.

    Isaac Sim 6 / IsaacLab 3.x stores quaternions as ``(x,y,z,w)``.

    Parameters
    ----------
    quat : np.ndarray
        Quaternion array, shape ``(4,)`` or ``(N, 4)``.
    articulation_data : optional
        The articulation data object; used to detect the physics backend.

    Returns
    -------
    np.ndarray
        Quaternion(s) in ``(w, x, y, z)`` order.
    """

    needs_reorder = False
    if articulation_data is not None and is_newton_backend(articulation_data):
        needs_reorder = True
    elif _is_xyzw_convention():
        needs_reorder = True

    if needs_reorder:
        if quat.ndim == 1:
            return quat[np.array([3, 0, 1, 2])]
        return quat[:, np.array([3, 0, 1, 2])]
    return quat
