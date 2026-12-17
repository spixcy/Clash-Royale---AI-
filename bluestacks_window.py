"""Exact-title BlueStacks window lookup with DPI-aware client coordinates."""

from __future__ import annotations

import ctypes
from ctypes import wintypes


def _set_process_dpi_awareness() -> None:
    # This must run before querying window coordinates. Windows ignores attempts
    # to change the setting after another library has already selected it.
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PER_MONITOR_DPI_AWARE
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


_set_process_dpi_awareness()

user32 = ctypes.windll.user32


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
user32.GetWindowTextLengthW.argtypes = [wintypes.HWND]
user32.GetWindowTextLengthW.restype = ctypes.c_int
user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
user32.GetWindowTextW.restype = ctypes.c_int
user32.IsWindowVisible.argtypes = [wintypes.HWND]
user32.IsWindowVisible.restype = wintypes.BOOL
user32.IsIconic.argtypes = [wintypes.HWND]
user32.IsIconic.restype = wintypes.BOOL
user32.GetWindowRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]
user32.GetWindowRect.restype = wintypes.BOOL
user32.GetClientRect.argtypes = [wintypes.HWND, ctypes.POINTER(RECT)]
user32.GetClientRect.restype = wintypes.BOOL
user32.ClientToScreen.argtypes = [wintypes.HWND, ctypes.POINTER(POINT)]
user32.ClientToScreen.restype = wintypes.BOOL
user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
user32.EnumWindows.restype = wintypes.BOOL


def _window_title(hwnd: wintypes.HWND) -> str:
    length = user32.GetWindowTextLengthW(hwnd)
    buffer = ctypes.create_unicode_buffer(length + 1)
    user32.GetWindowTextW(hwnd, buffer, length + 1)
    return buffer.value


def list_visible_windows() -> list[dict]:
    """Return titled top-level windows and their client rectangles."""
    windows: list[dict] = []

    @WNDENUMPROC
    def enum_callback(hwnd, _):
        if not user32.IsWindowVisible(hwnd):
            return True

        title = _window_title(hwnd).strip()
        if not title:
            return True

        outer = RECT()
        client = RECT()
        if not user32.GetWindowRect(hwnd, ctypes.byref(outer)):
            return True
        if not user32.GetClientRect(hwnd, ctypes.byref(client)):
            return True

        top_left = POINT(client.left, client.top)
        bottom_right = POINT(client.right, client.bottom)
        if not user32.ClientToScreen(hwnd, ctypes.byref(top_left)):
            return True
        if not user32.ClientToScreen(hwnd, ctypes.byref(bottom_right)):
            return True

        client_box = (top_left.x, top_left.y, bottom_right.x, bottom_right.y)
        width = client_box[2] - client_box[0]
        height = client_box[3] - client_box[1]
        if width <= 0 or height <= 0:
            return True

        windows.append({
            "hwnd": hwnd,
            "title": title,
            "outer": (outer.left, outer.top, outer.right, outer.bottom),
            "client": client_box,
            "client_area": width * height,
            "minimized": bool(user32.IsIconic(hwnd)),
        })
        return True

    user32.EnumWindows(enum_callback, 0)
    return windows


def find_window(exact_title: str) -> dict:
    """Find the largest visible, unminimized window with this exact title."""
    wanted = exact_title.strip().casefold()
    windows = list_visible_windows()
    matches = [
        window for window in windows
        if not window["minimized"] and window["title"].casefold() == wanted
    ]
    if not matches:
        nearby = [
            window["title"] for window in windows
            if wanted in window["title"].casefold()
            or window["title"].casefold() in wanted
        ]
        available = ", ".join(repr(title) for title in (nearby or [w["title"] for w in windows][:12]))
        if not available:
            available = "(none found)"
        raise RuntimeError(
            f"No visible, unminimized window has the exact title {exact_title!r}. "
            f"Related visible titles: {available}. Use --list-windows to inspect titles."
        )
    return max(matches, key=lambda window: window["client_area"])
