"""PCsensor USB foot-pedal input for dashboard run control.

The pedal presents itself as a normal USB keyboard, so a browser ``keydown``
cannot distinguish it from the operator's keyboard.  Read its dedicated Linux
event node instead.  The by-id path remains stable across unplug/replug and the
reader reconnects automatically.

Two gestures are recognized by how long the pedal is held (as on jeju): a short
press, reported on release, and a long press, reported as soon as the pedal has
been held for ``HOLD_S`` so the operator need not time the release.
"""

from __future__ import annotations

import fcntl
import logging
import os
import select
import struct
import threading
import time
from collections.abc import Callable
from pathlib import Path

log = logging.getLogger(__name__)

#: ``DFC_FOOT_PEDAL_DEVICE`` moves (or, pointed at a missing path, disables) the
#: pedal: the reader grabs the device exclusively, so a second dashboard on the
#: same host must not open the same one.
DEVICE_PATH = Path(
    os.environ.get(
        "DFC_FOOT_PEDAL_DEVICE",
        "/dev/input/by-id/usb-PCsensor_FootSwitch-event-kbd",
    )
)

# Linux ``struct input_event`` on this 64-bit host: timeval, type, code, value.
_INPUT_EVENT = struct.Struct("@llHHi")
_EV_KEY = 0x01
_KEY_RELEASED = 0
_KEY_PRESSED = 1
# ``_IOW('E', 0x90, int)``: keep the pedal's programmed key out of desktop
# applications while the dashboard owns it. No other keyboard is affected.
_EVIOCGRAB = 0x40044590
_RETRY_S = 2.0
_SELECT_S = 1.0
_TAP_DEBOUNCE_S = 0.08
#: A press held this long is a long press; one released sooner is a short press.
HOLD_S = 0.5


class FootPedalMonitor:
    """Turn pedal presses into short-press and long-press callbacks.

    A release counts only once the press has lasted ``_TAP_DEBOUNCE_S``, so
    contact bounce neither splits one press nor turns a long press into a short
    one. Callbacks run on the reader thread and must not block for long.
    """

    def __init__(
        self,
        on_short_press: Callable[[], object],
        *,
        on_long_press: Callable[[], object] | None = None,
        device_path: str | os.PathLike[str] = DEVICE_PATH,
        hold_s: float = HOLD_S,
        autostart: bool = True,
    ) -> None:
        self._on_short_press = on_short_press
        self._on_long_press = on_long_press
        self.device_path = Path(device_path)
        self.hold_s = float(hold_s)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pressed: set[int] = set()
        self._last_press = float("-inf")
        #: When the gesture in progress began, or None between gestures.
        self._down_at: float | None = None
        self.connected = False
        self.exclusive = False
        if autostart:
            self.start()

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._run,
            name="dfc-foot-pedal",
            daemon=True,
        )
        self._thread.start()

    def close(self) -> None:
        """Stop the reader; bounded select/retry waits make shutdown prompt."""
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(_SELECT_S, _RETRY_S) + 0.25)
        self.connected = False
        self.exclusive = False

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                fd = os.open(self.device_path, os.O_RDONLY | os.O_NONBLOCK)
            except OSError as exc:
                self.connected = False
                log.debug("foot pedal unavailable at %s: %s", self.device_path, exc)
                self._stop.wait(_RETRY_S)
                continue

            self.connected = True
            try:
                fcntl.ioctl(fd, _EVIOCGRAB, 1)
                self.exclusive = True
            except OSError as exc:
                self.exclusive = False
                log.warning("could not exclusively grab foot pedal: %s", exc)
            self._pressed.clear()
            self._down_at = None
            log.info("foot pedal connected: %s", self.device_path)
            try:
                self._read_device(fd)
            except OSError as exc:
                if not self._stop.is_set():
                    log.warning("foot pedal disconnected/read failed: %s", exc)
            finally:
                self.connected = False
                if self.exclusive:
                    try:
                        fcntl.ioctl(fd, _EVIOCGRAB, 0)
                    except OSError:
                        pass
                self.exclusive = False
                os.close(fd)

    def _read_device(self, fd: int) -> None:
        buffered = bytearray()
        while not self._stop.is_set():
            timeout = _SELECT_S
            deadline = self._gesture_deadline()
            if deadline is not None:
                timeout = max(0.0, min(timeout, deadline - time.monotonic()))
            readable, _, _ = select.select([fd], [], [], timeout)
            if readable:
                chunk = os.read(fd, _INPUT_EVENT.size * 16)
                if not chunk:
                    return
                buffered.extend(chunk)
                while len(buffered) >= _INPUT_EVENT.size:
                    raw = bytes(buffered[: _INPUT_EVENT.size])
                    del buffered[: _INPUT_EVENT.size]
                    _, _, event_type, code, value = _INPUT_EVENT.unpack(raw)
                    self._handle_event(event_type, code, value)
            self._fire_due(time.monotonic())

    def _gesture_deadline(self) -> float | None:
        """When the gesture in progress resolves without further events."""
        if self._down_at is None:
            return None
        if self._pressed:
            return self._down_at + self.hold_s
        return self._down_at + _TAP_DEBOUNCE_S

    def _fire_due(self, now: float) -> None:
        """Report a long press still held past ``hold_s`` or a debounced release."""
        if self._down_at is None:
            return
        if self._pressed:
            if now - self._down_at >= self.hold_s:
                self._down_at = None  # its release is not another press
                self._dispatch(self._on_long_press)
        elif now - self._down_at >= _TAP_DEBOUNCE_S:
            self._down_at = None
            self._dispatch(self._on_short_press)

    def _handle_event(self, event_type: int, code: int, value: int) -> None:
        """Track one physical press across the keyboard events it emits."""
        if event_type != _EV_KEY:
            return
        now = time.monotonic()
        if value == _KEY_RELEASED:
            self._pressed.discard(code)
            if not self._pressed:
                self._fire_due(now)
            return
        if value != _KEY_PRESSED:  # ignore kernel key-repeat events
            return

        first_key_of_press = not self._pressed
        self._pressed.add(code)
        if not first_key_of_press or now - self._last_press < _TAP_DEBOUNCE_S:
            return  # another key of this press, or contact bounce
        self._last_press = now
        self._down_at = now

    @staticmethod
    def _dispatch(callback: Callable[[], object] | None) -> None:
        if callback is None:
            return
        try:
            callback()
        except Exception:  # noqa: BLE001 - keep the safety input thread alive
            log.exception("foot pedal action failed")
