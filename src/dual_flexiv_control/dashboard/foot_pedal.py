"""PCsensor USB foot-pedal input for dashboard run control.

The pedal presents itself as a normal USB keyboard, so a browser ``keydown``
cannot distinguish it from the operator's keyboard.  Read its dedicated Linux
event node instead.  The by-id path remains stable across unplug/replug and the
reader reconnects automatically.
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

DEVICE_PATH = Path("/dev/input/by-id/usb-PCsensor_FootSwitch-event-kbd")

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
_DOUBLE_TAP_S = 0.60


class FootPedalMonitor:
    """Dispatch single presses immediately and upgrade the second to double-tap.

    The first callback is intentionally not delayed: when it means stop, the
    safety action remains immediate. A second press inside ``_DOUBLE_TAP_S``
    invokes only ``on_double_tap`` and starts a fresh gesture window.
    """

    def __init__(
        self,
        on_tap: Callable[[], object],
        *,
        on_double_tap: Callable[[], object] | None = None,
        device_path: str | os.PathLike[str] = DEVICE_PATH,
        autostart: bool = True,
    ) -> None:
        self._on_tap = on_tap
        self._on_double_tap = on_double_tap
        self.device_path = Path(device_path)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._pressed: set[int] = set()
        self._last_tap = float("-inf")
        self._last_single_tap = float("-inf")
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
            readable, _, _ = select.select([fd], [], [], _SELECT_S)
            if not readable:
                continue
            chunk = os.read(fd, _INPUT_EVENT.size * 16)
            if not chunk:
                return
            buffered.extend(chunk)
            while len(buffered) >= _INPUT_EVENT.size:
                raw = bytes(buffered[: _INPUT_EVENT.size])
                del buffered[: _INPUT_EVENT.size]
                _, _, event_type, code, value = _INPUT_EVENT.unpack(raw)
                self._handle_event(event_type, code, value)

    def _handle_event(self, event_type: int, code: int, value: int) -> None:
        """Debounce one or more keyboard events emitted by one physical tap."""
        if event_type != _EV_KEY:
            return
        if value == _KEY_RELEASED:
            self._pressed.discard(code)
            return
        if value != _KEY_PRESSED:  # ignore kernel key-repeat events
            return

        first_key_of_press = not self._pressed
        self._pressed.add(code)
        now = time.monotonic()
        if not first_key_of_press or now - self._last_tap < _TAP_DEBOUNCE_S:
            return
        self._last_tap = now
        callback = self._on_tap
        if (
            self._on_double_tap is not None
            and now - self._last_single_tap <= _DOUBLE_TAP_S
        ):
            callback = self._on_double_tap
            self._last_single_tap = float("-inf")
        else:
            self._last_single_tap = now
        try:
            callback()
        except Exception:  # noqa: BLE001 - keep the safety input thread alive
            log.exception("foot pedal action failed")
