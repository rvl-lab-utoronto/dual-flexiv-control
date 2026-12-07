"""Minimal Chrome DevTools Protocol driver (headless Chrome + websockets)."""
from __future__ import annotations

import asyncio, base64, json, os, shutil, socket, subprocess, tempfile, time, urllib.request

import websockets


def _free_port() -> int:
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


class Browser:
    def __init__(self, width=1920, height=1080):
        self.width, self.height = width, height
        self.port = _free_port()
        self.profile = tempfile.mkdtemp(prefix="cdp-", dir=os.environ.get("CDP_TMP") or None)
        self.proc = subprocess.Popen(
            ["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars",
             "--force-dark-mode", "--force-device-scale-factor=1",
             f"--window-size={width},{height}", f"--remote-debugging-port={self.port}",
             f"--user-data-dir={self.profile}", "--no-first-run", "about:blank"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self._id = 0
        self.ws = None
        self.console: list[str] = []

    async def start(self):
        for _ in range(100):
            try:
                targets = json.load(urllib.request.urlopen(f"http://127.0.0.1:{self.port}/json"))
                page = next(t for t in targets if t["type"] == "page")
                break
            except Exception:
                await asyncio.sleep(0.1)
        else:
            raise RuntimeError("chrome did not start")
        self.ws = await websockets.connect(page["webSocketDebuggerUrl"], max_size=None)
        await self.send("Page.enable"); await self.send("Runtime.enable")
        await self.send("Emulation.setDeviceMetricsOverride", width=self.width, height=self.height,
                        deviceScaleFactor=1, mobile=False)
        await self.send("Emulation.setEmulatedMedia", features=[{"name": "prefers-color-scheme", "value": "dark"}])
        return self

    async def send(self, method, **params):
        self._id += 1
        mid = self._id
        await self.ws.send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(await self.ws.recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})
            if msg.get("method") == "Runtime.consoleAPICalled":
                args = msg["params"].get("args", [])
                self.console.append(msg["params"]["type"] + ": " + " ".join(str(a.get("value", a.get("description", ""))) for a in args))
            elif msg.get("method") == "Runtime.exceptionThrown":
                d = msg["params"]["exceptionDetails"]
                self.console.append("EXC: " + str(d.get("exception", {}).get("description", d.get("text"))))

    async def goto(self, url, wait=6.0):
        await self.send("Page.navigate", url=url)
        await self.sleep(wait)

    async def sleep(self, s):
        # keep draining events so the socket buffer does not fill
        end = time.time() + s
        while time.time() < end:
            try:
                msg = json.loads(await asyncio.wait_for(self.ws.recv(), timeout=max(0.01, end - time.time())))
                if msg.get("method") == "Runtime.consoleAPICalled":
                    args = msg["params"].get("args", [])
                    self.console.append(msg["params"]["type"] + ": " + " ".join(str(a.get("value", a.get("description", ""))) for a in args))
                elif msg.get("method") == "Runtime.exceptionThrown":
                    d = msg["params"]["exceptionDetails"]
                    self.console.append("EXC: " + str(d.get("exception", {}).get("description", d.get("text"))))
            except asyncio.TimeoutError:
                break

    async def eval(self, js, await_promise=False):
        r = await self.send("Runtime.evaluate", expression=js, returnByValue=True, awaitPromise=await_promise)
        if "exceptionDetails" in r:
            raise RuntimeError(str(r["exceptionDetails"].get("exception", {}).get("description", r["exceptionDetails"])))
        return r["result"].get("value")

    async def click(self, selector, index=0):
        """Real mouse click at the element centre (works for React and Vue)."""
        box = await self.eval(
            f"(()=>{{const e=document.querySelectorAll({json.dumps(selector)})[{index}]; if(!e) return null;"
            "e.scrollIntoView({block:'center'}); const r=e.getBoundingClientRect(); return [r.x+r.width/2,r.y+r.height/2];})()")
        if not box:
            raise RuntimeError(f"no element for {selector}[{index}]")
        x, y = box
        for typ in ("mousePressed", "mouseReleased"):
            await self.send("Input.dispatchMouseEvent", type=typ, x=x, y=y, button="left", clickCount=1)
        return box

    async def click_text(self, text, tag="button", index=0):
        box = await self.eval(
            f"(()=>{{const es=[...document.querySelectorAll({json.dumps(tag)})].filter(e=>e.innerText.trim().includes({json.dumps(text)}));"
            f"const e=es[{index}]; if(!e) return null; e.scrollIntoView({{block:'center'}}); const r=e.getBoundingClientRect(); return [r.x+r.width/2,r.y+r.height/2];}})()")
        if not box:
            raise RuntimeError(f"no {tag} with text {text!r}")
        x, y = box
        for typ in ("mousePressed", "mouseReleased"):
            await self.send("Input.dispatchMouseEvent", type=typ, x=x, y=y, button="left", clickCount=1)
        return box

    async def type(self, text):
        await self.send("Input.insertText", text=text)

    async def key(self, key, code=None, vk=None):
        for typ in ("keyDown", "keyUp"):
            await self.send("Input.dispatchKeyEvent", type=typ, key=key, code=code or key, windowsVirtualKeyCode=vk or 0)

    async def shot(self, path, full=False):
        r = await self.send("Page.captureScreenshot", format="png", captureBeyondViewport=bool(full))
        with open(path, "wb") as f:
            f.write(base64.b64decode(r["data"]))
        return path

    async def close(self):
        try:
            await self.ws.close()
        except Exception:
            pass
        self.proc.terminate()
        try:
            self.proc.wait(5)
        except Exception:
            self.proc.kill()
        shutil.rmtree(self.profile, ignore_errors=True)
