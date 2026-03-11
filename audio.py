"""
AudioCoach — Text-to-speech for Windows.
Uses PowerShell SAPI5 via subprocess — works from any thread reliably.
Falls back to pyttsx3, then print.
"""

import subprocess
import threading
import queue


class AudioCoach:
    """
    Non-blocking TTS queue. Speech runs in a background thread
    so it never blocks the video loop.
    """

    def __init__(self):
        self._queue  = queue.Queue()
        self._engine = self._detect_engine()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()
        print(f"[Audio] Using engine: {self._engine}")

    def speak(self, text: str):
        """Queue a message for speaking. Non-blocking."""
        print(f"[Coach] {text}")
        # Clear any queued messages so new instruction plays immediately
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        self._queue.put(text)

    def clear(self):
        """Flush all pending speech — used when skipping a step."""
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _detect_engine(self):
        # PowerShell SAPI5 — works from any thread on Windows
        try:
            result = subprocess.run(
                ["powershell", "-Command", "Add-Type -AssemblyName System.Speech"],
                capture_output=True, timeout=5
            )
            if result.returncode == 0:
                return "powershell"
        except Exception:
            pass

        # pyttsx3 fallback — may have threading issues on Windows
        try:
            import pyttsx3
            self._pyttsx3_engine = pyttsx3.init()
            self._pyttsx3_engine.setProperty('rate', 150)
            return "pyttsx3"
        except Exception:
            pass

        return "print"

    def _run(self):
        """Background worker — processes speech queue one at a time."""
        while True:
            try:
                text = self._queue.get(timeout=1)
                self._say(text)
                self._queue.task_done()
            except queue.Empty:
                continue

    def _say(self, text: str):
        try:
            if self._engine == "powershell":
                # PowerShell one-liner — reliable from any thread on Windows
                escaped = text.replace("'", "''")
                script  = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    "$s.Rate = 1; "
                    f"$s.Speak('{escaped}')"
                )
                subprocess.run(
                    ["powershell", "-NoProfile", "-Command", script],
                    capture_output=True, timeout=60
                )

            elif self._engine == "pyttsx3":
                # Create a fresh engine each call to avoid thread issues
                import pyttsx3
                engine = pyttsx3.init()
                engine.setProperty('rate', 150)
                engine.say(text)
                engine.runAndWait()
                engine.stop()

        except Exception as e:
            print(f"[Audio Error] {e}")