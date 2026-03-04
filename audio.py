"""
AudioCoach — Text-to-speech with multiple backend support.
Priority: pyttsx3 → espeak (system) → print fallback
"""

import subprocess
import threading
import queue
import sys


class AudioCoach:
    """
    Non-blocking TTS queue. Speech runs in background thread
    so it never blocks the video loop.
    """

    def __init__(self):
        self._queue = queue.Queue()
        self._engine = self._detect_engine()
        self._worker = threading.Thread(target=self._run, daemon=True)
        self._worker.start()
        print(f"[Audio] Using engine: {self._engine}")

    def speak(self, text: str):
        """Queue a message for speaking. Non-blocking."""
        print(f"[Coach] {text}")
        self._queue.put(text)

    def _detect_engine(self):
        # Try pyttsx3
        try:
            import pyttsx3
            engine = pyttsx3.init()
            engine.setProperty('rate', 150)
            self._pyttsx3_engine = engine
            return "pyttsx3"
        except Exception:
            pass

        # Try espeak (Linux)
        try:
            result = subprocess.run(["espeak", "--version"],
                                    capture_output=True, timeout=2)
            if result.returncode == 0:
                return "espeak"
        except Exception:
            pass

        # Try say (macOS)
        try:
            result = subprocess.run(["say", "test"],
                                    capture_output=True, timeout=3)
            if result.returncode == 0:
                return "say"
        except Exception:
            pass

        # Try festival (Linux)
        try:
            result = subprocess.run(["festival", "--version"],
                                    capture_output=True, timeout=2)
            if result.returncode == 0:
                return "festival"
        except Exception:
            pass

        return "print"  # Silent fallback — text shown in terminal

    def _run(self):
        """Background worker thread processes speech queue."""
        while True:
            try:
                text = self._queue.get(timeout=1)
                self._say(text)
                self._queue.task_done()
            except queue.Empty:
                continue

    def _say(self, text: str):
        try:
            if self._engine == "pyttsx3":
                self._pyttsx3_engine.say(text)
                self._pyttsx3_engine.runAndWait()

            elif self._engine == "espeak":
                subprocess.run(
                    ["espeak", "-s", "145", "-p", "55", text],
                    capture_output=True, timeout=30
                )

            elif self._engine == "say":
                subprocess.run(
                    ["say", "-r", "160", text],
                    capture_output=True, timeout=30
                )

            elif self._engine == "festival":
                proc = subprocess.Popen(
                    ["festival", "--tts"],
                    stdin=subprocess.PIPE, capture_output=True
                )
                proc.communicate(text.encode(), timeout=30)

            # "print" engine: already printed in speak()

        except Exception as e:
            print(f"[Audio Error] {e}")
