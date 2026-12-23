"""A Spotlight server on another machine, used while it answers."""

import http.client
import json
import time
from urllib.parse import urlsplit

# omp stops waiting after 5 s, so a dead machine has to be noticed well before that.
CONNECT_SECONDS = 0.7
ANSWER_SECONDS = 3.5
RECHECK_SECONDS = 10
RETRY_SECONDS = 30
FORWARDED = "X-Local-Spotlight-Forwarded"


class Preferred:
    def __init__(self, text, default_port):
        parts = urlsplit(text if "://" in text else f"http://{text}")
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError(f"not a server address: {text}")
        self.text = text
        self.host = parts.hostname
        self.port = parts.port or (443 if parts.scheme == "https" else default_port)
        self.path = parts.path if parts.path.strip("/") else "/v1/spotlight"
        self.connection = http.client.HTTPSConnection if parts.scheme == "https" else http.client.HTTPConnection
        self.checked_until = 0
        self.answering = False
        self.slow_in_a_row = 0

    def call(self, method, body=None, headers=None):
        connection = self.connection(self.host, self.port, timeout=CONNECT_SECONDS)
        try:
            try:
                connection.connect()
            except TimeoutError as error:
                raise ConnectionError("no connection") from error
            if method == "POST":
                connection.sock.settimeout(ANSWER_SECONDS)
            connection.request(method, self.path, body, {**(headers or {}), FORWARDED: "1"})
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def note(self, answering):
        self.answering = answering
        self.checked_until = time.monotonic() + (RECHECK_SECONDS if answering else RETRY_SECONDS)
        return answering

    def up(self):
        if time.monotonic() < self.checked_until:
            return self.answering
        try:
            return self.note(self.call("GET")[0] == 204)
        except (OSError, http.client.HTTPException):
            return self.note(False)

    def rank(self, body, encoding):
        """The other machine's answer, or None when this one has to do the work.

        Raises TimeoutError for a single slow answer: one huge output does not mean the machine is down.
        """
        if not self.up():
            return None
        headers = {"Content-Type": "application/json", **({"Content-Encoding": encoding} if encoding else {})}
        try:
            status, data = self.call("POST", body, headers)
            if status == 200:
                self.slow_in_a_row = 0
                return json.loads(data)
        except TimeoutError:
            self.slow_in_a_row += 1
            if self.slow_in_a_row == 1:
                raise
            self.slow_in_a_row = 0
        except (OSError, http.client.HTTPException, ValueError):
            pass
        self.note(False)
        return None
