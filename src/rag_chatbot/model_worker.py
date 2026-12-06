"""Persistent spawn-isolated inference with hard load and scoring deadlines."""

from multiprocessing import get_context
from threading import Lock

from .worker_isolation import IsolationUnavailable, deny_worker_network


def _serve(connection, factory, arguments, network_denied):
    try:
        if network_denied:
            try:
                deny_worker_network()
            except IsolationUnavailable:
                connection.send(("isolation_failed", None))
                return
        model = factory(*arguments, enabled=True)
        metadata = {key: getattr(model, key, None) for key in ("spec", "loading_ms", "weight_bytes", "runtime")}
        metadata["network_denied"] = network_denied
        connection.send(("ok", metadata))
        while True:
            arguments = connection.recv()
            try:
                result = model.score(*arguments)
            except TimeoutError:
                connection.send(("cooperative_timeout", None))
            except (OSError, ImportError, ValueError, RuntimeError):
                connection.send(("score_failed", None))
            else:
                connection.send(("ok", result))
    except EOFError:
        pass
    except (OSError, ImportError, ValueError, RuntimeError, TimeoutError, KeyError):
        try:
            connection.send(("load_failed", None))
        except OSError:
            pass
    finally:
        connection.close()


class ModelWorker:
    def __init__(self, factory, *arguments, load_timeout=90, network_denied=False):
        context = get_context("spawn")
        self.connection, child = context.Pipe()
        self.process = context.Process(target=_serve, args=(child, factory, arguments, network_denied), daemon=True)
        self.lock = Lock()
        self.process.start()
        child.close()
        self.dead = False
        try:
            metadata = self._receive(load_timeout, "Model loading")
            self.spec = metadata["spec"]
            self.loading_ms = metadata["loading_ms"]
            self.weight_bytes = metadata["weight_bytes"]
            self.runtime = metadata["runtime"]
            self.network_denied = metadata["network_denied"]
        except BaseException:
            self.close()
            raise

    def _receive(self, seconds, stage):
        if not self.connection.poll(seconds):
            raise TimeoutError(f"{stage} exceeded its process deadline")
        try:
            status, result = self.connection.recv()
        except (OSError, EOFError) as error:
            raise RuntimeError(f"{stage} worker exited") from error
        if status == "isolation_failed":
            raise IsolationUnavailable("The worker network policy is unavailable")
        if status == "cooperative_timeout":
            raise TimeoutError(f"{stage} exceeded its cooperative deadline")
        if status != "ok":
            raise RuntimeError(f"{stage} failed in the model worker")
        return result

    def score(self, *arguments, timeout=None):
        with self.lock:
            if self.dead:
                raise RuntimeError("Model worker is unavailable")
            default_timeout = getattr(self.spec, "timeout_seconds", 5)
            effective_timeout = default_timeout if timeout is None else min(default_timeout, float(timeout))
            if effective_timeout <= 0:
                raise TimeoutError("Model scoring exceeded total request deadline")
            try:
                self.connection.send(arguments)
                return self._receive(effective_timeout, "Model scoring")
            except (OSError, TimeoutError, RuntimeError):
                self._close(abort=True)
                raise

    def _close(self, *, abort=False):
        if self.dead:
            return
        self.dead = True
        self.connection.close()
        if not abort:
            self.process.join(.3)
        if self.process.is_alive():
            self.process.terminate()
        self.process.join(.5)
        if self.process.is_alive():
            self.process.kill()
            self.process.join(.5)
        if not self.process.is_alive():
            self.process.close()

    def close(self):
        with self.lock:
            self._close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
