"""Work that goes on without the page: a chat reply, a picture, a video.

Gradio stops a handler when its page's connection drops, which phones do whenever the
browser is in the background. So the work runs in a thread of its own (Job) and the
handler only follows it: when the page goes away the follower ends, the work doesn't,
and a page that comes back can follow the same job again.
"""
import contextvars
import threading
import traceback


class Job:
    """Runs the generator `steps` in a thread, keeping only its newest item (latest), a
    tuple.

    on_end(latest) is called exactly once, when the steps end or finish() is called,
    before anyone sees the job as done."""

    def __init__(self, steps, kind="", on_end=None):
        self.kind = kind
        self.latest = None
        self.done = False
        self._n = 0
        self._on_end = on_end
        self._cond = threading.Condition()
        # the context lets gr.Info/gr.Warning in `steps` reach the page that started it
        run = contextvars.copy_context().run
        threading.Thread(target=run, args=(self._run, steps), daemon=True).start()

    @property
    def running(self):
        return not self.done

    def _run(self, steps):
        try:
            for item in steps:
                with self._cond:
                    if self.done:            # finish() was called meanwhile
                        return
                    self.latest = item
                    self._n += 1
                    self._cond.notify_all()
        except Exception:                    # `steps` report their own errors
            traceback.print_exc()
        finally:
            steps.close()
            self.finish()

    def finish(self, change=None, save=True):
        """End the job now: `change` turns the latest item into the last one. What the
        steps still produce is ignored. False if it had already ended."""
        with self._cond:
            if self.done:
                return False
            try:
                if change is not None and self.latest is not None:
                    self.latest = change(self.latest)
                if save and self._on_end is not None and self.latest is not None:
                    self._on_end(self.latest)
            except Exception:
                traceback.print_exc()
            finally:
                self.done = True
                self._n += 1
                self._cond.notify_all()
            return True

    def follow(self, every=1.0, pause=0.05):
        """Yield the newest item whenever there's a new one, ending with the last. Items
        that arrive faster than every `pause` seconds are skipped over. Also yields every
        `every` seconds without news: that's when Gradio can end a follower whose page
        is gone."""
        seen = 0
        while True:
            with self._cond:
                if self._n == seen and not self.done:
                    self._cond.wait(every)
                seen, item, done = self._n, self.latest, self.done
            if item is not None:
                # Gradio takes gr.update() dicts apart when it uses them: hand out copies
                yield tuple(dict(x) if isinstance(x, dict) else x for x in item)
            if done:
                return
            threading.Event().wait(pause)


class Slot:
    """Room for one job at a time (the image engine's). Remembers the last one."""

    def __init__(self):
        self.job = None
        self._lock = threading.Lock()

    def start(self, kind, steps):
        """The new Job, or None while another is running."""
        with self._lock:
            if self.job is not None and self.job.running:
                return None
            self.job = Job(steps, kind)
            return self.job

    def last(self, kind):
        """The running or last job, if it's of this kind."""
        job = self.job
        return job if job is not None and job.kind == kind else None


class Replies:
    """The chat replies being written, by chat id, and the last few finished ones."""
    KEEP = 20

    def __init__(self):
        self._jobs = {}
        self._lock = threading.Lock()

    def start(self, chat_id, steps, on_end):
        """The new Job, or None while this chat has a reply running."""
        with self._lock:
            old = self._jobs.pop(chat_id, None)
            if old is not None and old.running:
                self._jobs[chat_id] = old
                return None
            finished = [k for k, j in self._jobs.items() if j.done]
            for k in finished[:-self.KEEP]:
                del self._jobs[k]
            job = self._jobs[chat_id] = Job(steps, "reply", on_end)
            return job

    def last(self, chat_id):
        return self._jobs.get(chat_id)

    def running(self, chat_id):
        job = self.last(chat_id)
        return job is not None and job.running

    def forget(self, chat_id):
        """The chat is being deleted: end its reply without saving it."""
        with self._lock:
            job = self._jobs.pop(chat_id, None)
        if job is not None:
            job.finish(save=False)

    def finish_all(self, change=None):
        """opStudio is quitting: save what's written so far."""
        for job in list(self._jobs.values()):
            job.finish(change)
