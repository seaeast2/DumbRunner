"""Sample device-wide NVIDIA metrics, including for failed requests."""
import subprocess
import threading


class DeviceSamples:
    def __init__(self, enabled=False):
        self.enabled = enabled
        self.process = None
        self.thread = None
        self.lock = threading.Lock()
        self.inventory = {}
        self.current = None

    @property
    def devices(self):
        with self.lock:
            return dict(self.inventory)

    def __enter__(self):
        if self.enabled:
            command = ["nvidia-smi", "--query-gpu=index,name,memory.total,memory.used,utilization.gpu",
                       "--format=csv,noheader,nounits", "--loop-ms=1000"]
            try:
                self.process = subprocess.Popen(
                    command, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, errors="replace",
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except OSError:
                return self
            self.thread = threading.Thread(target=self.sample, daemon=True)
            self.thread.start()
        return self

    def sample(self):
        for raw in self.process.stdout:
            try:
                index, name, total, used, busy = (x.strip() for x in raw.split(","))
                total, used, busy = map(int, (total, used, busy))
            except ValueError:
                continue
            with self.lock:
                self.inventory[index] = dict(name=name, total_mib=total)
                if self.current is None:
                    continue
                values = self.current.setdefault(index, dict(first_mib=used, peak_mib=used, samples=0, busy_sum=0))
                values.update(last_mib=used, peak_mib=max(used, values["peak_mib"]),
                              samples=values["samples"]+1, busy_sum=values["busy_sum"]+busy)

    def begin(self):
        with self.lock:
            self.current = {}

    def end(self):
        with self.lock:
            samples, self.current = self.current or {}, None
        return {k: dict(first_mib=v["first_mib"], last_mib=v["last_mib"], peak_mib=v["peak_mib"],
                        count=v["samples"], mean_utilization_percent=v["busy_sum"]/v["samples"])
                for k, v in samples.items()}

    def __exit__(self, *_):
        if self.process is not None:
            if self.process.poll() is None:
                self.process.terminate()
            self.process.wait(timeout=10)
            self.thread.join(timeout=10)
            self.process.stdout.close()
