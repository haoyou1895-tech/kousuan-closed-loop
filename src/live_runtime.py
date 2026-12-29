import atexit,json,subprocess,time
from functools import lru_cache
from ultralytics import YOLO

@lru_cache(maxsize=1)
def detector(path,digest,half):
    return YOLO(path)

class Worker:
    child=None
    def close(self):
        if self.child and self.child.poll() is None:
            self.child.terminate()
            self.child.wait(timeout=10)
        self.child=None
    def run(self,directory):
        if not self.child or self.child.poll() is not None:
            self.child=subprocess.Popen(['.venv-rec/Scripts/python.exe','-u','src/live_ocr.py'],
                stdin=subprocess.PIPE,text=True,creationflags=subprocess.CREATE_NO_WINDOW)
        self.child.stdin.write(json.dumps(str(directory))+'\n')
        self.child.stdin.flush()
        end=time.monotonic()+180
        while time.monotonic()<end:
            if (directory/'ocr.json').exists():
                try:return json.loads((directory/'ocr.json').read_text())
                except (json.JSONDecodeError,PermissionError):pass
            if self.child.poll() is not None or (directory/'ocr.failed').exists():break
            time.sleep(.025)
        self.close()
        raise RuntimeError('OCR failed or timed out')

worker=Worker()
atexit.register(worker.close)
