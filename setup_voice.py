from pathlib import Path
import urllib.request
import os

root = Path(__file__).resolve().parent.parent
os.environ.setdefault('HF_HOME', str(root / 'cache' / 'huggingface'))
folder = root / 'models' / 'kokoro'
folder.mkdir(parents=True, exist_ok=True)
base = 'https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.1/'
for name in ('kokoro-v1.0.onnx', 'voices-v1.0.bin'):
    path = folder / name
    if not path.exists():
        print('Downloading', name, flush=True)
        partial = path.with_suffix(path.suffix + '.part')
        urllib.request.urlretrieve(base + name, partial)
        partial.replace(path)
    else:
        print('Already installed:', name)
print('Downloading speech recognition model (base.en)...', flush=True)
from faster_whisper import WhisperModel
WhisperModel('base.en', device='cpu', compute_type='int8', cpu_threads=4, download_root=str(root / 'models' / 'whisper'))
print('Voice setup complete.')
