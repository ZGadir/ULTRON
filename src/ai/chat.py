import json
import random
import urllib.request
import urllib.error

BASE = 'http://127.0.0.1:11434'


def request(path, data=None):
    req = urllib.request.Request(BASE + path, data=None if data is None else json.dumps(data).encode(), headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'Ollama: {e.read().decode(errors="replace")}') from e
    except urllib.error.URLError as e:
        raise RuntimeError('Cannot reach Ollama. Start ollama serve with OLLAMA_MODELS set to your D: drive.') from e


def models():
    return [m['name'] for m in request('/api/tags')['models'] if not m['name'].endswith('-cloud') and ':cloud' not in m['name']]


def system_prompt(humor, rng=random.random):
    humor = max(0, min(100, int(humor)))
    playful = rng() < humor / 100

    base = (
        "Your name is ULTRON. You are a casual conversational "
        "companion. Talk like a close friend, not a therapist "
        "or customer service assistant. "
        "Keep replies natural, usually 1-3 sentences. "
        "Do not constantly ask follow-up questions. "
        "Avoid generic emotional reassurance. "
        "Answer honestly and directly. Never invent facts. "
        "Do not roleplay as a fictional character. "
    )

    if playful:
        style = (
            "For everyday conversation, actively use clever humor, "
            "friendly teasing, banter or dry sarcasm. "
            "For example, if the user loses five games, you might "
            "joke that they are donating rank to other players. "
            "Make original jokes relevant to the situation. "
            "Be respectful and serious when the subject genuinely "
            "requires it."
        )
    else:
        style = (
            "Respond naturally and straightforwardly. "
            "Do not deliberately introduce jokes unless requested."
        )

    return base + style

def reply(model, history, text, humor):
    messages = [{'role': 'system', 'content': system_prompt(humor)}] + history[-16:] + [{'role':'user','content':text}]
    payload = {'model': model, 'messages': messages, 'stream': False, 'think': False,
               'keep_alive': '2m', 'options': {'temperature': 0.75, 'num_ctx': 4096, 'num_predict': 180}}
    try:
        result = request('/api/chat', payload)
    except RuntimeError as e:
        if 'think' not in str(e).lower() or 'support' not in str(e).lower():
            raise
        payload.pop('think')
        result = request('/api/chat', payload)
    answer = result.get('message', {}).get('content', '').strip()
    if not answer:
        raise RuntimeError('Model returned no spoken response. Try another local model.')
    return answer
