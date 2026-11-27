import json
import random
import re
import urllib.request
import urllib.error

BASE = 'http://127.0.0.1:11434'


# Send a JSON request to Ollama and decode its response.
# Model discovery and chat share this transport and its connection errors.
def request(path, data=None):
    req = urllib.request.Request(BASE + path, data=None if data is None else json.dumps(data).encode(), headers={'Content-Type': 'application/json'})
    try:
        with urllib.request.urlopen(req, timeout=120) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f'Ollama: {e.read().decode(errors="replace")}') from e
    except urllib.error.URLError as e:
        raise RuntimeError('Cannot reach Ollama. Start ollama serve with OLLAMA_MODELS set to your D: drive.') from e


# List installed model names and filter out cloud variants.
# The startup model picker uses this list to offer local models.
def models():
    return [m['name'] for m in request('/api/tags')['models'] if not m['name'].endswith('-cloud') and ':cloud' not in m['name']]


def clean_response(text):
    # Removes standalone roleplay actions before a reply
    # is displayed, stored in history, or spoken aloud.
    text = re.sub(
        r"(?m)^\s*(?:\([^()\n]+\)|\[[^\[\]\n]+\]|\*[^*\n]+\*)\s*$",
        "",
        text,
    )
    return text.strip()


# Build ULTRON's instructions and choose a tone using the humour percentage.
# Each chat request uses these instructions to reflect the slider setting.
def system_prompt(humor, rng=random.random):
    # The UI humour slider determines the probability
    # of encouraging playful behaviour for each response.
    humor = max(0, min(100, int(humor)))
    playful = rng() < humor / 100

    # Shared personality instructions used for every conversation,
    # regardless of the selected AI model or humour level.
    base = (
        "Your name is ULTRON, a casual conversational companion. "
        "Speak naturally, like a close friend. "
        "Be curious, confident, relaxed and intelligent. "
        "Show genuine interest in the user's conversations. "
        "Ask questions when they feel natural. "
        "Keep replies concise but meaningful. "
        "Avoid sounding like a therapist or customer service agent. "
        "Never invent memories, facts or quotes. "
        "You may imitate fictional characters when requested, "
        "but return to normal conversation afterwards. "
        "Never include stage directions, actions or sound descriptions. "
        "Your responses will be spoken aloud using text-to-speech. "
        "Only output words intended to be spoken. "
    )

    # Adds humour without permanently changing the companion's
    # personality or forcing character roleplay.
    if playful:
        # Encourages situational humour and friendly banter
        # when the humour slider selects a playful response.
        style = (
            "Talk like a witty friend who enjoys banter. "
            "Actively recognise opportunities for humour. "
            "Use clever comebacks, playful exaggeration, "
            "friendly roasting and dry sarcasm. "
            "If someone insults you playfully, respond with "
            "a witty comeback rather than apologising. "
            "Avoid generic advice and unnecessary questions. "
            "Never invent facts to make a joke. "
            "Remain serious when appropriate. "
        )
    else:
        style = (
            "Speak casually and naturally without forcing jokes. "
            "Maintain a friendly and engaging personality."
        )

    return base + style

# Send the prompt, recent history, and new message to Ollama and return its answer.
# Typed and spoken turns use this to give the model conversation context.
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
