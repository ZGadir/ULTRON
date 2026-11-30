import tkinter as tk
from tkinter import ttk
import threading
import queue
import time
from src.ai import chat
from src.voice.audio import Audio, VOICES

# UI-only update. AI, audio and conversation logic are unchanged.
BG = '#10141d'
PANEL = '#191f2b'
INPUT = '#121824'
BORDER = '#303b4c'
TEXT = '#e9edf5'
MUTED = '#9ba8bb'
ACCENT = '#a6c9ff'
BLUE = '#345d99'


class Window:
    # Build the chat window, initialise its state, and start model discovery.
    # The launcher calls this before entering Tkinter's event loop.
    def __init__(self, root):
        self.root = root
        self.audio = Audio()
        self.history = []
        self.events = queue.Queue()
        self.busy = False
        self.recording = False
        self.record_timer = None
        # Track continuous listening and allow cancellation
        # without blocking the interface.
        self.hands_free = False
        self.hands_free_stop = threading.Event()

        root.title('ULTRON | Conversation')
        root.configure(bg=BG)
        root.columnconfigure(0, weight=1)
        root.rowconfigure(0, weight=1)
        self.configure_styles()

        body = ttk.Frame(root, padding=(20, 16))
        body.grid(row=0, column=0, sticky='nsew')
        body.columnconfigure(0, weight=1)
        # Only the transcript expands. Header and composer always keep their space.
        body.rowconfigure(2, weight=1, minsize=60)

        header = ttk.Frame(body)
        header.grid(row=0, column=0, sticky='ew', pady=(0, 14))
        header.columnconfigure(0, weight=1)
        ttk.Label(header, text='ULTRON', style='Title.TLabel').grid(row=0, column=0, sticky='w')
        ttk.Label(header, text='LOCAL COMPANION   /   v0.3.1', style='Muted.TLabel').grid(row=1, column=0, sticky='w')
        self.clear_btn = ttk.Button(header, text='+  New chat', command=self.clear)
        self.clear_btn.grid(row=0, column=1, rowspan=2, sticky='e')

        settings = ttk.Frame(body, style='Panel.TFrame', padding=(12, 10))
        settings.grid(row=1, column=0, sticky='ew', pady=(0, 12))
        settings.columnconfigure(0, weight=1)
        settings.columnconfigure(1, weight=1)
        ttk.Label(settings, text='AI MODEL', style='PanelMuted.TLabel').grid(row=0, column=0, sticky='w', padx=(0, 8))
        ttk.Label(settings, text='VOICE', style='PanelMuted.TLabel').grid(row=0, column=1, sticky='w', padx=(0, 8))
        # Prefer Gemma for everyday conversations.
        # Model discovery populates the available alternatives at startup.
        self.model = tk.StringVar(value='gemma3:4b')
        self.model_box = ttk.Combobox(settings, textvariable=self.model, state='readonly', width=13, values=('gemma3:4b',))
        self.model_box.grid(row=1, column=0, sticky='ew', padx=(0, 10), pady=(4, 0))
        self.voice = tk.StringVar(value=VOICES[0])
        self.voice_box = ttk.Combobox(settings, textvariable=self.voice, values=VOICES, state='readonly', width=12)
        self.voice_box.grid(row=1, column=1, sticky='ew', padx=(0, 10), pady=(4, 0))
        self.preview_btn = ttk.Button(settings, text='Test voice', command=self.preview)
        self.preview_btn.grid(row=1, column=2, sticky='ew', padx=(0, 10), pady=(4, 0))
        self.mute = tk.BooleanVar(value=False)
        ttk.Checkbutton(settings, text='Mute', variable=self.mute, style='Panel.TCheckbutton').grid(row=1, column=3, sticky='e', pady=(4, 0))

        humor_row = ttk.Frame(settings, style='Panel.TFrame')
        humor_row.grid(row=2, column=0, columnspan=4, sticky='ew', pady=(13, 0))
        humor_row.columnconfigure(1, weight=1)
        self.humor = tk.IntVar(value=35)
        self.humor_label = ttk.Label(humor_row, text='Humour 35%', style='Panel.TLabel', width=13)
        self.humor_label.grid(row=0, column=0, sticky='w')
        ttk.Scale(humor_row, from_=0, to=100, variable=self.humor,
                  command=lambda v: self.humor_label.configure(text=f'Humour {int(float(v))}%')).grid(row=0, column=1, sticky='ew', padx=8)
        ttk.Label(humor_row, text='Playful', style='PanelMuted.TLabel').grid(row=0, column=2, sticky='e')

        # Audio device selectors allow independent control
        # of microphone input and ULTRON's voice output.
        audio_row = ttk.Frame(settings, style='Panel.TFrame')
        audio_row.grid(row=3, column=0, columnspan=4,
                       sticky='ew', pady=(13, 0))
        audio_row.columnconfigure(0, weight=1)
        audio_row.columnconfigure(1, weight=1)

        self.input_devices = {'System Default': None}
        self.output_devices = {'System Default': None}
        self.input_device = tk.StringVar(value='System Default')
        self.output_device = tk.StringVar(value='System Default')

        ttk.Label(audio_row, text='MICROPHONE INPUT',
                  style='PanelMuted.TLabel').grid(row=0, column=0, sticky='w')
        ttk.Label(audio_row, text='AUDIO OUTPUT',
                  style='PanelMuted.TLabel').grid(row=0, column=1, sticky='w')

        self.input_box = ttk.Combobox(
            audio_row, textvariable=self.input_device,
            values=('System Default',), state='readonly', width=25
        )
        self.input_box.grid(row=1, column=0, sticky='ew',
                            padx=(0, 10), pady=(4, 0))

        self.output_box = ttk.Combobox(
            audio_row, textvariable=self.output_device,
            values=('System Default',), state='readonly', width=25
        )
        self.output_box.grid(row=1, column=1, sticky='ew',
                             padx=(0, 10), pady=(4, 0))

        self.refresh_audio_btn = ttk.Button(
            audio_row, text='Refresh devices', command=self.refresh_audio_devices
        )
        self.refresh_audio_btn.grid(row=1, column=2, sticky='ew', pady=(4, 0))
        self.input_box.bind('<<ComboboxSelected>>', self.apply_audio_devices)
        self.output_box.bind('<<ComboboxSelected>>', self.apply_audio_devices)

        transcript = ttk.Frame(body, style='Panel.TFrame', padding=(1, 1))
        transcript.grid(row=2, column=0, sticky='nsew')
        transcript.columnconfigure(0, weight=1)
        transcript.rowconfigure(0, weight=1)
        self.log = tk.Text(transcript, wrap='word', width=1, height=1,
                           font=('Segoe UI', 11), bg=PANEL, fg=TEXT,
                           insertbackground=TEXT, selectbackground='#36537b',
                           relief='flat', borderwidth=0, highlightthickness=0,
                           padx=16, pady=14, spacing1=2, spacing3=3, state='disabled')
        self.log.grid(row=0, column=0, sticky='nsew')
        scroll = ttk.Scrollbar(transcript, orient='vertical', command=self.log.yview)
        scroll.grid(row=0, column=1, sticky='ns')
        self.log.configure(yscrollcommand=scroll.set)
        for name, color in (('ULTRON', ACCENT), ('You', '#9dd8bf'), ('System', MUTED)):
            self.log.tag_config(name, foreground=color, font=('Segoe UI', 10, 'bold'), spacing1=5, spacing3=4)
        self.log.tag_config('body', foreground=TEXT, spacing3=8)

        composer = ttk.Frame(body)
        composer.grid(row=3, column=0, sticky='ew', pady=(12, 0))
        composer.columnconfigure(0, weight=1)
        self.entry = ttk.Entry(composer, font=('Segoe UI', 11), width=1)
        self.entry.grid(row=0, column=0, sticky='ew', padx=(0, 8), ipady=3)
        self.entry.bind('<Return>', lambda e: self.send())
        self.mic_btn = ttk.Button(composer, text='Start mic', command=self.mic, width=13)
        self.mic_btn.grid(row=0, column=1, padx=(0, 8), sticky='ns')
        self.send_btn = ttk.Button(composer, text='Send', command=self.send, style='Accent.TButton', width=8)
        self.send_btn.grid(row=0, column=2, sticky='ns')
        # Allow continuous voice conversations independently
        # of the existing manual microphone controls.
        self.hands_free_btn = ttk.Button(
            composer,
            text='Hands-free: OFF',
            command=self.toggle_hands_free
        )
        self.hands_free_btn.grid(
            row=0, column=3, padx=(8, 0), sticky='ns'
        )

        bottom = ttk.Frame(body)
        bottom.grid(row=4, column=0, sticky='ew', pady=(9, 0))
        bottom.columnconfigure(0, weight=1)
        self.status = tk.StringVar(value='Connecting to Ollama...')
        ttk.Label(bottom, textvariable=self.status, style='Muted.TLabel').grid(row=0, column=0, sticky='w')
        ttk.Label(bottom, text='Enter to send', style='Muted.TLabel').grid(row=0, column=1, sticky='e', padx=(8, 0))

        self.append('System', 'Ready when you are. Type a message or start your microphone.')
        self.refresh_audio_devices()
        # Set a sensible initial size and center the window. Explicit small text
        # dimensions prevent Tk's natural text size from pushing controls out.
        root.update_idletasks()
        min_w = max(650, root.winfo_reqwidth())
        min_h = max(430, root.winfo_reqheight())
        screen_w, screen_h = root.winfo_screenwidth(), root.winfo_screenheight()
        width = max(min_w, min(900, screen_w - 60))
        height = max(min_h, min(650, screen_h - 100))
        root.minsize(min_w, min_h)
        root.geometry(f'{width}x{height}+{max(0, (screen_w-width)//2)}+{max(0, (screen_h-height)//2-25)}')
        self.entry.focus()
        self.poll_timer = self.root.after(80, self.poll)
        self.set_busy(True)
        self.work(self.connect)
        root.protocol('WM_DELETE_WINDOW', self.close)

    # Define the colours, fonts, and interaction states for Tkinter widgets.
    # Window setup applies these styles before creating the chat controls.
    def configure_styles(self):
        style = ttk.Style(self.root)
        style.theme_use('clam')
        style.configure('.', font=('Segoe UI', 10), background=BG, foreground=TEXT)
        style.configure('TFrame', background=BG)
        style.configure('Panel.TFrame', background=PANEL)
        style.configure('TLabel', background=BG, foreground=TEXT)
        style.configure('Title.TLabel', background=BG, foreground=TEXT, font=('Segoe UI', 23, 'bold'))
        style.configure('Muted.TLabel', background=BG, foreground=MUTED, font=('Segoe UI', 9))
        style.configure('Panel.TLabel', background=PANEL, foreground=TEXT)
        style.configure('PanelMuted.TLabel', background=PANEL, foreground=MUTED, font=('Segoe UI', 9))
        style.configure('TButton', background='#273243', foreground=TEXT, bordercolor=BORDER,
                        lightcolor='#273243', darkcolor='#273243', padding=(11, 7), relief='flat')
        style.map('TButton', background=[('disabled', PANEL), ('pressed', '#344966'), ('active', '#35455b')],
                  foreground=[('disabled', '#718096'), ('!disabled', TEXT)])
        style.configure('Accent.TButton', background=BLUE, bordercolor=BLUE, lightcolor=BLUE, darkcolor=BLUE,
                        foreground='#ffffff', padding=(11, 7))
        style.map('Accent.TButton', background=[('disabled', PANEL), ('pressed', '#274a7d'), ('active', '#4272b5')],
                  foreground=[('disabled', '#718096'), ('!disabled', '#ffffff')])
        style.configure('TEntry', fieldbackground=INPUT, foreground=TEXT, insertcolor=TEXT,
                        bordercolor=BORDER, lightcolor=INPUT, darkcolor=INPUT, padding=(10, 6))
        style.map('TEntry', bordercolor=[('focus', ACCENT)])
        style.configure('TCombobox', fieldbackground=INPUT, background=INPUT, foreground=TEXT,
                        arrowcolor=MUTED, bordercolor=BORDER, lightcolor=INPUT, darkcolor=INPUT,
                        selectbackground=INPUT, selectforeground=TEXT, padding=5)
        style.map('TCombobox', fieldbackground=[('readonly', INPUT)], selectbackground=[('readonly', INPUT)],
                  selectforeground=[('readonly', TEXT)], foreground=[('disabled', MUTED), ('readonly', TEXT)],
                  background=[('active', '#273243'), ('readonly', INPUT)])
        self.root.option_add('*TCombobox*Listbox.background', INPUT)
        self.root.option_add('*TCombobox*Listbox.foreground', TEXT)
        self.root.option_add('*TCombobox*Listbox.selectBackground', BLUE)
        self.root.option_add('*TCombobox*Listbox.selectForeground', TEXT)
        style.configure('Panel.TCheckbutton', background=PANEL, foreground=TEXT, indicatorcolor=INPUT)
        style.map('Panel.TCheckbutton', background=[('active', PANEL)], indicatorcolor=[('selected', BLUE), ('!selected', INPUT)])
        style.configure('Horizontal.TScale', background=ACCENT, troughcolor='#303b4c', bordercolor=PANEL,
                        lightcolor=ACCENT, darkcolor=ACCENT, sliderlength=18)
        style.map('Horizontal.TScale', background=[('active', '#d5e5ff')])
        style.configure('Vertical.TScrollbar', background='#39475c', troughcolor=PANEL, bordercolor=PANEL,
                        lightcolor='#39475c', darkcolor='#39475c', arrowcolor=MUTED, arrowsize=12)
        style.map('Vertical.TScrollbar', background=[('active', '#526783')])

    # Append a labelled message and scroll the transcript to it.
    # Startup messages and queued chat events use this to display updates.
    def append(self, who, text):
        self.log.configure(state='normal')
        self.log.insert('end', who + '\n', who)
        self.log.insert('end', text + '\n\n', 'body')
        self.log.see('end')
        self.log.configure(state='disabled')

    def set_busy(self, value):
        # Prevent overlapping microphone, playback and AI tasks
        # while allowing hands-free mode to be switched off.
        self.busy = value

        for b in (
            self.send_btn,
            self.mic_btn,
            self.clear_btn,
            self.preview_btn
        ):
            b.configure(state='disabled' if value else 'normal')

        self.model_box.configure(state='disabled' if value else 'readonly')
        self.hands_free_btn.configure(
            state='normal'
            if self.hands_free or not (value or self.recording)
            else 'disabled'
        )
        self.update_audio_controls()

    # Start a background thread for the supplied task.
    # Ollama requests and audio processing use this to keep the window responsive.
    def work(self, task, *args):
        # Run the task and queue errors and a completion event.
        # The UI thread polls these events to report failures and re-enable controls.
        def run():
            try: task(*args)
            except Exception as e: self.events.put(('error',str(e)))
            finally: self.events.put(('done',None))
        threading.Thread(target=run,daemon=True).start()

    # Fetch local Ollama models and queue the list for the window.
    # Startup uses these names to populate the model picker.
    def connect(self):
        names = chat.models()
        if not names: raise RuntimeError('No local models found. Check ollama list and storage path.')
        self.events.put(('models',names))

    def refresh_audio_devices(self):
        # Populate the dropdowns while preserving valid existing selections.
        if self.busy or self.recording:
            return

        try:
            inputs, outputs = self.audio.get_devices()
        except Exception as e:
            self.append('System', f'Audio discovery failed: {e}')
            return

        self.input_devices = inputs
        self.output_devices = outputs
        self.input_box.configure(values=list(inputs))
        self.output_box.configure(values=list(outputs))

        if self.input_device.get() not in inputs:
            self.input_device.set('System Default')
        if self.output_device.get() not in outputs:
            self.output_device.set('System Default')

        self.apply_audio_devices()

    def apply_audio_devices(self, event=None):
        # Pass the selected device IDs to the audio backend.
        if self.busy or self.recording:
            return

        self.audio.input_device = self.input_devices.get(self.input_device.get())
        self.audio.output_device = self.output_devices.get(self.output_device.get())

    def update_audio_controls(self):
        # Prevent device changes during active audio tasks.
        locked = self.busy or self.recording
        self.input_box.configure(state='disabled' if locked else 'readonly')
        self.output_box.configure(state='disabled' if locked else 'readonly')
        self.refresh_audio_btn.configure(state='disabled' if locked else 'normal')

    # Read the selected model, humour level, voice, and mute state.
    # Event handlers snapshot these values on the UI thread before starting workers.
    def settings(self):
        return (self.model.get(), self.humor.get(), self.voice.get(), self.mute.get())

    # Read the typed message and dispatch it to the reply worker.
    # The Send button and Enter key share this handler.
    def send(self):
        if self.busy or self.recording: return
        text = self.entry.get().strip()
        if not text: return
        self.entry.delete(0,'end'); self.set_busy(True); self.work(self.respond,text,self.settings())

    # Generate a reply, update conversation history, and play speech when enabled.
    # Typed messages and recognised speech use this same conversation flow.
    def respond(self, text, settings, barge_in=False):
        model, humor, voice, mute = settings

        self.events.put(('message', ('You', text)))
        self.events.put(('status', 'Responding...'))

        start = time.perf_counter()

        answer = chat.reply(model, self.history, text, humor)
        answer = chat.clean_response(answer)

        self.history.extend([
            {'role': 'user', 'content': text},
            {'role': 'assistant', 'content': answer}
        ])
        self.history = self.history[-16:]

        elapsed = time.perf_counter() - start
        self.events.put(('message', ('ULTRON', answer)))

        interruption = None

        if not mute:
            self.events.put((
                'status',
                f'Speaking | AI response: {elapsed:.1f}s'
            ))

            # Enable interruption only during hands-free conversations.
            # Manual conversations retain their original playback behaviour.
            if barge_in:
                if not self.hands_free_stop.is_set():
                    interruption = self.speak_with_barge_in(answer, voice)
            else:
                self.audio.speak(answer, voice)

        self.events.put((
            'timing',
            f'Last AI response: {elapsed:.1f}s'
        ))

        return interruption

    def speak_with_barge_in(self, text, voice):
        # Run playback and microphone monitoring simultaneously
        # during hands-free replies.
        cancel = threading.Event()
        pause = threading.Event()
        finished = threading.Event()
        errors = []
        confirmed = None

        def playback():
            try:
                self.audio.speak(text, voice, stop_event=cancel, pause_event=pause)
            except Exception as error:
                errors.append(error)
            finally:
                finished.set()

        def interrupt():
            # Pause playback while the microphone continues
            # recording the user's interruption.
            if self.hands_free_stop.is_set():
                return
            pause.set()
            self.events.put(('status', 'Interrupted | Listening...'))

        worker = threading.Thread(target=playback, daemon=True)
        worker.start()

        try:
            while not finished.is_set() and not self.hands_free_stop.is_set():
                samples = self.audio.listen_once(
                    stop_event=self.hands_free_stop,
                    on_speech=interrupt,
                    idle_stop_event=finished
                )
                if not pause.is_set() or self.hands_free_stop.is_set():
                    break
                if len(samples):
                    self.events.put(('status', 'Checking interruption...'))
                    interruption = self.audio.transcribe(samples, interruption=True)
                    if interruption and not self.hands_free_stop.is_set():
                        confirmed = interruption
                        cancel.set()
                        break
                pause.clear()
                if not finished.is_set() and not self.hands_free_stop.is_set():
                    self.events.put(('status', 'Speaking...'))
        except Exception:
            cancel.set()
            raise
        finally:
            # Disabling hands-free closes microphone monitoring only.
            # Keep the current playback worker alive until the reply ends.
            pause.clear()
            worker.join()

        if errors:
            raise errors[0]

        return confirmed

    def toggle_hands_free(self):
        # Start or cancel continuous voice conversations
        # from the interface without overlapping audio tasks.
        if self.hands_free:
            self.hands_free = False
            self.hands_free_stop.set()
            self.hands_free_btn.configure(text='Hands-free: OFF')
            self.set_busy(self.busy)
            self.status.set('Hands-free off')
            return

        if self.busy or self.recording:
            return

        self.hands_free = True
        self.hands_free_stop.clear()
        self.hands_free_btn.configure(text='Hands-free: ON')
        self.start_hands_free_turn()

    def start_hands_free_turn(self):
        # Start one listening cycle using the current
        # conversation and voice settings.
        self.set_busy(True)
        self.status.set('Listening...')
        self.work(self.hands_free_turn, self.settings())

    def hands_free_turn(self, settings):
        # Capture the initial spoken message.
        samples = self.audio.listen_once(
            stop_event=self.hands_free_stop
        )

        if not len(samples) or self.hands_free_stop.is_set():
            return

        self.events.put(('status', 'Transcribing...'))
        text = self.audio.transcribe(samples)
        # Playback returns only confirmed transcripts, so each utterance is
        # transcribed once and a rejected interruption creates no chat turn.
        while text and not self.hands_free_stop.is_set():
            text = self.respond(text, settings, barge_in=True)

    # Toggle microphone recording and dispatch speech recognition when recording ends.
    # The microphone button and the recording timeout both use this handler.
    def mic(self):
        if self.busy: return
        if not self.recording:
            try: self.audio.start()
            except Exception as e: self.append('System',str(e)); return
            self.recording=True; self.mic_btn.configure(text='Stop & send'); self.status.set('Listening... (60 seconds maximum)')
            for b in (
                self.send_btn,
                self.clear_btn,
                self.preview_btn,
                self.hands_free_btn
            ):
                b.configure(state='disabled')
            self.record_timer=self.root.after(60000,self.mic)
            self.update_audio_controls()
        else:
            if self.record_timer is not None: self.root.after_cancel(self.record_timer); self.record_timer=None
            self.recording=False; self.mic_btn.configure(text='Start mic'); self.set_busy(True)
            self.work(self.recognize,self.settings())

    # Stop recording, transcribe the audio, and send any recognised text.
    # The microphone worker uses this to turn speech into a normal chat message.
    def recognize(self,settings):
        self.events.put(('status','Transcribing (first use may download Whisper)...'))
        text=self.audio.transcribe(self.audio.stop())
        if text: self.respond(text,settings)
        else: self.events.put(('message',('System','No clear speech detected. Try again.')))

    # Play a sample using the selected voice.
    # The Test voice button lets the user hear a voice before using it in chat.
    def preview(self):
        if self.busy or self.recording: return
        self.set_busy(True); self.status.set('Testing voice...'); self.work(self.audio.speak,'Hey. Everything seems to be working. What shall we talk about?',self.voice.get())

    # Clear conversation history and reset the transcript.
    # New chat uses this so the next reply starts without the previous context.
    def clear(self):
        if self.busy or self.recording: return
        self.history=[]; self.log.configure(state='normal'); self.log.delete('1.0','end'); self.log.configure(state='disabled'); self.append('System','New conversation started.')

    # Apply queued worker events and schedule the next poll.
    # Tkinter runs this on its UI thread so workers can report results safely.
    def poll(self):
        # Processes events from background workers on the main
        # UI thread, allowing safe updates to application settings.
        try:
            while True:
                kind, value = self.events.get_nowait()

                if kind == 'message':
                    self.append(*value)

                elif kind == 'error':
                    # Stop continuous listening after an error
                    # to prevent repeated failed recording attempts.
                    if self.hands_free:
                        self.toggle_hands_free()
                    self.append('System', value)
                    self.status.set('Error - see chat')

                elif kind in ('status', 'timing'):
                    self.status.set(value)

                elif kind == 'models':
                    self.model_box.configure(values=value)
                    if self.model.get() not in value:
                        self.model.set(value[0])
                    self.status.set('Ready')

                elif kind == 'done':
                    # Resume listening only after the previous
                    # response and voice playback have finished.
                    if self.hands_free:
                        self.start_hands_free_turn()
                    else:
                        self.set_busy(False)
                        if not self.status.get().startswith(
                            ('Last AI', 'Error')
                        ):
                            self.status.set('Ready')

        except queue.Empty:
            pass

        self.poll_timer = self.root.after(80, self.poll)

    # Stop active recording, cancel timers, and close the window when idle.
    # The window manager calls this to release the microphone and UI resources.
    def close(self):
        # Cancel automatic listening before closing the window.
        if self.hands_free:
            self.toggle_hands_free()
        if self.busy:
            self.status.set('Please finish the current turn before closing.'); return
        if self.recording:
            if self.record_timer is not None: self.root.after_cancel(self.record_timer)
            self.audio.stop()
        self.root.after_cancel(self.poll_timer)
        self.root.destroy()
