/* Voice composer: one utterance per send, with capture paused during replies. */
class VoiceInput {
  constructor({ button, input, status, submit, transcribe, isBusy }) {
    Object.assign(this, { button, input, status, submit, transcribe, isBusy });
    this.enabled = false;
    this.generation = 0;
    this.cleanup = null;
    this.timer = null;
    this.preferLocal = false;
    this.render("off");
    button.addEventListener("click", () => this.toggle());
  }

  render(state, message = "") {
    this.button.dataset.state = state;
    this.button.setAttribute("aria-pressed", String(this.enabled));
    const label = this.enabled ? "Turn microphone off" : "Turn microphone on";
    this.button.setAttribute("aria-label", label);
    this.button.title = label;
    this.status.textContent = message || {
      off: "", idle: "Mic on · speak when ready", listening: "Listening…",
      processing: "Finishing your message…",
    }[state];
  }

  toggle() {
    if (this.enabled) return this.stop();
    this.enabled = true;
    window.speechSynthesis?.cancel();
    this.resume();
  }

  stop(message = "") {
    this.enabled = false;
    this.generation++;
    clearTimeout(this.timer);
    this.cleanup?.();
    this.cleanup = null;
    this.input.readOnly = false;
    this.render("off", message);
  }

  resume() {
    if (!this.enabled) return;
    if (this.isBusy() || window.speechSynthesis?.speaking || window.speechSynthesis?.pending) {
      this.render("idle", "Mic on · waiting for the reply");
      this.timer = setTimeout(() => this.resume(), 250);
      return;
    }
    const generation = ++this.generation;
    const prefix = this.input.value.trim();
    this.input.readOnly = true;
    this.render("idle");
    const Recognition = window.SpeechRecognition || window.webkitSpeechRecognition;
    if (Recognition && !this.preferLocal) this.recognize(Recognition, generation, prefix);
    else this.record(generation, prefix);
  }

  current(generation) {
    return this.enabled && generation === this.generation;
  }

  preview(prefix, text) {
    this.input.value = [prefix, text.trim()].filter(Boolean).join(" ");
    this.input.scrollLeft = this.input.scrollWidth;
  }

  async finish(generation, prefix, text) {
    if (!this.current(generation)) return;
    this.cleanup?.();
    this.cleanup = null;
    this.input.readOnly = false;
    if (text.trim()) {
      this.preview(prefix, text);
      this.render("idle", "Mic on · sending your message");
      try {
        await this.submit();
      } catch (error) {
        this.stop(error.message || "Couldn't send. Your text is still in the box.");
        return;
      }
    }
    if (this.current(generation)) this.timer = setTimeout(() => this.resume(), 300);
  }

  recognize(Recognition, generation, prefix) {
    const recognition = new Recognition();
    recognition.lang = document.documentElement.lang || "en-US";
    recognition.interimResults = true;
    recognition.continuous = true;
    let text = "";
    let silenceTimer;
    let limitTimer;
    let stopped = false;
    const finishCapture = () => {
      if (stopped || !this.current(generation)) return;
      stopped = true;
      clearTimeout(silenceTimer);
      clearTimeout(limitTimer);
      this.render("processing");
      recognition.stop(); // Flush the final result before onend submits it.
    };
    this.cleanup = () => {
      clearTimeout(silenceTimer);
      clearTimeout(limitTimer);
      recognition.onend = recognition.onresult = recognition.onerror = null;
      recognition.onspeechstart = recognition.onspeechend = null;
      recognition.abort();
    };
    recognition.onspeechstart = () => {
      if (!this.current(generation) || stopped) return;
      clearTimeout(silenceTimer);
      this.render("listening");
    };
    recognition.onspeechend = () => {
      if (!this.current(generation) || stopped) return;
      this.render("idle", "Mic on · finishing your sentence");
      clearTimeout(silenceTimer);
      silenceTimer = setTimeout(finishCapture, 1400);
    };
    recognition.onresult = (event) => {
      if (!this.current(generation)) return;
      text = Array.from(event.results, result => result[0].transcript).join(" ").trim();
      this.preview(prefix, text);
      if (!stopped) {
        this.render("listening");
        clearTimeout(silenceTimer);
        silenceTimer = setTimeout(finishCapture, 1600);
      }
    };
    recognition.onerror = (event) => {
      if (!this.current(generation)) return;
      if (event.error === "no-speech") return; // onend restarts the idle listener.
      if (["network", "service-not-allowed", "language-not-supported"].includes(event.error)) {
        this.cleanup?.();
        this.cleanup = null;
        this.preferLocal = true;
        this.input.value = prefix;
        this.render("idle", "Using local transcription · speak when ready");
        this.record(generation, prefix);
      } else {
        this.stop(event.error === "not-allowed"
          ? "Microphone permission denied. Allow it in your browser, then try again."
          : "Voice input stopped. Check your microphone and try again.");
      }
    };
    recognition.onend = () => this.finish(generation, prefix, text);
    try {
      recognition.start();
      limitTimer = setTimeout(finishCapture, 60000);
    } catch (error) {
      this.stop("Couldn't start voice input. Please try again.");
    }
  }

  async record(generation, prefix) {
    let stream;
    let context;
    let interval;
    let recorder;
    let cancelled = false;
    const release = () => {
      clearInterval(interval);
      stream?.getTracks().forEach(track => track.stop());
      if (context && context.state !== "closed") context.close().catch(() => {});
    };
    this.cleanup = () => {
      cancelled = true;
      if (recorder) {
        recorder.onstop = recorder.onerror = recorder.ondataavailable = null;
        if (recorder.state !== "inactive") recorder.stop();
      }
      release();
    };
    try {
      if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
        throw new Error("Voice input needs a supported browser on localhost or HTTPS.");
      }
      stream = await navigator.mediaDevices.getUserMedia({ audio: true });
      if (cancelled || !this.current(generation)) { release(); return; }
      const AudioContext = window.AudioContext || window.webkitAudioContext;
      context = new AudioContext();
      await context.resume();
      if (cancelled || !this.current(generation)) { release(); return; }
      const analyser = context.createAnalyser();
      analyser.fftSize = 2048;
      context.createMediaStreamSource(stream).connect(analyser);
      const samples = new Float32Array(analyser.fftSize);
      const mimeType = ["audio/webm;codecs=opus", "audio/mp4", "audio/webm", "audio/ogg;codecs=opus"]
        .find(type => MediaRecorder.isTypeSupported(type));
      recorder = mimeType ? new MediaRecorder(stream, { mimeType }) : new MediaRecorder(stream);
      const chunks = [];
      let heardSpeech = false;
      let voiceFrames = 0;
      let lastSpeech = Date.now();
      const started = Date.now();
      recorder.ondataavailable = event => { if (event.data.size) chunks.push(event.data); };
      recorder.onerror = () => this.stop("Recording failed. Please try again.");
      recorder.onstop = async () => {
        release();
        if (cancelled || !this.current(generation)) return;
        if (!heardSpeech) { this.stop("No speech detected. Tap the mic to try again."); return; }
        this.render("processing", "Transcribing locally…");
        try {
          const blob = new Blob(chunks, { type: recorder.mimeType || chunks[0]?.type || "audio/webm" });
          const text = await this.transcribe(blob);
          if (!this.current(generation)) return;
          if (!text.trim()) { this.stop("Didn't catch that. Tap the mic to try again."); return; }
          await this.finish(generation, prefix, text);
        } catch (error) {
          if (this.current(generation)) this.stop(error.message || "Transcription failed. Please try again.");
        }
      };
      recorder.start();
      this.render("idle", "Mic on · local transcription after you pause");
      interval = setInterval(() => {
        analyser.getFloatTimeDomainData(samples);
        const volume = Math.sqrt(samples.reduce((sum, value) => sum + value * value, 0) / samples.length);
        const now = Date.now();
        if (volume > 0.025) {
          voiceFrames++;
          if (voiceFrames >= 2) heardSpeech = true;
          lastSpeech = now;
          this.render("listening");
        } else {
          voiceFrames = 0;
          if (now - lastSpeech > 250) this.render("idle", "Mic on · waiting for speech");
        }
        if ((heardSpeech && now - lastSpeech > 1400) || now - started > 60000
            || (!heardSpeech && now - started > 20000)) {
          clearInterval(interval);
          recorder.stop();
        }
      }, 100);
    } catch (error) {
      release();
      if (this.current(generation)) this.stop(error.name === "NotAllowedError"
        ? "Microphone permission denied. Allow it in your browser, then try again."
        : error.message || "Couldn't access your microphone.");
    }
  }
}
window.VoiceInput = VoiceInput;
