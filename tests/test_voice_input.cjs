const { test } = require('node:test');
const assert = require('node:assert/strict');
const vm = require('node:vm');
const fs = require('node:fs');

function harness({ local = false, mediaDenied = false } = {}) {
  const timers = new Map();
  const intervals = new Map();
  let id = 0, now = 0;
  const captured = { sent: [], released: 0, transcriptions: 0 };
  class Recognition {
    constructor() { captured.recognition = this; }
    start() {}
    stop() { this.onend?.(); }
    abort() { captured.aborted = true; }
  }
  class Recorder {
    static isTypeSupported() { return true; }
    constructor() { captured.recorder = this; this.mimeType = 'audio/webm'; this.state = 'inactive'; }
    start() { this.state = 'recording'; }
    stop() {
      this.state = 'inactive';
      this.ondataavailable?.({ data: new Blob(['audio']) });
      this.onstop?.();
    }
  }
  class AudioContext {
    constructor() { this.state = 'running'; }
    async resume() {}
    async close() { this.state = 'closed'; }
    createMediaStreamSource() { return { connect() {} }; }
    createAnalyser() { return { getFloatTimeDomainData(samples) { samples.fill(captured.loud ? 0.1 : 0); } }; }
  }
  const button = { dataset: {}, attrs: {}, setAttribute(k, v) { this.attrs[k] = v; }, addEventListener() {} };
  const input = { value: '', readOnly: false };
  const status = {};
  const window = { SpeechRecognition: local ? null : Recognition, MediaRecorder: Recorder, AudioContext,
    speechSynthesis: { speaking: false, pending: false, cancel() {} } };
  const context = vm.createContext({ window, document: { documentElement: { lang: 'en' } },
    navigator: { mediaDevices: { async getUserMedia() {
      if (mediaDenied) throw Object.assign(new Error('denied'), { name: 'NotAllowedError' });
      return { getTracks: () => [{ stop() { captured.released++; } }] };
    } } }, MediaRecorder: Recorder, Blob, Float32Array, Date: { now: () => now },
    setTimeout(fn, delay) { timers.set(++id, { fn, delay }); return id; }, clearTimeout(id) { timers.delete(id); },
    setInterval(fn) { intervals.set(++id, fn); return id; }, clearInterval(id) { intervals.delete(id); } });
  vm.runInContext(fs.readFileSync('frontend/voice-input.js', 'utf8'), context);
  const voice = new window.VoiceInput({ button, input, status,
    isBusy: () => !!captured.busy,
    submit: async () => { captured.sent.push(input.value); input.value = ''; },
    transcribe: async () => { captured.transcriptions++; return 'local words'; } });
  const tick = async () => { for (let i = 0; i < 8; i++) await Promise.resolve(); };
  return { voice, button, input, status, captured, window, tick,
    result(text) { captured.recognition.onresult({ results: [[{ transcript: text }]] }); },
    timer(delay) { const item = [...timers].find(([, t]) => t.delay === delay); assert.ok(item); timers.delete(item[0]); item[1].fn(); },
    sample(loud, elapsed = 100) { captured.loud = loud; now += elapsed; [...intervals.values()].forEach(fn => fn()); } };
}

test('off, idle, active speech, and idle-after-speech have distinct states', () => {
  const h = harness();
  assert.equal(h.button.dataset.state, 'off');
  h.voice.toggle();
  assert.equal(h.button.dataset.state, 'idle');
  assert.equal(h.button.attrs['aria-pressed'], 'true');
  h.captured.recognition.onspeechstart();
  assert.equal(h.button.dataset.state, 'listening');
  h.captured.recognition.onspeechend();
  assert.equal(h.button.dataset.state, 'idle');
  h.voice.stop();
  assert.equal(h.button.dataset.state, 'off');
  assert.equal(h.input.readOnly, false);
});

test('interim text appears in the composer and the finished utterance sends once', async () => {
  const h = harness();
  h.input.value = 'Please';
  h.voice.toggle();
  h.result('book a');
  assert.equal(h.input.value, 'Please book a');
  h.result('book a meeting');
  h.timer(1600);
  await h.tick();
  assert.deepEqual(h.captured.sent, ['Please book a meeting']);
  assert.equal(h.captured.recognition.onend, null);
});

test('switching off preserves the draft and ignores late recognition results', async () => {
  const h = harness(); h.voice.toggle(); h.result('keep this');
  const lateResult = h.captured.recognition.onresult;
  const lateEnd = h.captured.recognition.onend;
  h.voice.stop();
  lateResult({ results: [[{ transcript: 'stale' }]] });
  lateEnd(); await h.tick();
  assert.equal(h.input.value, 'keep this');
  assert.deepEqual(h.captured.sent, []);
});

test('microphone waits through assistant speech instead of recording the reply', () => {
  const h = harness(); h.window.speechSynthesis.speaking = true; h.voice.toggle();
  assert.equal(h.captured.recognition, undefined);
  assert.equal(h.button.dataset.state, 'idle');
  h.window.speechSynthesis.speaking = false; h.timer(250);
  assert.ok(h.captured.recognition);
});

test('permission rejection switches off without submitting', () => {
  const h = harness(); h.voice.toggle();
  h.captured.recognition.onerror({ error: 'not-allowed' });
  assert.equal(h.voice.enabled, false);
  assert.match(h.status.textContent, /permission denied/);
  assert.deepEqual(h.captured.sent, []);
});

test('local fallback detects speech and silence, transcribes once, and releases audio', async () => {
  const h = harness({ local: true }); h.voice.toggle(); await h.tick();
  assert.equal(h.button.dataset.state, 'idle');
  h.sample(true); h.sample(true);
  assert.equal(h.button.dataset.state, 'listening');
  h.sample(false, 1500); await h.tick();
  assert.equal(h.captured.transcriptions, 1);
  assert.deepEqual(h.captured.sent, ['local words']);
  assert.ok(h.captured.released > 0);
});

test('local permission rejection resets state', async () => {
  const h = harness({ local: true, mediaDenied: true }); h.voice.toggle(); await h.tick();
  assert.equal(h.button.dataset.state, 'off');
  assert.equal(h.input.readOnly, false);
  assert.match(h.status.textContent, /permission denied/);
});

test('speech-service network errors fall back to local capture', async () => {
  const h = harness(); h.voice.toggle();
  h.captured.recognition.onerror({ error: 'network' }); await h.tick();
  assert.ok(h.captured.recorder);
  assert.equal(h.voice.preferLocal, true);
  h.voice.stop();
  assert.equal(h.captured.recorder.state, 'inactive');
  assert.deepEqual(h.captured.sent, []);
});
