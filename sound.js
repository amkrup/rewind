// UI sounds, ported from Spaceship IDE by Chuanqi Sun, MIT License: https://github.com/chuanqisun/spaceship (src/text/sound/).
// Short synthesized voices on native Web Audio nodes: clicks are filtered noise, the model speaks in FM blips, a settled state ends
// on a plain sine. Pitches share one E-major pentatonic scale. Text generation itself is silent: it would never stop.

const MASTER_VOLUME = 0.7
const MAX_VOICES = 48 // beyond this, new voices are dropped so a burst of events cannot pile up work
const PAN_WIDTH = 0.85
const REVERB_SECONDS = 0.9
const NOISE_SECONDS = 2
const SILENCE = 1e-4
const STORAGE_KEY = "rewind-sound"

let graph
let isOn = localStorage.getItem(STORAGE_KEY) !== "off"
let isUnlocking = false
let voiceCount = 0

// Browsers only let a gesture start audio: build the graph now, resume it on the first pointer or key press.
export function startSound() {
  if (graph || typeof AudioContext === "undefined") return
  graph = createGraph()
  for (const type of ["pointerdown", "keydown"]) addEventListener(type, unlock, { capture: true })
}

export const isSoundOn = () => isOn

export function setSoundOn(on) {
  isOn = on
  localStorage.setItem(STORAGE_KEY, on ? "on" : "off")
  if (on) unlock()
  else graph?.context.suspend()
}

const PENTATONIC = [1, 9 / 8, 5 / 4, 3 / 2, 5 / 3]
const note = (degree) => 329.63 * 2 ** Math.floor(degree / 5) * PENTATONIC[((degree % 5) + 5) % 5] // note(0) = E4, note(5) = E5
const click = (f, gain, more = {}) => ({ filter: "bandpass", f, q: 3, decay: 0.005, gain, ...more })
const panAt = (clientX) => (clientX / innerWidth) * 2 - 1
const at = (x = innerWidth / 2, voices) => play(voices.map((voice) => ({ pan: panAt(x), ...voice })))

// Each takes the screen x the sound comes from, for stereo pan; the model's events come from the middle.
export const sounds = {
  hover: (x) => at(x, [{ filter: "highpass", f: 7000, q: 0.7, decay: 0.006, gain: 0.08 }]), // Spaceship: boxHover
  knot: (x) => at(x, [click(2400, 0.2), { f: note(10), decay: 0.03, gain: 0.07, delay: 0.01 }, { f: note(14), decay: 0.04, gain: 0.06, delay: 0.05 }]), // boxCreate
  strand: (depth, x) => at(x, [{ f: note(8 + Math.min(depth, 5) * 2), decay: 0.03, gain: 0.07 }]), // boxRevealed: a step higher per level
  chooserOpen: (x) =>
    at(x, [
      { filter: "highpass", f: 5000, decay: 0.006, gain: 0.18 },
      { filter: "highpass", f: 5000, decay: 0.006, gain: 0.18, delay: 0.045 },
      { f: note(12), decay: 0.03, gain: 0.05, delay: 0.045 },
    ]), // spawn
  chooserPick: (x) =>
    at(x, [click(1800, 0.3), click(3000, 0.2, { delay: 0.01 }), { f: note(10), decay: 0.04, gain: 0.08, delay: 0.015 }, { f: note(14), decay: 0.08, gain: 0.07, delay: 0.05 }]), // take
  chooserCancel: (x) =>
    at(x, [
      { filter: "highpass", f: 5000, decay: 0.006, gain: 0.18 },
      { filter: "highpass", f: 3500, decay: 0.006, gain: 0.12, delay: 0.04 },
    ]), // remove
  pause: (x) => at(x, [click(2200, 0.35), click(3200, 0.25, { delay: 0.012 })]), // knobGrab
  resume: (x) => at(x, [click(3200, 0.25), click(2200, 0.3, { delay: 0.012 })]), // knobRelease
  stop: (x) => at(x, [12, 9, 5].map((degree, i) => ({ f: note(degree), decay: 0.03, gain: 0.07, delay: i * 0.035 }))), // collapse
  done: (x) =>
    at(x, [
      { f: note(13), attack: 0.003, decay: 0.1, gain: 0.06 },
      { f: note(15), attack: 0.003, decay: 0.3, gain: 0.07, delay: 0.07 },
    ]), // pin: two notes resolving upward
  error: (x) =>
    at(x, [
      { f: 196, wave: "square", decay: 0.05, gain: 0.025 },
      { f: 196, wave: "square", decay: 0.05, gain: 0.025, delay: 0.08 },
    ]), // menuFailed
  toggle: (x) => at(x, [click(2800, 0.25, { decay: 0.004 })]), // boxHop
}

function play(voices) {
  if (!isPlayable()) return
  for (const voice of voices) {
    try {
      start(voice)
    } catch (error) {
      console.error(error) // sound is feedback, never control: a failure must not stop the interaction
    }
  }
}

function isPlayable() {
  return graph !== undefined && isOn && (graph.context.state === "running" || isUnlocking) && voiceCount < MAX_VOICES
}

function unlock() {
  if (!graph || !isOn || graph.context.state === "running") return
  isUnlocking = true
  graph.context.resume().finally(() => (isUnlocking = false))
}

// One voice: a tone (FM when `index` is set), or filtered white noise when `filter` is set. Times in seconds from now.
// The level rises linearly over `attack`, stays for `hold`, then falls exponentially to silence over `decay`.
function start(voice) {
  if (voiceCount >= MAX_VOICES) return
  const { context, master, reverb, noise } = graph
  const { f, to, filter, delay = 0, attack = filter ? 0.001 : 0.002, hold = 0, decay, gain, pan = 0, wet = 0 } = voice
  const t0 = context.currentTime + delay
  const end = t0 + attack + hold + decay
  const nodes = []
  const sources = []
  const add = (node) => (nodes.push(node), node)

  let head
  if (filter) {
    const source = add(new AudioBufferSourceNode(context, { buffer: noise }))
    const shaper = add(new BiquadFilterNode(context, { type: filter, Q: voice.q ?? 2 }))
    shaper.frequency.setValueAtTime(f, t0)
    if (to) shaper.frequency.exponentialRampToValueAtTime(to, t0 + (voice.glide ?? end - t0))
    source.connect(shaper)
    sources.push(source)
    head = shaper
  } else {
    const carrier = add(new OscillatorNode(context, { type: voice.wave ?? "sine" }))
    carrier.frequency.setValueAtTime(f, t0)
    if (to) carrier.frequency.exponentialRampToValueAtTime(to, t0 + (voice.glide ?? end - t0))
    if (voice.index) {
      const ratio = voice.ratio ?? 3.01
      const deviation = voice.index * f * ratio
      const modulator = add(new OscillatorNode(context, { frequency: f * ratio }))
      const depth = add(new GainNode(context))
      depth.gain.setValueAtTime(deviation, t0)
      depth.gain.exponentialRampToValueAtTime(deviation * 0.1 + 1, end)
      modulator.connect(depth).connect(carrier.frequency)
      sources.push(modulator)
    }
    sources.push(carrier)
    head = carrier
  }

  const level = add(new GainNode(context, { gain: 0 }))
  level.gain.setValueAtTime(0, t0)
  level.gain.linearRampToValueAtTime(gain, t0 + attack)
  if (hold) level.gain.setValueAtTime(gain, t0 + attack + hold)
  level.gain.exponentialRampToValueAtTime(SILENCE, end)
  const panner = add(new StereoPannerNode(context, { pan: Math.max(-1, Math.min(1, pan)) * PAN_WIDTH }))
  head.connect(level).connect(panner).connect(master)
  if (wet > 0) panner.connect(add(new GainNode(context, { gain: wet }))).connect(reverb)

  for (const source of sources) {
    if (source instanceof AudioBufferSourceNode) source.start(t0, Math.random() * (NOISE_SECONDS - 0.5))
    else source.start(t0)
    source.stop(end + 0.02)
  }
  voiceCount++
  sources.at(-1).onended = () => {
    voiceCount--
    for (const node of nodes) node.disconnect()
  }
}

function createGraph() {
  const context = new AudioContext({ latencyHint: "interactive" })
  const master = new GainNode(context, { gain: MASTER_VOLUME })
  const limiter = new DynamicsCompressorNode(context, { threshold: -14, knee: 6, ratio: 6, attack: 0.001, release: 0.08 })
  const reverb = new ConvolverNode(context, { buffer: roomOf(context) })
  master.connect(limiter).connect(context.destination)
  reverb.connect(master)
  return { context, master, reverb, noise: noiseOf(context) }
}

function noiseOf(context) {
  const buffer = context.createBuffer(1, context.sampleRate * NOISE_SECONDS, context.sampleRate)
  const samples = buffer.getChannelData(0)
  for (let i = 0; i < samples.length; i++) samples[i] = Math.random() * 2 - 1
  return buffer
}

// A small dark room: decaying noise whose highs die faster than its lows.
function roomOf(context) {
  const length = Math.floor(context.sampleRate * REVERB_SECONDS)
  const buffer = context.createBuffer(2, length, context.sampleRate)
  for (let channel = 0; channel < 2; channel++) {
    const samples = buffer.getChannelData(channel)
    let smoothed = 0
    for (let i = 0; i < length; i++) {
      const progress = i / length
      smoothed += (Math.random() * 2 - 1 - smoothed) * (0.9 - 0.75 * progress)
      samples[i] = smoothed * (1 - progress) ** 3
    }
  }
  return buffer
}
