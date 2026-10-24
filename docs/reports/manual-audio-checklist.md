# Manual Physical Audio Hardware Checklist

**Status**: `NOT PERFORMED` (Physical microphone and speaker loop verification requires a human operator present in front of the host hardware; automated live soak verification used file-driven speech injection and WAV sink recording in `artifacts/live_sessions/`.)

## Operator Verification Checklist

- [ ] **1. ALSA Capture Device Selection (`--list-devices`)**
  - Run `hal9000_inside --list-devices` and verify the physical microphone capture device is listed without ALSA underrun warnings.
- [ ] **2. Push-to-Talk (`SPACE`) and Half-Duplex Echo Suppression**
  - Run `hal9000_inside --local-engine intel-gpu` with physical speakers active.
  - Speak a short question ("What is our wingfoil wind range?") and verify HAL responds through the speakers without triggering false VAD self-interruption from acoustic speaker bleed.
- [ ] **3. Live Acoustic Barge-In / Stop**
  - While HAL is speaking a 2-sentence explanation, press `C` (or speak a barge-in stop phrase) and verify immediate audio playback cutoff (< 250 ms) with no trailing sentence fragments.
- [ ] **4. Deferred Spoken Second-Thought Follow-Up**
  - Ask a nuanced technical question, wait for the immediate local SmolLM3 reply to finish playing, remain silent while the remote reflection completes, and verify that if a `NECESSARY_CORRECTION` or `USEFUL_ADDITION` is emitted, it plays cleanly without overlapping user speech.
- [ ] **5. Keyboard Sleep Mode (`S`) and Wake Greeting**
  - Press `S` during idle listening to enter sleep mode, verify capture stops and background consolidation runs respecting the 30-second remote cadence, then press `S` again to wake and hear the spoken wake greeting.
