(() => {
  const LIMITS = {
    minNotes: 50,
    maxNotes: 300,
    minTemp: 0.5,
    maxTemp: 1.5,
    minTempo: 60,
    maxTempo: 160,
  };

  const form = document.getElementById("generate-form");
  const numNotesInput = document.getElementById("num-notes");
  const temperatureInput = document.getElementById("temperature");
  const tempoInput = document.getElementById("tempo");

  const numNotesValue = document.getElementById("num-notes-value");
  const temperatureValue = document.getElementById("temperature-value");
  const tempoValue = document.getElementById("tempo-value");

  const generateBtn = document.getElementById("generate-btn");
  const statusDot = document.getElementById("status-dot");
  const statusText = document.getElementById("status-text");

  const emptyState = document.getElementById("empty-state");
  const melodyDetails = document.getElementById("melody-details");
  const metaFilename = document.getElementById("meta-filename");
  const metaNumNotes = document.getElementById("meta-num-notes");
  const metaTempo = document.getElementById("meta-tempo");
  const metaTemperature = document.getElementById("meta-temperature");
  const audibleCount = document.getElementById("audible-count");
  const noteStrip = document.getElementById("note-strip");

  const playBtn = document.getElementById("play-btn");
  const stopBtn = document.getElementById("stop-btn");
  const downloadBtn = document.getElementById("download-btn");

  let isGenerating = false;
  let currentMelody = null;
  let activeSynth = null;
  let scheduledEndTimer = null;

  function setStatus(state, message) {
    statusDot.className = "status-dot";
    if (state) {
      statusDot.classList.add(state);
    }
    statusText.textContent = message;
  }

  function updateSliderLabels() {
    numNotesValue.textContent = numNotesInput.value;
    temperatureValue.textContent = Number(temperatureInput.value).toFixed(1);
    tempoValue.textContent = tempoInput.value;
  }

  function validateInputs(numNotes, temperature, tempo) {
    if (!Number.isInteger(numNotes) || numNotes < LIMITS.minNotes || numNotes > LIMITS.maxNotes) {
      return `Number of notes must be between ${LIMITS.minNotes} and ${LIMITS.maxNotes}.`;
    }
    if (Number.isNaN(temperature) || temperature < LIMITS.minTemp || temperature > LIMITS.maxTemp) {
      return `Temperature must be between ${LIMITS.minTemp} and ${LIMITS.maxTemp}.`;
    }
    if (!Number.isInteger(tempo) || tempo < LIMITS.minTempo || tempo > LIMITS.maxTempo) {
      return `Tempo must be between ${LIMITS.minTempo} and ${LIMITS.maxTempo} BPM.`;
    }
    return null;
  }

  function stopPlayback() {
    if (scheduledEndTimer !== null) {
      clearTimeout(scheduledEndTimer);
      scheduledEndTimer = null;
    }
    if (typeof Tone !== "undefined") {
      Tone.Transport.stop();
      Tone.Transport.cancel(0);
    }
    if (activeSynth) {
      activeSynth.dispose();
      activeSynth = null;
    }
    playBtn.disabled = !currentMelody;
    stopBtn.disabled = true;
  }

  async function startPlayback() {
    if (!currentMelody || !Array.isArray(currentMelody.note_events)) {
      return;
    }
    if (typeof Tone === "undefined") {
      setStatus("error", "Audio playback library (Tone.js) failed to load.");
      return;
    }

    stopPlayback();

    await Tone.start();
    Tone.Transport.bpm.value = currentMelody.tempo;

    activeSynth = new Tone.Synth({
      oscillator: { type: "triangle" },
      envelope: { attack: 0.02, decay: 0.1, sustain: 0.4, release: 0.2 },
    }).toDestination();

    let totalDuration = 0;
    const baseTime = 0.05;

    for (const ev of currentMelody.note_events) {
      const start = Number(ev.start_time) || 0;
      const duration = Number(ev.duration) || 0.2;
      const end = start + duration;
      if (end > totalDuration) {
        totalDuration = end;
      }
      if (ev.is_rest || ev.pitch === null || ev.pitch === undefined) {
        continue;
      }

      const freq = Tone.Frequency(Number(ev.pitch), "midi").toNote();
      Tone.Transport.schedule((time) => {
        if (activeSynth) {
          activeSynth.triggerAttackRelease(freq, duration, time);
        }
      }, baseTime + start);
    }

    playBtn.disabled = true;
    stopBtn.disabled = false;
    Tone.Transport.start();

    scheduledEndTimer = setTimeout(() => {
      stopPlayback();
    }, (totalDuration + 0.25) * 1000);
  }

  function renderMelody(data) {
    currentMelody = data;
    emptyState.classList.add("hidden");
    melodyDetails.classList.remove("hidden");

    metaFilename.textContent = data.filename;
    metaNumNotes.textContent = String(data.num_notes);
    metaTempo.textContent = `${data.tempo} BPM`;
    metaTemperature.textContent = Number(data.temperature).toFixed(1);

    const events = Array.isArray(data.note_events) ? data.note_events : [];
    const audibleNotes = events.filter((ev) => !ev.is_rest).length;
    audibleCount.textContent = `${audibleNotes} audible notes / ${events.length} tokens`;

    noteStrip.innerHTML = "";
    for (const ev of events) {
      const pill = document.createElement("span");
      pill.className = ev.is_rest ? "note-pill rest" : "note-pill";
      pill.textContent = ev.is_rest ? "REST" : ev.note_name;
      noteStrip.appendChild(pill);
    }

    playBtn.disabled = false;
    stopBtn.disabled = true;
  }

  async function handleGenerate(event) {
    event.preventDefault();
    if (isGenerating) {
      return;
    }

    const numNotes = Number.parseInt(numNotesInput.value, 10);
    const temperature = Number.parseFloat(temperatureInput.value);
    const tempo = Number.parseInt(tempoInput.value, 10);

    const validationError = validateInputs(numNotes, temperature, tempo);
    if (validationError) {
      setStatus("error", validationError);
      return;
    }

    stopPlayback();
    isGenerating = true;
    generateBtn.disabled = true;
    setStatus("generating", "Generating melody...");

    try {
      const response = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          num_notes: numNotes,
          temperature: temperature,
          tempo: tempo,
        }),
      });

      const payload = await response.json();
      if (!response.ok || !payload.success) {
        throw new Error(payload.error || "Generation failed.");
      }

      renderMelody(payload);
      setStatus("success", "Generation successful");
    } catch (err) {
      setStatus("error", `Generation failed: ${err.message}`);
    } finally {
      isGenerating = false;
      generateBtn.disabled = false;
    }
  }

  async function handleDownload() {
    if (!currentMelody || !currentMelody.download_url) {
      return;
    }
    try {
      const response = await fetch(currentMelody.download_url);
      if (!response.ok) {
        const errData = await response.json().catch(() => ({}));
        throw new Error(errData.error || `Download failed (${response.status})`);
      }
      const blob = await response.blob();
      const url = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = url;
      link.download = currentMelody.filename || "generated_melody.mid";
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(url);
    } catch (err) {
      setStatus("error", `Download failed: ${err.message}`);
    }
  }

  numNotesInput.addEventListener("input", updateSliderLabels);
  temperatureInput.addEventListener("input", updateSliderLabels);
  tempoInput.addEventListener("input", updateSliderLabels);
  form.addEventListener("submit", handleGenerate);
  playBtn.addEventListener("click", startPlayback);
  stopBtn.addEventListener("click", stopPlayback);
  downloadBtn.addEventListener("click", handleDownload);

  updateSliderLabels();
  setStatus("", "Waiting");
})();
