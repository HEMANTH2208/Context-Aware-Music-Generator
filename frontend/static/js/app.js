(() => {
  // Navigation & Drawers
  const navNewBtn = document.getElementById("nav-new-btn");
  const presetChips = document.querySelectorAll(".preset-chip");
  const navHistoryBtn = document.getElementById("nav-history-btn");
  const navSettingsBtn = document.getElementById("nav-settings-btn");
  const infoDrawer = document.getElementById("info-drawer");
  const historyDrawer = document.getElementById("history-drawer");
  const closeDrawerBtn = document.getElementById("close-drawer-btn");
  const closeHistoryBtn = document.getElementById("close-history-btn");
  const modelInfoBody = document.getElementById("model-info-body");
  const historyList = document.getElementById("history-list");
  const historyCount = document.getElementById("history-count");

  // Mode Tabs & Status
  const tabComposer = document.getElementById("tab-composer");
  const tabClassic = document.getElementById("tab-classic");
  const modeComposer = document.getElementById("mode-composer");
  const modeClassic = document.getElementById("mode-classic");
  const statusDot = document.getElementById("status-dot");
  const statusText = document.getElementById("status-text");

  // Mode A Controls
  const composerForm = document.getElementById("composer-form");
  const ctxGenre = document.getElementById("ctx-genre");
  const ctxMood = document.getElementById("ctx-mood");
  const ctxSituation = document.getElementById("ctx-situation");
  const ctxEnergy = document.getElementById("ctx-energy");
  const ctxComplexity = document.getElementById("ctx-complexity");
  const ctxDurationPreset = document.getElementById("ctx-duration-preset");
  const ctxDuration = document.getElementById("ctx-duration");
  const ctxTempo = document.getElementById("ctx-tempo");
  const ctxTempoVal = document.getElementById("ctx-tempo-val");
  const ctxInstruments = document.getElementById("ctx-instruments");
  const composeBtn = document.getElementById("compose-btn");

  // Optional Reference Controls
  const useRefToggle = document.getElementById("use-reference-toggle");
  const refPanel = document.getElementById("reference-panel");
  const refFileInput = document.getElementById("ref-file-input");
  const analyzeRefBtn = document.getElementById("analyze-ref-btn");
  const removeRefBtn = document.getElementById("remove-ref-btn");
  const refResultBox = document.getElementById("ref-analysis-result");
  const refModeGroup = document.getElementById("ref-mode-group");
  const refModeSelect = document.getElementById("ref-mode");
  const refSimilarityOpts = document.getElementById("ref-similarity-opts");

  // Mode A Workspace
  const compTitle = document.getElementById("comp-title");
  const compSubtitle = document.getElementById("comp-subtitle");
  const compEmptyState = document.getElementById("comp-empty-state");
  const compWorkspace = document.getElementById("comp-workspace");
  const compIdBadge = document.getElementById("comp-id-badge");
  const compKey = document.getElementById("comp-key");
  const compTempo = document.getElementById("comp-tempo");
  const compDuration = document.getElementById("comp-duration");
  const compModel = document.getElementById("comp-model");
  const compTracks = document.getElementById("comp-tracks");
  const compNovelty = document.getElementById("comp-novelty");
  const limitationsBanner = document.getElementById("limitations-banner");
  const timelineCanvas = document.getElementById("timeline-canvas");
  const chordStrip = document.getElementById("chord-strip");
  const chordCount = document.getElementById("chord-count");

  const compPlayBtn = document.getElementById("comp-play-btn");
  const compPauseBtn = document.getElementById("comp-pause-btn");
  const compStopBtn = document.getElementById("comp-stop-btn");
  const regenMelodyBtn = document.getElementById("regen-melody-btn");
  const regenChordsBtn = document.getElementById("regen-chords-btn");
  const regenBassBtn = document.getElementById("regen-bass-btn");
  const newVariationBtn = document.getElementById("new-variation-btn");
  const compDownloadBtn = document.getElementById("comp-download-btn");

  const playTrackMelody = document.getElementById("play-track-melody");
  const playTrackChords = document.getElementById("play-track-chords");
  const playTrackBass = document.getElementById("play-track-bass");
  const playBassWrap = document.getElementById("play-bass-wrap");
  const playPercWrap = document.getElementById("play-perc-wrap");
  const playTrackPerc = document.getElementById("play-track-perc");
  const timelineLegend = document.getElementById("timeline-legend");

  // Mode B (Classic) Controls
  const classicForm = document.getElementById("classic-form");
  const classicNotes = document.getElementById("classic-notes");
  const classicTemp = document.getElementById("classic-temp");
  const classicTempo = document.getElementById("classic-tempo");
  const classicNotesVal = document.getElementById("classic-notes-val");
  const classicTempVal = document.getElementById("classic-temp-val");
  const classicTempoVal = document.getElementById("classic-tempo-val");
  const classicGenerateBtn = document.getElementById("classic-generate-btn");
  const classicEmpty = document.getElementById("classic-empty");
  const classicResult = document.getElementById("classic-result");
  const classicFilename = document.getElementById("classic-filename");
  const classicCount = document.getElementById("classic-count");
  const classicResTempo = document.getElementById("classic-res-tempo");
  const classicResTemp = document.getElementById("classic-res-temp");
  const classicNoteStrip = document.getElementById("classic-note-strip");
  const classicPlayBtn = document.getElementById("classic-play-btn");
  const classicStopBtn = document.getElementById("classic-stop-btn");
  const classicDownloadBtn = document.getElementById("classic-download-btn");

  // State
  let isBusy = false;
  let referenceFeatures = null;
  let currentComposition = null;
  let currentClassicMelody = null;
  const sessionCompositions = [];

  let activeSynths = [];
  let endTimer = null;
  let isPaused = false;

  function setStatus(state, message) {
    statusDot.className = "status-dot";
    if (state) statusDot.classList.add(state);
    statusText.textContent = message;
  }

  function stopAllAudio() {
    if (endTimer !== null) {
      clearTimeout(endTimer);
      endTimer = null;
    }
    if (typeof Tone !== "undefined") {
      Tone.Transport.stop();
      Tone.Transport.cancel(0);
    }
    for (const s of activeSynths) {
      try { s.dispose(); } catch (_) {}
    }
    activeSynths = [];
    isPaused = false;

    compPlayBtn.disabled = !currentComposition;
    compPauseBtn.disabled = true;
    compStopBtn.disabled = true;
    classicPlayBtn.disabled = !currentClassicMelody;
    classicStopBtn.disabled = true;
  }

  async function loadOptionsAndModels() {
    try {
      const res = await fetch("/api/options");
      const data = await res.json();
      modelInfoBody.innerHTML = "";
      const activeBox = document.createElement("div");
      activeBox.className = "info-box";
      activeBox.innerHTML = `<strong>Active Model:</strong> <code>${data.active_model_id}</code><br>
        <strong>Dataset-Learned Genres:</strong> ${(data.dataset_learned_genres || []).join(", ")}`;
      modelInfoBody.appendChild(activeBox);

      for (const m of data.models || []) {
        const box = document.createElement("div");
        box.className = "info-box";
        box.innerHTML = `<strong>${m.name}</strong> (${m.available ? "Ready" : "Not Trained"})<br>
          <span class="muted">${m.training_dataset}</span>`;
        modelInfoBody.appendChild(box);
      }
    } catch (_) {
      modelInfoBody.innerHTML = "<div class='info-box'>Unable to load model metadata.</div>";
    }
  }

  function drawTimeline(comp) {
    const ctx = timelineCanvas.getContext("2d");
    const w = timelineCanvas.width;
    const h = timelineCanvas.height;
    ctx.clearRect(0, 0, w, h);

    const totalSec = Math.max(Number(comp.duration_seconds) || 30, 1);
    const labelW = 68;
    const plotW = w - labelW - 12;
    const hasBass = (comp.bass_events || []).length > 0;
    const lanes = hasBass
      ? [
          { name: "Melody", y: 10 },
          { name: "Chords", y: 10 + (h - 20) / 3 },
          { name: "Bass", y: 10 + ((h - 20) / 3) * 2 },
        ]
      : [
          { name: "Melody", y: 10 },
          { name: "Chords", y: 10 + (h - 20) / 2 },
        ];
    const laneH = (h - 20) / lanes.length;

    ctx.font = "600 11px Inter, -apple-system, sans-serif";
    lanes.forEach((lane, idx) => {
      if (idx % 2 === 1) {
        ctx.fillStyle = "#F7F8FC";
        ctx.fillRect(labelW, lane.y, plotW, laneH);
      }
      ctx.strokeStyle = "#E5E7EF";
      ctx.beginPath();
      ctx.moveTo(labelW, lane.y + laneH);
      ctx.lineTo(w - 12, lane.y + laneH);
      ctx.stroke();

      ctx.fillStyle = "#172033";
      ctx.fillText(lane.name, 10, lane.y + laneH / 2 + 4);
    });

    ctx.strokeStyle = "#E5E7EF";
    for (const ch of comp.chord_events || []) {
      const x = labelW + (ch.start_time / totalSec) * plotW;
      ctx.beginPath();
      ctx.moveTo(x, 12);
      ctx.lineTo(x, h - 12);
      ctx.stroke();
    }

    ctx.fillStyle = "#635BDB";
    for (const ev of comp.melody_events || []) {
      if (ev.is_rest || ev.pitch == null) continue;
      const x = labelW + (ev.start_time / totalSec) * plotW;
      const nw = Math.max(3, (ev.duration / totalSec) * plotW);
      const norm = Math.max(0, Math.min(1, (ev.pitch - 48) / 36));
      const ny = lanes[0].y + laneH - 8 - norm * (laneH - 14);
      ctx.fillRect(x, ny, nw, 6);
    }

    for (const ch of comp.chord_events || []) {
      const x = labelW + (ch.start_time / totalSec) * plotW;
      const cw = Math.max(6, (ch.duration / totalSec) * plotW);
      ctx.fillStyle = "#EFEDFF";
      ctx.fillRect(x + 1, lanes[1].y + 10, cw - 2, laneH - 20);
      ctx.strokeStyle = "#8B83F6";
      ctx.strokeRect(x + 1, lanes[1].y + 10, cw - 2, laneH - 20);
      ctx.fillStyle = "#172033";
      ctx.fillText(ch.symbol, x + 5, lanes[1].y + laneH / 2 + 4);
    }

    if (hasBass) {
      ctx.fillStyle = "#16A34A";
      for (const bv of comp.bass_events || []) {
        if (bv.is_rest || bv.pitch == null) continue;
        const x = labelW + (bv.start_time / totalSec) * plotW;
        const bw = Math.max(4, (bv.duration / totalSec) * plotW);
        const norm = Math.max(0, Math.min(1, (bv.pitch - 34) / 20));
        const by = lanes[2].y + laneH - 10 - norm * (laneH - 18);
        ctx.fillRect(x, by, bw, 7);
      }
    }
  }

  function renderComposition(comp) {
    currentComposition = comp;
    compEmptyState.classList.add("hidden");
    compWorkspace.classList.remove("hidden");

    compTitle.textContent = comp.title || "Generated Composition";
    compSubtitle.textContent = `${comp.context.situation} • ${comp.context.energy} Energy • ${comp.context.complexity}`;
    compIdBadge.textContent = `ID: ${comp.composition_id}`;
    compIdBadge.classList.remove("hidden");

    compKey.textContent = comp.suggested_key;
    compTempo.textContent = `${comp.tempo} BPM`;
    compDuration.textContent = `${comp.duration_seconds}s`;
    compModel.textContent = comp.model_id;

    const hasBass = Boolean(comp.instruments?.bass?.enabled && (comp.bass_events || []).length > 0);
    const hasPerc = Boolean(comp.instruments?.percussion?.enabled);

    const selectedInsts = comp.instruments?.selected || [
      comp.instruments?.melody?.name,
      comp.instruments?.chords?.name,
      hasBass ? "Bass" : null,
      hasPerc ? "Percussion" : null,
    ].filter(Boolean);
    compTracks.textContent = selectedInsts.join(", ");

    playBassWrap.classList.toggle("hidden", !hasBass);
    regenBassBtn.classList.toggle("hidden", !hasBass);
    playPercWrap.classList.toggle("hidden", !hasPerc);
    timelineLegend.textContent = hasBass ? "Melody • Chords • Bass" : "Melody • Chords";

    if (comp.novelty_report) {
      compNovelty.textContent = `${Math.round(comp.novelty_report.novelty_score * 100)}%`;
    } else {
      compNovelty.textContent = "-";
    }

    const lims = comp.context?.limitations || [];
    if (lims.length > 0) {
      limitationsBanner.textContent = lims[0];
      limitationsBanner.classList.remove("hidden");
    } else {
      limitationsBanner.classList.add("hidden");
    }

    chordStrip.innerHTML = "";
    const chords = comp.chord_events || [];
    chordCount.textContent = `${chords.length} measures`;
    for (const ch of chords) {
      const pill = document.createElement("span");
      pill.className = "chord-pill";
      pill.textContent = `${ch.symbol} (${ch.roman_numeral})`;
      chordStrip.appendChild(pill);
    }

    drawTimeline(comp);
    compPlayBtn.disabled = false;
    compPauseBtn.disabled = true;
    compStopBtn.disabled = true;
  }

  function addToSessionHistory(comp) {
    const existingIdx = sessionCompositions.findIndex(
      (c) => c.composition_id === comp.composition_id
    );
    if (existingIdx >= 0) {
      sessionCompositions[existingIdx] = comp;
    } else {
      sessionCompositions.unshift(comp);
    }
    historyCount.textContent = String(sessionCompositions.length);
    historyList.innerHTML = "";
    for (const item of sessionCompositions) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "btn btn-outline btn-sm";
      btn.textContent = `${item.title || item.context.genre} (${item.tempo} BPM)`;
      btn.addEventListener("click", () => {
        stopAllAudio();
        renderComposition(item);
        historyDrawer.classList.add("hidden");
      });
      historyList.appendChild(btn);
    }
  }

  function createInstrumentSynth(instName, isPoly) {
    const profiles = {
      Piano: { oscillator: { type: "triangle" }, envelope: { attack: 0.015, decay: 0.25, sustain: 0.3, release: 0.35 } },
      Guitar: { oscillator: { type: "fatsawtooth" }, envelope: { attack: 0.008, decay: 0.18, sustain: 0.12, release: 0.2 } },
      Strings: { oscillator: { type: "sawtooth" }, envelope: { attack: 0.18, decay: 0.2, sustain: 0.65, release: 0.55 } },
      Synthesizer: { oscillator: { type: "square" }, envelope: { attack: 0.02, decay: 0.15, sustain: 0.5, release: 0.25 } },
    };
    const cfg = profiles[instName] || profiles.Piano;
    return isPoly
      ? new Tone.PolySynth(Tone.Synth, cfg).toDestination()
      : new Tone.Synth(cfg).toDestination();
  }

  async function startCompositionPlayback() {
    if (!currentComposition) return;
    if (typeof Tone === "undefined") {
      setStatus("error", "Tone.js audio library failed to load.");
      return;
    }

    if (isPaused) {
      isPaused = false;
      Tone.Transport.start();
      compPlayBtn.disabled = true;
      compPauseBtn.disabled = false;
      compStopBtn.disabled = false;
      return;
    }

    stopAllAudio();
    await Tone.start();
    Tone.Transport.bpm.value = currentComposition.tempo;

    const melName = currentComposition.instruments?.melody?.name || "Piano";
    const chordName = currentComposition.instruments?.chords?.name || "Strings";
    const hasBass = Boolean(currentComposition.instruments?.bass?.enabled && (currentComposition.bass_events || []).length > 0);
    const hasPerc = Boolean(currentComposition.instruments?.percussion?.enabled);

    const melSynth = createInstrumentSynth(melName, false);
    melSynth.volume.value = -4;

    const chordSynth = createInstrumentSynth(chordName, true);
    chordSynth.volume.value = -13;

    const bassSynth = new Tone.MonoSynth({
      oscillator: { type: "triangle" },
      envelope: { attack: 0.02, decay: 0.15, sustain: 0.5, release: 0.2 },
    }).toDestination();
    bassSynth.volume.value = -8;

    const kickSynth = new Tone.MembraneSynth().toDestination();
    kickSynth.volume.value = -10;

    activeSynths = [melSynth, chordSynth, bassSynth, kickSynth];

    let maxEnd = 0;
    const offset = 0.05;

    if (playTrackMelody.checked) {
      for (const ev of currentComposition.melody_events || []) {
        const end = ev.start_time + ev.duration;
        if (end > maxEnd) maxEnd = end;
        if (ev.is_rest || ev.pitch == null) continue;
        const note = Tone.Frequency(ev.pitch, "midi").toNote();
        Tone.Transport.schedule((t) => melSynth.triggerAttackRelease(note, ev.duration, t), offset + ev.start_time);
      }
    }

    if (playTrackChords.checked) {
      const genre = currentComposition.context?.genre || "Folk";
      const energy = currentComposition.context?.energy || "Medium";
      const stepSec = (60.0 / currentComposition.tempo) * 0.5;
      for (const ch of currentComposition.chord_events || []) {
        const end = ch.start_time + ch.duration;
        if (end > maxEnd) maxEnd = end;
        const notes = (ch.pitches || []).map((p) => Tone.Frequency(p, "midi").toNote());
        if (notes.length === 0) continue;

        if ((genre === "Classical" || genre === "Electronic") && ch.duration >= stepSec * 3) {
          const arpStep = genre === "Electronic" ? stepSec : stepSec * 1.5;
          let tPos = ch.start_time;
          let idx = 0;
          while (tPos + 0.05 < end) {
            const n = notes[idx % notes.length];
            const d = Math.min(arpStep * 0.9, end - tPos);
            const schedTime = offset + tPos;
            Tone.Transport.schedule((t) => chordSynth.triggerAttackRelease(n, d, t), schedTime);
            tPos += arpStep;
            idx += 1;
          }
        } else if (genre === "Jazz" && ch.duration >= stepSec * 4) {
          const d1 = ch.duration * 0.4;
          const t2 = ch.start_time + ch.duration * 0.5;
          const d2 = ch.duration * 0.42;
          Tone.Transport.schedule((t) => chordSynth.triggerAttackRelease(notes, d1, t), offset + ch.start_time);
          Tone.Transport.schedule((t) => chordSynth.triggerAttackRelease(notes, d2, t), offset + t2);
        } else if (genre === "Pop" && (energy === "Medium" || energy === "High") && ch.duration >= stepSec * 4) {
          const beatSec = 60.0 / currentComposition.tempo;
          for (let tPos = ch.start_time; tPos + 0.05 < end; tPos += beatSec) {
            const d = Math.min(beatSec * 0.85, end - tPos);
            const schedTime = offset + tPos;
            Tone.Transport.schedule((t) => chordSynth.triggerAttackRelease(notes, d, t), schedTime);
          }
        } else {
          Tone.Transport.schedule((t) => chordSynth.triggerAttackRelease(notes, ch.duration, t), offset + ch.start_time);
        }
      }
    }

    if (hasBass && playTrackBass.checked) {
      for (const bv of currentComposition.bass_events || []) {
        const end = bv.start_time + bv.duration;
        if (end > maxEnd) maxEnd = end;
        if (bv.is_rest || bv.pitch == null) continue;
        const note = Tone.Frequency(bv.pitch, "midi").toNote();
        Tone.Transport.schedule((t) => bassSynth.triggerAttackRelease(note, bv.duration, t), offset + bv.start_time);
      }
    }

    if (hasPerc && playTrackPerc.checked) {
      const stepSec = (60.0 / currentComposition.tempo) * 0.5;
      const totalSteps = currentComposition.context?.total_steps || 32;
      for (let s = 0; s < totalSteps; s += 2) {
        const tPos = s * stepSec;
        const pitch = s % 8 === 0 || s % 8 === 4 ? "C2" : "G2";
        Tone.Transport.schedule((t) => kickSynth.triggerAttackRelease(pitch, "16n", t), offset + tPos);
      }
    }

    compPlayBtn.disabled = true;
    compPauseBtn.disabled = false;
    compStopBtn.disabled = false;
    Tone.Transport.start();

    endTimer = setTimeout(() => {
      stopAllAudio();
    }, (maxEnd + 0.4) * 1000);
  }

  function pauseCompositionPlayback() {
    if (typeof Tone !== "undefined") {
      Tone.Transport.pause();
      isPaused = true;
      compPlayBtn.disabled = false;
      compPauseBtn.disabled = true;
      compStopBtn.disabled = false;
    }
  }

  async function runApiAction(button, statusLabel, url, method = "POST", body = null) {
    if (isBusy) return null;
    isBusy = true;
    if (button) button.disabled = true;
    setStatus("busy", statusLabel);
    try {
      const opts = { method, headers: {} };
      if (body !== null) {
        opts.headers["Content-Type"] = "application/json";
        opts.body = JSON.stringify(body);
      }
      const res = await fetch(url, opts);
      const data = await res.json();
      if (!res.ok || !data.success) {
        throw new Error(data.error || "Request failed.");
      }
      return data;
    } catch (err) {
      setStatus("error", err.message);
      return null;
    } finally {
      isBusy = false;
      if (button) button.disabled = false;
    }
  }

  tabComposer.addEventListener("click", () => {
    stopAllAudio();
    tabComposer.classList.add("active");
    tabClassic.classList.remove("active");
    modeComposer.classList.remove("hidden");
    modeClassic.classList.add("hidden");
  });

  tabClassic.addEventListener("click", () => {
    stopAllAudio();
    tabClassic.classList.add("active");
    tabComposer.classList.remove("active");
    modeClassic.classList.remove("hidden");
    modeComposer.classList.add("hidden");
  });

  navSettingsBtn.addEventListener("click", () => {
    historyDrawer.classList.add("hidden");
    infoDrawer.classList.toggle("hidden");
  });
  closeDrawerBtn.addEventListener("click", () => infoDrawer.classList.add("hidden"));

  navHistoryBtn.addEventListener("click", () => {
    infoDrawer.classList.add("hidden");
    historyDrawer.classList.toggle("hidden");
  });
  closeHistoryBtn.addEventListener("click", () => historyDrawer.classList.add("hidden"));

  navNewBtn.addEventListener("click", () => {
    stopAllAudio();
    currentComposition = null;
    compWorkspace.classList.add("hidden");
    compEmptyState.classList.remove("hidden");
    compIdBadge.classList.add("hidden");
    compTitle.textContent = "Composition Stage";
    compSubtitle.textContent = "";
    setStatus("", "Ready");
  });

  presetChips.forEach((chip) => {
    chip.addEventListener("click", () => {
      ctxGenre.value = chip.dataset.genre || "Folk";
      ctxMood.value = chip.dataset.mood || "Calm";
      ctxSituation.value = chip.dataset.situation || "General background music";
      ctxEnergy.value = chip.dataset.energy || "Medium";
      if (chip.dataset.tempo) {
        ctxTempo.value = chip.dataset.tempo;
        ctxTempoVal.textContent = `${chip.dataset.tempo} BPM`;
      }
      setStatus("", `Preset loaded: ${chip.textContent}`);
    });
  });

  ctxTempo.addEventListener("input", () => {
    ctxTempoVal.textContent = `${ctxTempo.value} BPM`;
  });

  ctxDurationPreset.addEventListener("change", () => {
    if (ctxDurationPreset.value !== "custom") {
      ctxDuration.value = ctxDurationPreset.value;
    }
  });

  useRefToggle.addEventListener("change", () => {
    refPanel.classList.toggle("hidden", !useRefToggle.checked);
    if (!useRefToggle.checked) {
      referenceFeatures = null;
    }
  });

  analyzeRefBtn.addEventListener("click", async () => {
    const file = refFileInput.files[0];
    if (!file) {
      setStatus("error", "Please select a MIDI, MP3, or WAV file first.");
      return;
    }
    const formData = new FormData();
    formData.append("file", file);
    analyzeRefBtn.disabled = true;
    setStatus("busy", "Extracting reference notes...");
    try {
      const res = await fetch("/api/reference/analyze", { method: "POST", body: formData });
      const data = await res.json();
      if (!res.ok || !data.success) {
        throw new Error(data.error || "Reference analysis failed.");
      }
      referenceFeatures = data.features;
      const warnText = (referenceFeatures.warnings || [])[0] || "";
      refResultBox.innerHTML = `<strong>${referenceFeatures.filename}</strong> (${referenceFeatures.source_type.toUpperCase()})<br>
        Key: <strong>${referenceFeatures.estimated_key}</strong> &bull;
        Tempo: <strong>${referenceFeatures.tempo_bpm} BPM</strong> &bull;
        Extracted Notes: <strong>${referenceFeatures.note_count}</strong> &bull;
        REMI Tokens: <strong>${(referenceFeatures.remi_tokens || []).length}</strong>` +
        (warnText ? `<br><span class="muted">${warnText}</span>` : "");
      refResultBox.classList.remove("hidden");
      refModeGroup.classList.remove("hidden");
      refSimilarityOpts.classList.remove("hidden");
      removeRefBtn.classList.remove("hidden");
      setStatus("success", "Reference notes extracted");
    } catch (err) {
      referenceFeatures = null;
      setStatus("error", err.message);
    } finally {
      analyzeRefBtn.disabled = false;
    }
  });

  removeRefBtn.addEventListener("click", () => {
    referenceFeatures = null;
    refFileInput.value = "";
    refResultBox.classList.add("hidden");
    refModeGroup.classList.add("hidden");
    refSimilarityOpts.classList.add("hidden");
    removeRefBtn.classList.add("hidden");
    setStatus("", "Reference removed");
  });

  composerForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    stopAllAudio();
    const selectedInstruments = Array.from(
      ctxInstruments.querySelectorAll("input[type='checkbox']:checked")
    ).map((el) => el.value);

    const payload = {
      genre: ctxGenre.value,
      mood: ctxMood.value,
      situation: ctxSituation.value,
      energy: ctxEnergy.value,
      complexity: ctxComplexity.value,
      tempo: Number.parseInt(ctxTempo.value, 10),
      duration_seconds: Number.parseInt(ctxDuration.value, 10),
      instruments: selectedInstruments,
      reference_features: useRefToggle.checked ? referenceFeatures : null,
      reference_mode: useRefToggle.checked && referenceFeatures ? refModeSelect.value : "inspired",
      similarity_options: useRefToggle.checked && referenceFeatures ? {
        similar_tempo: document.getElementById("sim-tempo").checked,
        similar_harmony: document.getElementById("sim-harmony").checked,
        similar_rhythm: document.getElementById("sim-rhythm").checked,
        similar_energy: document.getElementById("sim-energy").checked,
      } : null,
    };

    const data = await runApiAction(composeBtn, "Composing multi-track arrangement...", "/api/compositions", "POST", payload);
    if (data && data.composition) {
      renderComposition(data.composition);
      addToSessionHistory(data.composition);
      setStatus("success", "Composition ready");
    }
  });

  regenMelodyBtn.addEventListener("click", async () => {
    if (!currentComposition) return;
    stopAllAudio();
    const data = await runApiAction(
      regenMelodyBtn,
      "Regenerating melody (preserving chords & bass)...",
      `/api/compositions/${currentComposition.composition_id}/regenerate-melody`,
      "POST",
      {}
    );
    if (data && data.composition) {
      renderComposition(data.composition);
      setStatus("success", "Melody regenerated");
    }
  });

  regenChordsBtn.addEventListener("click", async () => {
    if (!currentComposition) return;
    stopAllAudio();
    const data = await runApiAction(
      regenChordsBtn,
      "Regenerating chord progression...",
      `/api/compositions/${currentComposition.composition_id}/regenerate-chords`,
      "POST",
      { preserve_melody: true }
    );
    if (data && data.composition) {
      renderComposition(data.composition);
      setStatus("success", "Chords regenerated");
    }
  });

  regenBassBtn.addEventListener("click", async () => {
    if (!currentComposition) return;
    stopAllAudio();
    const data = await runApiAction(
      regenBassBtn,
      "Regenerating bass line...",
      `/api/compositions/${currentComposition.composition_id}/regenerate-bass`,
      "POST",
      {}
    );
    if (data && data.composition) {
      renderComposition(data.composition);
      setStatus("success", "Bass regenerated");
    }
  });

  newVariationBtn.addEventListener("click", async () => {
    if (!currentComposition) return;
    stopAllAudio();
    const data = await runApiAction(
      newVariationBtn,
      "Creating new variation...",
      `/api/compositions/${currentComposition.composition_id}/variation`,
      "POST",
      {}
    );
    if (data && data.composition) {
      renderComposition(data.composition);
      addToSessionHistory(data.composition);
      setStatus("success", "New variation ready");
    }
  });

  compPlayBtn.addEventListener("click", startCompositionPlayback);
  compPauseBtn.addEventListener("click", pauseCompositionPlayback);
  compStopBtn.addEventListener("click", stopAllAudio);

  async function downloadMidi(url, filename) {
    try {
      const res = await fetch(url);
      if (!res.ok) throw new Error("Download failed.");
      const blob = await res.blob();
      const objUrl = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = objUrl;
      a.download = filename;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(objUrl);
    } catch (err) {
      setStatus("error", err.message);
    }
  }

  compDownloadBtn.addEventListener("click", () => {
    if (currentComposition) {
      downloadMidi(
        currentComposition.download_url,
        currentComposition.mp3_filename || currentComposition.midi_filename || "composition.mp3"
      );
    }
  });

  // Mode B (Classic) Handlers
  const syncClassicLabels = () => {
    classicNotesVal.textContent = classicNotes.value;
    classicTempVal.textContent = Number(classicTemp.value).toFixed(1);
    classicTempoVal.textContent = classicTempo.value;
  };
  classicNotes.addEventListener("input", syncClassicLabels);
  classicTemp.addEventListener("input", syncClassicLabels);
  classicTempo.addEventListener("input", syncClassicLabels);
  syncClassicLabels();

  classicForm.addEventListener("submit", async (e) => {
    e.preventDefault();
    stopAllAudio();
    const data = await runApiAction(classicGenerateBtn, "Generating classic melody...", "/api/generate", "POST", {
      num_notes: Number.parseInt(classicNotes.value, 10),
      temperature: Number.parseFloat(classicTemp.value),
      tempo: Number.parseInt(classicTempo.value, 10),
    });
    if (data) {
      currentClassicMelody = data;
      classicEmpty.classList.add("hidden");
      classicResult.classList.remove("hidden");
      classicFilename.textContent = data.filename;
      classicCount.textContent = String(data.num_notes);
      classicResTempo.textContent = `${data.tempo} BPM`;
      classicResTemp.textContent = Number(data.temperature).toFixed(1);
      classicNoteStrip.innerHTML = "";
      for (const ev of data.note_events || []) {
        const pill = document.createElement("span");
        pill.className = ev.is_rest ? "note-pill rest" : "note-pill";
        pill.textContent = ev.is_rest ? "REST" : ev.note_name;
        classicNoteStrip.appendChild(pill);
      }
      classicPlayBtn.disabled = false;
      classicStopBtn.disabled = true;
      setStatus("success", "Classic melody generated");
    }
  });

  classicPlayBtn.addEventListener("click", async () => {
    if (!currentClassicMelody || typeof Tone === "undefined") return;
    stopAllAudio();
    await Tone.start();
    Tone.Transport.bpm.value = currentClassicMelody.tempo;
    const synth = new Tone.Synth({ oscillator: { type: "triangle" } }).toDestination();
    activeSynths = [synth];
    let maxEnd = 0;
    for (const ev of currentClassicMelody.note_events || []) {
      const end = ev.start_time + ev.duration;
      if (end > maxEnd) maxEnd = end;
      if (ev.is_rest || ev.pitch == null) continue;
      const note = Tone.Frequency(ev.pitch, "midi").toNote();
      Tone.Transport.schedule((t) => synth.triggerAttackRelease(note, ev.duration, t), 0.05 + ev.start_time);
    }
    classicPlayBtn.disabled = true;
    classicStopBtn.disabled = false;
    Tone.Transport.start();
    endTimer = setTimeout(stopAllAudio, (maxEnd + 0.3) * 1000);
  });

  classicStopBtn.addEventListener("click", stopAllAudio);
  classicDownloadBtn.addEventListener("click", () => {
    if (currentClassicMelody) {
      downloadMidi(currentClassicMelody.download_url, currentClassicMelody.filename);
    }
  });

  loadOptionsAndModels();
})();
