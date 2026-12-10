(function () {
  const state = {
    samples: [],
    uploadedBase64: null,
    activeStageIndex: 0,
    lastResult: null,
  };

  const els = {
    sampleSelect: document.getElementById("sampleSelect"),
    uploadInput: document.getElementById("uploadInput"),
    uploadStatus: document.getElementById("uploadStatus"),
    archSelect: document.getElementById("archSelect"),
    normSelect: document.getElementById("normSelect"),
    sizeSelect: document.getElementById("sizeSelect"),
    rotRange: document.getElementById("rotRange"),
    rotVal: document.getElementById("rotVal"),
    brightRange: document.getElementById("brightRange"),
    brightVal: document.getElementById("brightVal"),
    gradcamClassSelect: document.getElementById("gradcamClassSelect"),
    alphaRange: document.getElementById("alphaRange"),
    alphaVal: document.getElementById("alphaVal"),
    runInspectBtn: document.getElementById("runInspectBtn"),
    prevStageBtn: document.getElementById("prevStageBtn"),
    nextStageBtn: document.getElementById("nextStageBtn"),
    stagePills: document.getElementById("stagePills"),
    stageDetail: document.getElementById("stageDetail"),
    errorBanner: document.getElementById("errorBanner"),
    probBars: document.getElementById("probBars"),
    probMeta: document.getElementById("probMeta"),
    gradcamGrid: document.getElementById("gradcamGrid"),
    gradcamMeta: document.getElementById("gradcamMeta"),
    compareSelectA: document.getElementById("compareSelectA"),
    compareSelectB: document.getElementById("compareSelectB"),
    runCompareBtn: document.getElementById("runCompareBtn"),
    compareResult: document.getElementById("compareResult"),
  };

  function formatNum(v) {
    return typeof v === "number" ? v.toFixed(4) : String(v);
  }

  function renderStageStepper() {
    if (!state.lastResult || !state.lastResult.stages.length) return;
    const stages = state.lastResult.stages;
    state.activeStageIndex = Math.max(0, Math.min(state.activeStageIndex, stages.length - 1));

    els.stagePills.innerHTML = "";
    stages.forEach((st, idx) => {
      const btn = document.createElement("button");
      btn.className = "stage-pill" + (idx === state.activeStageIndex ? " active" : "");
      btn.textContent = st.title;
      btn.addEventListener("click", () => {
        state.activeStageIndex = idx;
        renderStageStepper();
      });
      els.stagePills.appendChild(btn);
    });

    const cur = stages[state.activeStageIndex];
    const inShape = cur.input_shape ? "(" + cur.input_shape.join(", ") + ")" : "—";
    const outShape = "(" + cur.output_shape.join(", ") + ")";

    let rightHtml = "";
    if (cur.feature_maps && cur.feature_maps.length > 0) {
      rightHtml =
        '<div class="tile-grid">' +
        cur.feature_maps
          .map(
            (fm) =>
              `<div class="tile-card">
                <img src="${fm.image_b64}" alt="ch ${fm.channel_index}" />
                <div class="tile-caption">ch ${fm.channel_index} · E=${fm.energy.toFixed(2)}</div>
              </div>`
          )
          .join("") +
        "</div>";
    } else if (cur.preview_b64) {
      rightHtml = `<div>
        <img class="preview-large" src="${cur.preview_b64}" alt="${cur.title}" />
        <p class="muted">${cur.explanation}</p>
      </div>`;
    } else {
      rightHtml = `<div class="contract-box">
        <strong>Vector Output</strong>
        <p class="muted">${cur.explanation}</p>
        <p class="muted">Inspect the 4-Class Probabilities panel below for logits and softmax output.</p>
      </div>`;
    }

    els.stageDetail.innerHTML = `
      <div>
        <h3>${cur.title}</h3>
        <p class="muted">${cur.explanation}</p>
        <div class="contract-box">
          <div class="contract-row"><span>Input Shape</span><strong>${inShape}</strong></div>
          <div class="contract-row"><span>Output Shape</span><strong>${outShape}</strong></div>
          <div class="contract-row"><span>Dtype</span><strong>${cur.dtype}</strong></div>
          <div class="contract-row"><span>Min / Max</span><strong>${formatNum(cur.min)} / ${formatNum(cur.max)}</strong></div>
          <div class="contract-row"><span>Mean / Std</span><strong>${formatNum(cur.mean)} / ${formatNum(cur.std)}</strong></div>
          <div class="contract-row"><span>Sparsity (&lt;= 0)</span><strong>${(cur.sparsity_fraction * 100).toFixed(1)}%</strong></div>
        </div>
      </div>
      <div>
        <h4>Visual Activation / Tensor Preview</h4>
        ${rightHtml}
      </div>
    `;
  }

  function renderProbabilities(prob) {
    els.errorBanner.className = "error-banner status-" + prob.error_status;
    els.errorBanner.textContent = prob.error_message;

    els.probBars.innerHTML = prob.classes
      .map((row) => {
        const pct = (row.probability * 100).toFixed(1);
        const badges =
          (row.is_predicted ? '<span class="badge badge-pred">Predicted</span>' : "") +
          (row.is_true ? '<span class="badge badge-true">Ground Truth</span>' : "");
        return `
          <div class="prob-row">
            <div class="prob-label-line">
              <span><strong>${row.class_name}</strong>${badges}</span>
              <span>${pct}% (logit ${row.logit.toFixed(2)})</span>
            </div>
            <div class="bar-track">
              <div class="bar-fill" style="width:${pct}%"></div>
            </div>
          </div>
        `;
      })
      .join("");

    els.probMeta.textContent =
      `Confidence: ${(prob.confidence * 100).toFixed(1)}% | ` +
      `Predictive Entropy: ${prob.entropy.toFixed(3)} (normalized=${prob.normalized_entropy.toFixed(2)})`;
  }

  function renderGradcam(gc) {
    els.gradcamGrid.innerHTML = `
      <div class="gradcam-item">
        <img src="${gc.raw_b64}" alt="Input MRI" />
        <div>Input MRI Slice</div>
      </div>
      <div class="gradcam-item">
        <img src="${gc.heatmap_b64}" alt="Grad-CAM Heatmap" />
        <div>Heatmap (${gc.target_class_name})</div>
      </div>
      <div class="gradcam-item">
        <img src="${gc.overlay_b64}" alt="Grad-CAM Overlay" />
        <div>Overlay (alpha=${gc.alpha.toFixed(2)})</div>
      </div>
    `;
    const st = gc.heatmap_stats;
    els.gradcamMeta.textContent =
      `Target Class: ${gc.target_class_name} | Heatmap shape: (${st.shape.join(", ")}) | ` +
      `mean=${st.mean.toFixed(3)}, max=${st.max.toFixed(3)}`;
  }

  async function runInspect() {
    const gcVal = els.gradcamClassSelect.value;
    const payload = {
      sample_id: state.uploadedBase64 ? null : els.sampleSelect.value,
      image_base64: state.uploadedBase64,
      arch: els.archSelect.value,
      image_size: parseInt(els.sizeSelect.value, 10),
      normalization: els.normSelect.value,
      rotation_deg: parseFloat(els.rotRange.value),
      brightness: parseFloat(els.brightRange.value),
      gradcam_target_class: gcVal === "auto" ? null : parseInt(gcVal, 10),
      gradcam_alpha: parseFloat(els.alphaRange.value),
    };

    const res = await fetch("/api/inspect", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) {
      const err = await res.text();
      alert("Inspection failed: " + err);
      return;
    }
    const data = await res.json();
    state.lastResult = data;
    renderStageStepper();
    renderProbabilities(data.probabilities);
    renderGradcam(data.gradcam);
  }

  async function runCompare() {
    const payload = {
      sample_id_a: els.compareSelectA.value,
      sample_id_b: els.compareSelectB.value,
      arch: els.archSelect.value,
      image_size: parseInt(els.sizeSelect.value, 10),
      normalization: els.normSelect.value,
      gradcam_alpha: parseFloat(els.alphaRange.value),
    };
    const res = await fetch("/api/compare", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    if (!res.ok) return;
    const data = await res.json();
    const renderSide = (label, item) => `
      <div class="compare-panel">
        <h3>${label}: ${item.true_class}</h3>
        <div class="muted">Sample ID: ${item.sample_id} | Predicted: <strong>${item.probabilities.predicted_class}</strong> (${(item.probabilities.confidence * 100).toFixed(1)}%)</div>
        <div class="gradcam-grid" style="margin-top:10px;">
          <div class="gradcam-item"><img src="${item.gradcam.raw_b64}" /><div>Input</div></div>
          <div class="gradcam-item"><img src="${item.gradcam.heatmap_b64}" /><div>Heatmap</div></div>
          <div class="gradcam-item"><img src="${item.gradcam.overlay_b64}" /><div>Overlay</div></div>
        </div>
      </div>
    `;
    els.compareResult.innerHTML =
      renderSide("Sample A", data.sample_a) + renderSide("Sample B", data.sample_b);
  }

  async function init() {
    const res = await fetch("/api/samples");
    const data = await res.json();
    state.samples = data.samples || [];

    [els.sampleSelect, els.compareSelectA, els.compareSelectB].forEach((sel) => {
      sel.innerHTML = state.samples
        .map(
          (s) =>
            `<option value="${s.sample_id}">${s.true_class} — ${s.sample_id} (${s.split})</option>`
        )
        .join("");
    });

    if (state.samples.length > 2) {
      els.compareSelectA.selectedIndex = 0;
      els.compareSelectB.selectedIndex = Math.min(2, state.samples.length - 1);
    }

    els.rotRange.addEventListener("input", () => {
      els.rotVal.textContent = els.rotRange.value + "°";
    });
    els.brightRange.addEventListener("input", () => {
      els.brightVal.textContent = parseFloat(els.brightRange.value).toFixed(2) + "x";
    });
    els.alphaRange.addEventListener("input", () => {
      els.alphaVal.textContent = parseFloat(els.alphaRange.value).toFixed(2);
    });

    els.sampleSelect.addEventListener("change", () => {
      state.uploadedBase64 = null;
      els.uploadStatus.textContent = "";
      runInspect();
    });

    els.uploadInput.addEventListener("change", (evt) => {
      const file = evt.target.files && evt.target.files[0];
      if (!file) return;
      const reader = new FileReader();
      reader.onload = () => {
        state.uploadedBase64 = reader.result;
        els.uploadStatus.textContent = "Uploaded: " + file.name;
        runInspect();
      };
      reader.readAsDataURL(file);
    });

    els.runInspectBtn.addEventListener("click", runInspect);
    els.runCompareBtn.addEventListener("click", runCompare);

    els.prevStageBtn.addEventListener("click", () => {
      if (state.activeStageIndex > 0) {
        state.activeStageIndex -= 1;
        renderStageStepper();
      }
    });
    els.nextStageBtn.addEventListener("click", () => {
      if (state.lastResult && state.activeStageIndex < state.lastResult.stages.length - 1) {
        state.activeStageIndex += 1;
        renderStageStepper();
      }
    });

    document.addEventListener("keydown", (evt) => {
      if (evt.key === "ArrowLeft" && state.activeStageIndex > 0) {
        state.activeStageIndex -= 1;
        renderStageStepper();
      } else if (
        evt.key === "ArrowRight" &&
        state.lastResult &&
        state.activeStageIndex < state.lastResult.stages.length - 1
      ) {
        state.activeStageIndex += 1;
        renderStageStepper();
      }
    });

    await runInspect();
    await runCompare();
  }

  init();
})();
