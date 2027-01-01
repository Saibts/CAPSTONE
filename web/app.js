(() => {
  const SESSION_ID = "web-" + Math.random().toString(36).slice(2, 10);
  let liveHistory = [];
  let autoTimer = null;
  let batteryCfg = null;

  // --- Tab switching ---
  document.querySelectorAll(".tab").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".tab").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      document.getElementById("tab-" + btn.dataset.tab).classList.add("active");
      if (btn.dataset.tab === "live") {
        renderLiveCharts();
      }
    });
  });

  // --- Offline high-DPI Canvas line chart renderer ---
  function drawSeriesChart(canvasId, seriesList, xLabel = "Time [s]", opts = {}) {
    const canvas = document.getElementById(canvasId);
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const cssW = Math.max(240, rect.width || canvas.parentElement.clientWidth - 32);
    const cssH = 195;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(cssW * dpr);
    canvas.height = Math.round(cssH * dpr);
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);

    // Clear
    ctx.fillStyle = "#081421";
    ctx.fillRect(0, 0, cssW, cssH);

    const pad = { top: 18, right: 14, bottom: 26, left: 48 };
    const plotW = cssW - pad.left - pad.right;
    const plotH = cssH - pad.top - pad.bottom;

    const allPoints = seriesList
      .flatMap((s) => s.data)
      .filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
    if (!allPoints.length) {
      ctx.fillStyle = "#6c859e";
      ctx.font = "12px sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Click Step, Auto Run, or Simulate Preset to run the ONNX model", cssW / 2, cssH / 2);
      return;
    }

    let xMin = Math.min(...allPoints.map((p) => p.x));
    let xMax = Math.max(...allPoints.map((p) => p.x));
    let yMin = Math.min(...allPoints.map((p) => p.y));
    let yMax = Math.max(...allPoints.map((p) => p.y));

    if (opts.yMin !== undefined) yMin = Math.min(yMin, opts.yMin);
    if (opts.yMax !== undefined) yMax = Math.max(yMax, opts.yMax);

    if (xMax === xMin) xMax = xMin + 1;
    if (yMax === yMin) {
      yMin -= 0.5;
      yMax += 0.5;
    } else if (opts.yMin === undefined && opts.yMax === undefined) {
      const margin = (yMax - yMin) * 0.1;
      yMin -= margin;
      yMax += margin;
    }

    const toX = (x) => pad.left + ((x - xMin) / (xMax - xMin)) * plotW;
    const toY = (y) => pad.top + plotH - ((y - yMin) / (yMax - yMin)) * plotH;

    // Grid
    ctx.strokeStyle = "rgba(143, 166, 191, 0.14)";
    ctx.lineWidth = 1;
    ctx.font = "10.5px sans-serif";
    ctx.fillStyle = "#8fa6bf";

    const yTicks = 4;
    ctx.textAlign = "right";
    for (let i = 0; i <= yTicks; i++) {
      const val = yMin + ((yMax - yMin) * i) / yTicks;
      const py = toY(val);
      ctx.beginPath();
      ctx.moveTo(pad.left, py);
      ctx.lineTo(cssW - pad.right, py);
      ctx.stroke();
      ctx.fillText(val.toFixed(Math.abs(val) < 10 ? 2 : 1), pad.left - 6, py + 3.5);
    }

    ctx.textAlign = "center";
    const xTicks = 4;
    for (let i = 0; i <= xTicks; i++) {
      const val = xMin + ((xMax - xMin) * i) / xTicks;
      const px = toX(val);
      ctx.fillText(val.toFixed(0) + "s", px, cssH - 8);
    }

    // Optional horizontal reference lines (e.g., 80% SoH threshold, cutoff V)
    if (Array.isArray(opts.refLines)) {
      opts.refLines.forEach((ref) => {
        if (!Number.isFinite(ref.value) || ref.value < yMin || ref.value > yMax) return;
        const py = toY(ref.value);
        ctx.save();
        ctx.strokeStyle = ref.color || "rgba(255, 107, 107, 0.7)";
        ctx.lineWidth = 1.2;
        ctx.setLineDash(ref.dashed === false ? [] : [4, 4]);
        ctx.beginPath();
        ctx.moveTo(pad.left, py);
        ctx.lineTo(cssW - pad.right, py);
        ctx.stroke();
        if (ref.label) {
          ctx.fillStyle = ref.color || "#ff8787";
          ctx.font = "9.5px sans-serif";
          ctx.textAlign = "right";
          ctx.fillText(ref.label, cssW - pad.right - 2, py - 3);
        }
        ctx.restore();
      });
    }

    // Plot series
    seriesList.forEach((s) => {
      const pts = s.data.filter((p) => Number.isFinite(p.x) && Number.isFinite(p.y));
      if (!pts.length) return;
      ctx.save();
      ctx.strokeStyle = s.color;
      ctx.lineWidth = s.width || 2;
      if (s.dashed) ctx.setLineDash([5, 4]);
      ctx.beginPath();
      pts.forEach((p, idx) => {
        const px = toX(p.x);
        const py = toY(p.y);
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.stroke();
      ctx.restore();
    });

    // Simple legend when >1 series
    if (seriesList.length > 1) {
      let lx = pad.left + 8;
      ctx.font = "10.5px sans-serif";
      ctx.textAlign = "left";
      seriesList.forEach((s) => {
        ctx.fillStyle = s.color;
        ctx.fillRect(lx, pad.top - 10, 10, 3);
        ctx.fillStyle = "#cfe0f0";
        ctx.fillText(s.label, lx + 14, pad.top - 5);
        lx += ctx.measureText(s.label).width + 28;
      });
    }
  }

  function formatDuration(sec) {
    if (!Number.isFinite(sec)) return "--";
    const m = Math.floor(sec / 60);
    const s = Math.round(sec % 60);
    if (m >= 60) {
      const h = Math.floor(m / 60);
      return `${h}h ${m % 60}m`;
    }
    return `${m}m ${s}s`;
  }

  function updateKPIs(latest, tS) {
    document.getElementById("simClock").textContent = `${tS.toFixed(0)} s`;
    if (!latest) {
      ["kpiVoltage", "kpiCurrent", "kpiSoc", "kpiTemp", "kpiSoh"].forEach(
        (id) => (document.getElementById(id).textContent = "--")
      );
      document.getElementById("remTime").textContent = "--";
      document.getElementById("socBar").style.width = "0%";
      document.getElementById("sohBar").style.width = "0%";
      return;
    }

    document.getElementById("kpiVoltage").textContent = latest.voltage_V.toFixed(3);
    document.getElementById("kpiCurrent").textContent = latest.current_A.toFixed(2);
    const socPct = latest.soc * 100;
    const sohPct = latest.soh * 100;
    document.getElementById("kpiSoc").textContent = socPct.toFixed(1);
    document.getElementById("kpiTemp").textContent = latest.temp_C.toFixed(2);
    document.getElementById("kpiSoh").textContent = sohPct.toFixed(1);
    document.getElementById("socBar").style.width = `${Math.max(0, Math.min(100, socPct))}%`;
    document.getElementById("sohBar").style.width = `${Math.max(0, Math.min(100, sohPct))}%`;
    document.getElementById("remTime").textContent = formatDuration(latest.remaining_time_s);

    const cutBadge = document.getElementById("cutoffBadge");
    cutBadge.textContent = latest.cutoff_warning ? "Cutoff: WARNING" : "Cutoff: OK";
    cutBadge.className = "alert-badge " + (latest.cutoff_warning ? "warn" : "ok");

    const hBadge = document.getElementById("healthBadge");
    hBadge.textContent = latest.health_warning ? "Health: WARNING" : "Health: OK";
    hBadge.className = "alert-badge " + (latest.health_warning ? "warn" : "ok");
  }

  function renderLiveCharts() {
    drawSeriesChart("chartVoltage", [
      { label: "Voltage", color: "#22b8cf", data: liveHistory.map((d) => ({ x: d.t_s, y: d.voltage_V })) },
    ]);
    drawSeriesChart("chartSoc", [
      { label: "SoC", color: "#38d9a9", data: liveHistory.map((d) => ({ x: d.t_s, y: d.soc * 100 })) },
    ]);
    drawSeriesChart("chartTemp", [
      { label: "Temp", color: "#ffa94d", data: liveHistory.map((d) => ({ x: d.t_s, y: d.temp_C })) },
    ]);
    drawSeriesChart("chartCurrent", [
      { label: "Current", color: "#9775fa", data: liveHistory.map((d) => ({ x: d.t_s, y: d.current_A })) },
    ]);
  }

  // --- Controls ---
  const currentSlider = document.getElementById("currentSlider");
  const ambientSlider = document.getElementById("ambientSlider");
  const presetDuration = document.getElementById("presetDuration");

  currentSlider.addEventListener("input", () => {
    document.getElementById("currentVal").textContent = `${parseFloat(currentSlider.value).toFixed(2)} A`;
  });
  ambientSlider.addEventListener("input", () => {
    document.getElementById("ambientVal").textContent = `${parseFloat(ambientSlider.value).toFixed(1)} °C`;
  });
  presetDuration.addEventListener("input", () => {
    document.getElementById("presetDurationVal").textContent = `${presetDuration.value} s`;
  });

  async function postStep(steps = 1) {
    const body = {
      session_id: SESSION_ID,
      current_A: parseFloat(currentSlider.value),
      dt_s: 1.0,
      ambient_temp_C: parseFloat(ambientSlider.value),
      aux_load_active: document.getElementById("auxToggle").checked ? 1 : 0,
      steps,
    };
    const res = await fetch("/api/step", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) return;
    const data = await res.json();
    liveHistory = liveHistory.concat(data.records).slice(-500);
    updateKPIs(data.latest, data.t_s);
    renderLiveCharts();
  }

  async function resetTwin() {
    stopAuto();
    const body = {
      session_id: SESSION_ID,
      initial_soc: parseFloat(document.getElementById("initSocInput").value) / 100,
      initial_soh: parseFloat(document.getElementById("initSohInput").value) / 100,
      cycle_count: parseFloat(document.getElementById("cycleInput").value),
      initial_temp_c: parseFloat(ambientSlider.value),
      enclosure_sealed: document.getElementById("sealedToggle").checked,
    };
    const res = await fetch("/api/reset", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
    });
    if (!res.ok) return;
    liveHistory = [];
    updateKPIs(null, 0);
    renderLiveCharts();
  }

  function stopAuto() {
    if (autoTimer) {
      clearInterval(autoTimer);
      autoTimer = null;
    }
    const btn = document.getElementById("autoRunBtn");
    btn.textContent = "Auto Run";
    btn.classList.remove("running");
  }

  document.getElementById("step1Btn").addEventListener("click", () => postStep(1));
  document.getElementById("step30Btn").addEventListener("click", () => postStep(30));
  document.getElementById("resetBtn").addEventListener("click", resetTwin);

  document.getElementById("autoRunBtn").addEventListener("click", () => {
    if (autoTimer) {
      stopAuto();
    } else {
      const btn = document.getElementById("autoRunBtn");
      btn.textContent = "Stop";
      btn.classList.add("running");
      autoTimer = setInterval(() => postStep(5), 400);
    }
  });

  document.getElementById("runPresetBtn").addEventListener("click", async () => {
    stopAuto();
    const btn = document.getElementById("runPresetBtn");
    btn.disabled = true;
    btn.textContent = "Simulating...";
    try {
      const body = {
        session_id: SESSION_ID,
        profile: document.getElementById("presetSelect").value,
        duration_s: parseInt(presetDuration.value, 10),
        ambient_temp_C: parseFloat(ambientSlider.value),
        initial_soc: parseFloat(document.getElementById("initSocInput").value) / 100,
        initial_soh: parseFloat(document.getElementById("initSohInput").value) / 100,
        cycle_count: parseFloat(document.getElementById("cycleInput").value),
        enclosure_sealed: document.getElementById("sealedToggle").checked,
      };
      const res = await fetch("/api/simulate_preset", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(body),
      });
      const data = await res.json();
      liveHistory = data.history;
      updateKPIs(data.latest, data.t_s);
      renderLiveCharts();
    } finally {
      btn.disabled = false;
      btn.textContent = "Simulate Preset Mission";
    }
  });

  // --- CSV Upload ---
  document.getElementById("csvForm").addEventListener("submit", async (e) => {
    e.preventDefault();
    const fileInput = document.getElementById("csvFileInput");
    const errBox = document.getElementById("csvError");
    const resultsDiv = document.getElementById("csvResults");
    const dlBtn = document.getElementById("csvDownloadBtn");

    errBox.classList.add("hidden");
    if (!fileInput.files.length) return;

    const formData = new FormData();
    formData.append("file", fileInput.files[0]);
    const sealed = document.getElementById("csvSealedToggle").checked;
    const initSoh = document.getElementById("csvInitSoh").value;
    const cycRaw = document.getElementById("csvCycle").value.trim();

    let url = `/api/predict_csv?enclosure_sealed=${sealed}&initial_soh=${initSoh}`;
    if (cycRaw !== "") {
      url += `&cycle_count=${encodeURIComponent(cycRaw)}`;
    }

    const res = await fetch(url, { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      const msg = Array.isArray(data.detail)
        ? data.detail.map((d) => d.msg || JSON.stringify(d)).join("; ")
        : (typeof data.detail === "string" ? data.detail : "Failed to run CSV prediction.");
      errBox.textContent = msg;
      errBox.classList.remove("hidden");
      return;
    }

    const s = data.summary;
    const statusPill = document.getElementById("csvStatusPill");
    const statusLevel = s.battery_status_level || (
      s.mean_pred_soh >= 0.95 ? "fresh" :
      s.mean_pred_soh >= 0.88 ? "good" :
      s.mean_pred_soh >= 0.80 ? "aging" : "degraded"
    );
    const statusLabel = s.battery_status || (
      statusLevel === "fresh" ? "Fresh" :
      statusLevel === "good" ? "Good" :
      statusLevel === "aging" ? "Aging" : "Degraded"
    );
    statusPill.textContent = `Predicted: ${statusLabel} (${(s.mean_pred_soh * 100).toFixed(1)}% SoH)`;
    statusPill.className = `status-pill ${statusLevel}`;

    const actualPill = document.getElementById("csvActualStatusPill");
    if (s.is_full_discharge && s.actual_battery_status) {
      actualPill.textContent = `CSV Actual: ${s.actual_battery_status} (${(s.actual_soh * 100).toFixed(1)}% SoH)`;
      actualPill.className = `status-pill ${s.actual_battery_status_level}`;
      actualPill.title = s.actual_battery_status_detail || "";
      actualPill.classList.remove("hidden");
    } else if (s.q_measured_ah !== undefined) {
      actualPill.textContent = `CSV Log: Partial Run (${s.q_measured_ah.toFixed(2)} Ah)`;
      actualPill.className = "status-pill neutral";
      actualPill.title = "Actual SoH status requires a full discharge run from near full down to cutoff.";
      actualPill.classList.remove("hidden");
    } else {
      actualPill.classList.add("hidden");
    }

    document.getElementById("csvStatusDetail").textContent = s.battery_status_detail || "";
    const cycSrc = s.cycle_source === "csv" ? "from CSV" : s.cycle_source === "manual" ? "manual" : "default";
    document.getElementById("csvCyclesUsed").textContent = `${Math.round(s.cycle_count ?? 0)} (${cycSrc})`;
    const tempBadge = document.getElementById("csvTempBadge");
    if (s.thermal_warning) {
      tempBadge.textContent = `Temp: HIGH (${s.max_pred_temp_C.toFixed(1)} °C)`;
      tempBadge.className = "alert-badge warn";
    } else {
      tempBadge.textContent = "Temp: OK";
      tempBadge.className = "alert-badge ok";
    }

    const cards = [
      { label: "Rows / Duration", value: `${s.n_rows}`, unit: `(${Math.round(s.duration_s)}s)` },
      { label: "Mean Pred SoH", value: (s.mean_pred_soh * 100).toFixed(1), unit: "%" },
      { label: "End Pred SoC", value: (s.end_pred_soc * 100).toFixed(1), unit: "%" },
      { label: "Max Pred Temp", value: s.max_pred_temp_C.toFixed(2), unit: "°C" },
    ];
    if (s.q_measured_ah !== undefined) {
      cards.push({ label: "Measured Cap.", value: s.q_measured_ah.toFixed(3), unit: "Ah" });
    }
    if (s.voltage_rmse_v !== undefined) {
      cards.push({ label: "Voltage RMSE", value: s.voltage_rmse_v.toFixed(4), unit: "V" });
    }
    if (s.temp_rmse_c !== undefined) {
      cards.push({ label: "Temp RMSE", value: s.temp_rmse_c.toFixed(3), unit: "°C" });
    }

    document.getElementById("csvSummaryCards").innerHTML = cards
      .map(
        (c) => `
      <div class="kpi-card">
        <div class="kpi-label">${c.label}</div>
        <div class="kpi-value">${c.value}</div>
        <div class="kpi-unit">${c.unit}</div>
      </div>`
      )
      .join("");

    dlBtn.href = `/api/download_csv/${s.download_id}`;
    dlBtn.classList.remove("hidden");
    resultsDiv.classList.remove("hidden");

    const rows = data.series;
    const bCfg = batteryCfg ? batteryCfg.battery : { v_cutoff: 2.5, v_full: 4.2, max_temp_c: 45, soh_warning_threshold: 0.8 };
    const ambCfg = batteryCfg ? batteryCfg.thermal.ambient_temp_c : 24;
    const sohWarnPct = (s.soh_warning_threshold ?? bCfg.soh_warning_threshold ?? 0.8) * 100;
    const maxTempCfg = s.max_temp_c ?? bCfg.max_temp_c ?? 45;

    const vSeries = [{ label: "Predicted", color: "#22b8cf", data: rows.map((r) => ({ x: r.t_s, y: r.pred_voltage_V })) }];
    if (rows.some((r) => Number.isFinite(r.actual_voltage_V))) {
      vSeries.push({ label: "Actual", color: "#ffa94d", dashed: true, data: rows.map((r) => ({ x: r.t_s, y: r.actual_voltage_V })) });
    }
    const tSeries = [{ label: "Predicted", color: "#38d9a9", data: rows.map((r) => ({ x: r.t_s, y: r.pred_temp_C })) }];
    if (rows.some((r) => Number.isFinite(r.actual_temp_C))) {
      tSeries.push({ label: "Actual", color: "#ffa94d", dashed: true, data: rows.map((r) => ({ x: r.t_s, y: r.actual_temp_C })) });
    }
    const sohSeries = [{ label: "Pred SoH", color: "#9775fa", data: rows.map((r) => ({ x: r.t_s, y: r.pred_soh * 100 })) }];
    if (s.is_full_discharge && Number.isFinite(s.actual_soh)) {
      sohSeries.push({
        label: "CSV Actual SoH",
        color: "#ffa94d",
        dashed: true,
        data: rows.map((r) => ({ x: r.t_s, y: s.actual_soh * 100 })),
      });
    }

    drawSeriesChart("csvChartVoltage", vSeries, "Time [s]", {
      yMin: bCfg.v_cutoff - 0.3,
      yMax: bCfg.v_full + 0.15,
      refLines: [{ value: bCfg.v_cutoff, label: `Cutoff ${bCfg.v_cutoff} V`, color: "rgba(255, 107, 107, 0.75)" }],
    });
    drawSeriesChart("csvChartSoc", [{ label: "Pred SoC", color: "#38d9a9", data: rows.map((r) => ({ x: r.t_s, y: r.pred_soc * 100 })) }], "Time [s]", {
      yMin: 0,
      yMax: 100,
    });
    drawSeriesChart("csvChartTemp", tSeries, "Time [s]", {
      yMin: Math.min(20, ambCfg - 4),
      yMax: maxTempCfg + 2,
      refLines: [{ value: maxTempCfg, label: `Max ${maxTempCfg} °C`, color: "rgba(255, 107, 107, 0.75)" }],
    });
    drawSeriesChart("csvChartSoh", sohSeries, "Time [s]", {
      yMin: 50,
      yMax: 102,
      refLines: [{ value: sohWarnPct, label: `Warn ${sohWarnPct.toFixed(0)}%`, color: "rgba(255, 107, 107, 0.75)" }],
    });
  });

  // --- Bootstrap metadata, metrics, and config ---
  async function init() {
    const [healthRes, cfgRes, metricsRes] = await Promise.all([
      fetch("/api/health"),
      fetch("/api/config"),
      fetch("/api/metrics"),
    ]);

    const health = await healthRes.json();
    document.getElementById("modelStatusPill").textContent = health.onnx_ready
      ? "ONNX Runtime: READY"
      : "ONNX: MISSING";

    if (cfgRes.ok) {
      const twinCfg = await cfgRes.json();
      batteryCfg = twinCfg.battery_config;
      const b = batteryCfg.battery;
      document.getElementById("headerSubtitle").textContent =
        `${b.name} (${b.chemistry}) · ${b.v_cutoff}–${b.v_full} V · ${b.initial_capacity_ah} Ah`;
      document.getElementById("parityPill").textContent =
        `ONNX |diff|: ${twinCfg.parity_max_abs_diff.toExponential(2)}`;
      document.getElementById("configJsonBox").textContent = JSON.stringify(twinCfg, null, 2);

      // Scale current slider & defaults dynamically from active twin_config.json
      currentSlider.max = Math.max(2, b.initial_capacity_ah * 2).toFixed(1);
      const defI = (b.initial_capacity_ah * 0.7).toFixed(1);
      currentSlider.value = defI;
      document.getElementById("currentVal").textContent = `${parseFloat(defI).toFixed(2)} A`;
      const th = batteryCfg.thermal;
      ambientSlider.value = th.ambient_temp_c;
      document.getElementById("ambientVal").textContent = `${parseFloat(th.ambient_temp_c).toFixed(1)} °C`;
      document.getElementById("sealedToggle").checked = Boolean(th.enclosure_sealed);
      document.getElementById("csvSealedToggle").checked = Boolean(th.enclosure_sealed);
    }

    if (metricsRes.ok) {
      const m = await metricsRes.json();
      const rows = [
        ["Voltage RMSE [V]", "voltage_rmse_v", m.targets.max_voltage_rmse_v],
        ["SoC MAE [0–1]", "soc_mae", m.targets.max_soc_mae],
        ["Temp RMSE [°C]", "temp_rmse_c", m.targets.max_temp_rmse_c],
        ["SoH MAE [0–1]", "soh_mae", m.targets.max_soh_mae],
      ];
      document.querySelector("#metricsTable tbody").innerHTML = rows
        .map(([label, key, limit]) => {
          const bCheck = m.baseline_xgb.test_checks[key];
          const gCheck = m.hybrid_gru.test_checks[key];
          return `
            <tr>
              <td>${label}</td>
              <td>&le; ${limit.toFixed(3)}</td>
              <td>${bCheck.value.toFixed(5)} <span class="${bCheck.passed ? "badge-pass" : "badge-fail"}">[${bCheck.passed ? "PASS" : "FAIL"}]</span></td>
              <td><strong>${gCheck.value.toFixed(5)}</strong> <span class="${gCheck.passed ? "badge-pass" : "badge-fail"}">[${gCheck.passed ? "PASS" : "FAIL"}]</span></td>
            </tr>`;
        })
        .join("");

      const perRun = m.per_test_run || {};
      document.querySelector("#perRunTable tbody").innerHTML = Object.entries(perRun)
        .map(([rid, info]) => {
          const g = info.hybrid_gru;
          return `
            <tr>
              <td><code>${rid}</code></td>
              <td>${g.n_rows}</td>
              <td>${g.voltage_rmse_v.toFixed(5)}</td>
              <td>${g.soc_mae.toFixed(5)}</td>
              <td>${g.temp_rmse_c.toFixed(4)}</td>
              <td>${g.soh_mae.toFixed(5)}</td>
            </tr>`;
        })
        .join("");

      document.getElementById("plotsGrid").innerHTML = (m.plots || [])
        .map(
          (p) => `
          <div class="card plot-card">
            <h3>${p.title}</h3>
            <img src="/reports/${p.file}" alt="${p.title}" loading="lazy" />
          </div>`
        )
        .join("");
    }

    renderLiveCharts();
  }

  window.addEventListener("resize", () => {
    renderLiveCharts();
  });

  init();
})();
