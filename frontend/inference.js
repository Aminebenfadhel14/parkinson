/* Local checkpoint inference. Other dashboard sections remain demonstrations. */
(() => {
  'use strict';
  let patients = [];
  let result = null;
  let ready = false;
  let generation = 0;
  let pending = null;
  const byId = id => document.getElementById(id);
  const format = value => Number.isFinite(value) ? value.toFixed(2) : 'Not available';

  function status(message, failed = false) {
    const element = byId('aiApiStatus');
    element.textContent = message;
    element.style.color = failed ? '#dc2626' : 'var(--text-muted)';
  }

  async function request(path, options = {}) {
    const response = await fetch(path, { cache: 'no-store', ...options });
    const data = await response.json();
    if (!response.ok) throw new Error(data.error || `Request failed (${response.status})`);
    return data;
  }

  function clearResult() {
    result = null;
    byId('exportLiveAiBtn').disabled = true;
    for (const id of ['aiCurrentScore', 'aiScore12', 'aiScore24', 'aiVisitCount']) byId(id).textContent = '—';
    byId('aiLivePatientTag').textContent = '';
    byId('aiLiveDetails').replaceChildren();
    byId('aiLiveExplanation').textContent = '';
    if (aiProgressionChart) {
      aiProgressionChart.destroy();
      aiProgressionChart = null;
    }
  }

  function invalidate() {
    generation += 1;
    pending?.abort();
    pending = null;
    clearResult();
  }

  function addDetail(label, value) {
    const term = document.createElement('dt');
    term.textContent = label;
    const description = document.createElement('dd');
    description.textContent = value;
    description.style.marginBottom = '8px';
    byId('aiLiveDetails').append(term, description);
  }

  function refreshChart() {
    if (!result) return;
    if (aiProgressionChart) aiProgressionChart.destroy();
    const history = result.history;
    const forecast = history.map(() => null);
    forecast[forecast.length - 1] = result.current_score;
    forecast.push(result.predictions['12'], result.predictions['24']);
    aiProgressionChart = new Chart(byId('aiProgressionChart'), {
      type: 'line',
      data: {
        labels: [...history.map(visit => visit.date), '+12 months', '+24 months'],
        datasets: [
          { label: 'Observed motor score', data: [...history.map(visit => visit.score), null, null], borderColor: '#0f766e', pointRadius: 4, tension: 0 },
          { label: result.model_name, data: forecast, borderColor: '#6366f1', borderDash: [6, 3], pointRadius: 5, tension: 0 },
        ],
      },
      options: {
        responsive: true, maintainAspectRatio: false,
        plugins: { legend: { display: true } },
        scales: { y: { title: { display: true, text: 'MDS-UPDRS Part III (points)' } } },
      },
    });
  }

  function render() {
    byId('aiLivePatientTag').textContent = `PPMI ${result.patno} · Prediction visit ${result.visit_date} · ${result.input_visits} observed visits`;
    byId('aiCurrentScore').textContent = format(result.current_score);
    byId('aiScore12').textContent = format(result.predictions['12']);
    byId('aiScore24').textContent = format(result.predictions['24']);
    byId('aiVisitCount').textContent = result.input_visits;
    byId('aiLiveDetails').replaceChildren();
    addDetail('Executed model', result.model_name);
    addDetail('Checkpoint', result.model);
    addDetail('Source', 'Saved model + local processed cohort');
    if (result.worsening_probability_12m !== null) {
      addDetail('Model probability of ≥3.5-point worsening at 12 months', `${(100 * result.worsening_probability_12m).toFixed(1)}% (not a confidence score)`);
    }
    const gates = result.explanations.modality_gates;
    byId('aiLiveExplanation').textContent = gates
      ? `Learned modality gates: clinical ${(100 * gates.clinical).toFixed(1)}%, imaging ${(100 * gates.imaging).toFixed(1)}%. These are gating weights, not SHAP values.`
      : `Preprocessing uses training-set parameters. Prediction inputs stop at ${result.visit_date}; future visits are excluded.`;
    byId('exportLiveAiBtn').disabled = false;
    status(`Prediction complete · ${result.model_name} · PPMI ${result.patno}`);
    refreshChart();
  }

  async function predict() {
    if (!ready) return;
    const patno = byId('aiCohortPatientSelect').value;
    if (!patients.some(patient => String(patient.patno) === patno)) {
      invalidate();
      status('Choose a patient from the local test cohort.', true);
      return;
    }
    invalidate();
    const token = generation;
    pending = new AbortController();
    const button = byId('runAiInferenceBtn');
    button.disabled = true;
    button.textContent = 'Computing prediction…';
    byId('panel-ai-prediction').setAttribute('aria-busy', 'true');
    status('Running the saved model on local patient data…');
    try {
      const data = await request('/api/predict', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ patno: Number(patno), model: selectedModelKey }),
        signal: pending.signal,
      });
      if (token !== generation) return;
      result = data;
      render();
    } catch (error) {
      if (token === generation && error.name !== 'AbortError') status(`Prediction failed: ${error.message}`, true);
    } finally {
      if (token === generation) {
        pending = null;
        button.disabled = false;
        button.textContent = 'Run prediction';
        byId('panel-ai-prediction').setAttribute('aria-busy', 'false');
      }
    }
  }

  async function reload() {
    ready = false;
    invalidate();
    byId('runAiInferenceBtn').disabled = true;
    status('Loading local cohort and saved models…');
    try {
      const [cohort, catalog] = await Promise.all([request('/api/patients'), request('/api/models')]);
      patients = cohort.patients;
      if (!patients.length) throw new Error('The local cohort contains no patients');
      const select = byId('aiCohortPatientSelect');
      const previous = select.value;
      select.replaceChildren(...patients.map(patient => {
        const option = document.createElement('option');
        option.value = String(patient.patno);
        option.textContent = `PPMI ${patient.patno} · ${patient.visit_date} · Motor score ${format(patient.motor_score)}`;
        return option;
      }));
      if (patients.some(patient => String(patient.patno) === previous)) select.value = previous;
      select.disabled = false;
      if (!catalog.models.some(model => model.key === selectedModelKey)) selectedModelKey = 'auto';
      for (const id of ['aiTabModelSelect', 'activeModelSelect']) {
        const control = byId(id);
        if (!control) continue;
        control.replaceChildren(...catalog.models.map(model => {
          const option = document.createElement('option');
          option.value = model.key;
          option.textContent = model.name;
          return option;
        }));
        control.value = selectedModelKey;
        control.disabled = false;
      }
      ready = true;
      await predict();
    } catch (error) {
      status(`Local prediction service unavailable: ${error.message}. Start the project with start_local.bat.`, true);
    }
  }

  function selectPatient(patno) {
    if (!ready) return;
    if (!patients.some(patient => String(patient.patno) === String(patno))) {
      invalidate();
      byId('aiCohortPatientSelect').value = '';
      byId('runAiInferenceBtn').disabled = true;
      byId('runAiInferenceBtn').textContent = 'Run prediction';
      byId('panel-ai-prediction').setAttribute('aria-busy', 'false');
      status('This demonstration record is not in the local test cohort. Choose an available cohort patient.', true);
      return;
    }
    byId('aiCohortPatientSelect').value = String(patno);
    return predict();
  }

  function exportReport() {
    if (!result) return;
    const blob = new Blob([JSON.stringify({ ...result, generated_at: new Date().toISOString() }, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = `ppmi_${result.patno}_${result.model.replace(/\W/g, '_')}.json`;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  window.ParkinsonAI = { predict, refreshChart, reload, selectPatient, exportReport, modelChanged: predict, get lastResult() { return result; } };
  document.addEventListener('DOMContentLoaded', () => {
    byId('aiCohortPatientSelect').addEventListener('change', predict);
    if (window.location.hash === '#ai-prediction') switchTab('ai-prediction');
    const banner = document.createElement('p');
    banner.setAttribute('role', 'note');
    banner.style.cssText = 'padding:10px 18px;margin:8px 18px;background:var(--bg-muted,#f1f5f9);border:1px solid var(--border-color,#cbd5e1);border-radius:8px;font-size:.8rem;';
    banner.textContent = 'Research workspace: the AI Predictions tab runs saved models on local cohort data. Other clinical and consultation screens are demonstrations.';
    const main = document.querySelector('main');
    if (main) main.prepend(banner);
    reload();
  });
})();
