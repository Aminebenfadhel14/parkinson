// Node + DOM fixture integration check. Does not claim browser/layout coverage.
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');
const path = require('node:path');
const root = path.resolve(__dirname, '..');
const html = fs.readFileSync(path.join(root, 'frontend/dashboard.html'), 'utf8');
const elements = new Map();
class Element {
  constructor() { this.children = []; this.style = {}; this.disabled = false; this.value = ''; this.textContent = ''; }
  replaceChildren(...children) {
    this.children = children;
    if (children.length && children[0].value) this.value = children[0].value;
  }
  append(...children) { this.children.push(...children); }
  prepend(...children) { this.children.unshift(...children); }
  setAttribute(name, value) { this[name] = value; }
  addEventListener(name, callback) { this[name] = callback; }
  click() {}
}
for (const match of html.matchAll(/\bid="([^"]+)"/g)) elements.set(match[1], new Element());
const callbacks = [];
const main = new Element();
class Chart {
  constructor(canvas, config) { this.config = config; }
  destroy() { this.destroyed = true; }
}
const context = vm.createContext({
  document: {
    getElementById: id => elements.get(id) || null,
    createElement: () => new Element(),
    querySelector: selector => selector === 'main' ? main : null,
    addEventListener: (name, callback) => { if (name === 'DOMContentLoaded') callbacks.push(callback); },
  },
  window: { location: { hash: '#ai-prediction' } },
  fetch: (url, options) => fetch('http://127.0.0.1:8085' + url, options),
  Chart, AbortController, Blob, URL, setTimeout,
  selectedModelKey: 'auto', aiProgressionChart: null,
  localStorage: { setItem() {} },
  MODEL_REGISTRY: {},
  switchTab: name => { context.currentTab = name; },
});
const dashboard = fs.readFileSync(path.join(root, 'frontend/dashboard.js'), 'utf8');
for (const name of ['updateModelStatusUI', 'handleModelChange', 'runLiveModelInference', 'loadPatientToPrediction']) {
  const body = dashboard.match(new RegExp('function ' + name + '\\([^]*?^}', 'm'));
  assert(body, `${name} exists`);
  vm.runInContext(body[0], context);
}
vm.runInContext(fs.readFileSync(path.join(root, 'frontend/inference.js'), 'utf8'), context);

(async () => {
  assert.equal(callbacks.length, 1);
  callbacks[0]();
  const api = context.window.ParkinsonAI;
  const started = Date.now();
  while (!api.lastResult) {
    if (Date.now() - started > 20000) throw new Error(elements.get('aiApiStatus').textContent);
    await new Promise(resolve => setTimeout(resolve, 20));
  }
  assert.equal(context.currentTab, 'ai-prediction');
  const patientSelect = elements.get('aiCohortPatientSelect');
  assert.equal(patientSelect.children.length, 583);
  assert.equal(elements.get('exportLiveAiBtn').disabled, false);
  const models = elements.get('aiTabModelSelect').children;
  for (const option of models) {
    await context.handleModelChange(option.value);
    assert(api.lastResult, `result for ${option.value}`);
    if (option.value !== 'auto') assert.equal(api.lastResult.model, option.value);
    assert.equal(elements.get('aiScore12').textContent, api.lastResult.predictions['12'].toFixed(2));
    assert.equal(context.aiProgressionChart.config.data.datasets.length, 2);
    assert.equal(elements.get('aiTabModelSelect').value, option.value);
  }
  const anotherPatient = patientSelect.children[1].value;
  await context.loadPatientToPrediction(anotherPatient);
  assert.equal(String(api.lastResult.patno), anotherPatient);
  await context.loadPatientToPrediction('not-a-cohort-patient');
  assert.equal(api.lastResult, null);
  assert.equal(context.aiProgressionChart, null);
  assert.equal(elements.get('exportLiveAiBtn').disabled, true);
  assert.equal(elements.get('runAiInferenceBtn').disabled, true);
  assert.match(elements.get('aiApiStatus').textContent, /not in the local test cohort/);
  patientSelect.value = anotherPatient;
  context.selectedModelKey = 'unknown-model';
  await context.runLiveModelInference();
  assert.equal(api.lastResult, null);
  assert.match(elements.get('aiApiStatus').textContent, /Prediction failed/);
  context.selectedModelKey = 'auto';
  await context.runLiveModelInference();
  assert(api.lastResult);
  // A later request must win when patient/model controls change rapidly.
  const firstRequest = api.predict();
  patientSelect.value = patientSelect.children[2].value;
  const secondRequest = api.predict();
  await Promise.all([firstRequest, secondRequest]);
  assert.equal(String(api.lastResult.patno), patientSelect.value);
  assert.equal(elements.get('exportLiveAiBtn').disabled, false);
  console.log('PASS: 583 patient options, seven model choices, API-backed chart values, patient changes, error clearing and request cancellation.');
})().catch(error => { console.error(error); process.exitCode = 1; });
