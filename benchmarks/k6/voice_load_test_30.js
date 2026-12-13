import http from 'k6/http';
import { check, fail, sleep } from 'k6';
import { Rate, Trend } from 'k6/metrics';

// Load generated IoT voice commands from ../../test_audio_k6/manifest.json,
// cap to PER_LANG (default 10) per language (30 WAVs total) and interleave vi/en/ja evenly.
const manifest = JSON.parse(open('../../test_audio_k6/manifest.json'));
const perLang = Number(__ENV.PER_LANG || '10');
const grouped = { vi: [], en: [], ja: [] };
for (const item of manifest) {
  const bucket = grouped[item.language] || (grouped[item.language] = []);
  if (perLang <= 0 || bucket.length < perLang) {
    bucket.push({
      name: item.name,
      language: item.language,
      intent: item.intent,
      data: open(`../../test_audio_k6/${item.name}`, 'b'),
    });
  }
}
const samples = [];
const maxLen = Math.max(...Object.values(grouped).map((arr) => arr.length));
for (let i = 0; i < maxLen; i++) {
  for (const arr of Object.values(grouped)) {
    if (i < arr.length) samples.push(arr[i]);
  }
}

const mode = (__ENV.MODE || '').toLowerCase();
const rawTarget = (__ENV.TARGET_URL || '').trim();
const target = (rawTarget.includes('://') ? rawTarget : `http://${rawTarget}`).replace(/\/+$/, '');
const vus = Number(__ENV.VUS || '1');
const thinkTime = Number(__ENV.SLEEP_SECONDS || '1');
const requestTimeout = __ENV.TIMEOUT || '180s';
const inferenceTime = new Trend('voice_inference_ms', true);
const requestElapsed = new Trend('voice_request_elapsed_ms', true);
const requestFailure = new Rate('voice_request_failed');
const languageAccuracy = new Rate('voice_language_correct');
const intentAccuracy = new Rate('voice_intent_correct');

if (!['edge', 'server'].includes(mode)) throw new Error('Set MODE=edge or MODE=server');
if (!rawTarget || !/^https?:\/\/[^/?#\s]+(?:\/[^?#\s]*)?$/.test(target)) {
  throw new Error('Set TARGET_URL to an http(s) URL or host[:port], without query or fragment');
}
if (!Number.isInteger(vus) || vus < 1) throw new Error('VUS must be a positive integer');
if (!Number.isFinite(thinkTime) || thinkTime < 0) throw new Error('SLEEP_SECONDS must be non-negative');

const iterations = __ENV.ITERATIONS ? Number(__ENV.ITERATIONS) : (__ENV.DURATION ? 0 : samples.length);

export const options = {
  scenarios: {
    voice: iterations > 0
      ? { executor: 'shared-iterations', vus, iterations, maxDuration: __ENV.DURATION || '20m', gracefulStop: __ENV.GRACEFUL_STOP || '210s' }
      : { executor: 'constant-vus', vus, duration: __ENV.DURATION || '2m', gracefulStop: __ENV.GRACEFUL_STOP || '210s' },
  },
  setupTimeout: __ENV.SETUP_TIMEOUT || '240s',
  thresholds: { voice_request_failed: ['rate<0.01'], checks: ['rate==1'] },
};

function upload(sample) {
  const fields = {
    file: http.file(sample.data, sample.name, 'audio/wav'),
    execute: 'false',
  };
  if (mode === 'edge') fields.mode = 'edge';
  else {
    fields.device_id = __ENV.DEVICE_ID || 'k6-benchmark';
    fields.source = 'k6_benchmark';
  }
  const endpoint = mode === 'edge' ? '/api/edge/voice/upload' : '/api/voice/command';
  const started = Date.now();
  const response = http.post(`${target}${endpoint}`, fields, {
    timeout: requestTimeout,
    tags: { mode, sample: sample.name },
    headers: __ENV.BENCHMARK_ROUTE === '1' ? { 'X-Voice-Benchmark': '1' } : {},
  });
  const elapsedMs = Date.now() - started;
  let body = null;
  try { body = response.json(); } catch (_) { /* A non-JSON response is a failed request. */ }
  return { response, body, elapsedMs };
}

function validResponse(response, body) {
  const language = mode === 'edge' ? body && body.language : body && body.detected_language;
  const intent = mode === 'edge' ? body && body.intent : body && body.parsed_intent && body.parsed_intent.intent;
  return response.status === 200 && body && body.executed === false &&
    typeof body.transcript === 'string' && body.transcript.trim().length > 0 &&
    typeof language === 'string' && typeof intent === 'string';
}

export function setup() {
  if (mode === 'edge') {
    const probe = http.get(`${target}/api/edge/voice/capabilities`, { timeout: '10s', tags: { name: 'edge_capabilities' } });
    let capabilities = null;
    try { capabilities = probe.json(); } catch (_) { /* Fail closed below. */ }
    if (probe.status !== 200 || !capabilities || capabilities.recognition_only !== true || capabilities.execute_field !== 'execute' || capabilities.api_version !== 1) {
      fail('Pi does not advertise safe recognition-only uploads. Update/restart Edge before running k6.');
    }
  }
  if (__ENV.WARMUP === '1') {
    const { response, body } = upload(samples[0]);
    if (!validResponse(response, body)) fail(`Warm-up failed (HTTP ${response.status}); inspect target logs.`);
  }
}

export default function () {
  const sample = samples[(__ITER * vus + __VU - 1) % samples.length];
  const { response, body, elapsedMs } = upload(sample);
  requestElapsed.add(elapsedMs, { mode });
  const ok = Boolean(validResponse(response, body));
  requestFailure.add(!ok, { mode });
  check(response, { 'HTTP 200 with transcript and execute=false': () => ok });
  if (ok) {
    const language = mode === 'edge' ? body.language : body.detected_language;
    const intent = mode === 'edge' ? body.intent : body.parsed_intent.intent;
    languageAccuracy.add(language === sample.language, { mode, language: sample.language });
    intentAccuracy.add(intent === sample.intent, { mode, language: sample.language });
    if (typeof body.inference_latency_ms === 'number') inferenceTime.add(body.inference_latency_ms, { mode });
  }
  if (thinkTime > 0) sleep(thinkTime);
}
