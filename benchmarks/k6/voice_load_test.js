import http from 'k6/http';
import { check, fail, sleep } from 'k6';
import { Rate, Trend } from 'k6/metrics';

// open() is evaluated in init context; paths are relative to this script.
const sampleDefinitions = [
  ['en_01_turn_on_fan.wav', 'en', 'turn_on_fan'],
  ['en_02_turn_off_fan.wav', 'en', 'turn_off_fan'],
  ['en_03_turn_on_led.wav', 'en', 'turn_on_led'],
  ['en_04_turn_off_led.wav', 'en', 'turn_off_led'],
  ['en_05_query_temp.wav', 'en', 'query_temperature'],
  ['en_06_query_status.wav', 'en', 'query_device_status'],
  ['ja_01_turn_on_fan.wav', 'ja', 'turn_on_fan'],
  ['ja_02_turn_off_fan.wav', 'ja', 'turn_off_fan'],
  ['ja_03_turn_on_led.wav', 'ja', 'turn_on_led'],
  ['ja_04_turn_off_led.wav', 'ja', 'turn_off_led'],
  ['ja_05_query_temp.wav', 'ja', 'query_temperature'],
  ['ja_06_query_humidity.wav', 'ja', 'query_humidity'],
  ['vi_01_turn_on_fan.wav', 'vi', 'turn_on_fan'],
  ['vi_02_turn_off_fan.wav', 'vi', 'turn_off_fan'],
  ['vi_03_turn_on_led.wav', 'vi', 'turn_on_led'],
  ['vi_04_turn_off_led.wav', 'vi', 'turn_off_led'],
  ['vi_05_query_temp.wav', 'vi', 'query_temperature'],
  ['vi_06_query_humidity.wav', 'vi', 'query_humidity'],
];
const samples = sampleDefinitions.map(([name, language, intent]) => ({
  name, language, intent, data: open(`../../test_audio/${name}`, 'b'),
}));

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

export const options = {
  scenarios: {
    voice: { executor: 'constant-vus', vus, duration: __ENV.DURATION || '30s', gracefulStop: __ENV.GRACEFUL_STOP || '210s' },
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
    // Never upload samples to older Pi software: it may ignore execute=false.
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
