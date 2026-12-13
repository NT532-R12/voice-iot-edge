"""Export trained CTC model to ONNX and validate dynamic shapes and quantization."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from edge.ai.custom_stt.model import AcousticModel
from edge.ai.custom_stt.tokenizer import BILINGUAL_TOKENS, TOKENS, greedy

def export(checkpoint, output):
    import onnxruntime as ort
    ckpt = torch.load(checkpoint, map_location='cpu', weights_only=False)
    tokens = ckpt['vocab']
    if tokens not in (TOKENS, BILINGUAL_TOKENS): raise ValueError('Unsupported checkpoint vocabulary')
    model = AcousticModel(vocab_size=len(tokens), **ckpt['model_config']).eval()
    model.load_state_dict(ckpt['model'])
    output.mkdir(parents=True, exist_ok=True)
    (output / 'vocab.json').write_text(json.dumps(tokens, ensure_ascii=False), encoding='utf8')
    fp32 = output / 'custom_stt_fp32.onnx'
    example = torch.randn(1, 120, 80)
    torch.onnx.export(model, example, str(fp32), input_names=['features'], output_names=['logits'],
                      dynamic_axes={'features': {0: 'batch', 1: 'time'}, 'logits': {0: 'batch', 1: 'output_time'}},
                      opset_version=17, dynamo=False)
    session = ort.InferenceSession(str(fp32), providers=['CPUExecutionProvider'])
    rng = np.random.default_rng(42)
    max_diff = 0.0
    for batch, steps in [(1, 101), (2, 149)]:
        data = rng.normal(size=(batch, steps, 80)).astype(np.float32)
        with torch.no_grad(): expected = model(torch.from_numpy(data)).numpy()
        actual = session.run(None, {'features': data})[0]
        max_diff = max(max_diff, float(np.max(np.abs(expected - actual))))
        if not np.allclose(expected, actual, rtol=1e-3, atol=1e-4): raise RuntimeError(f'FP32 parity failed: {max_diff}')
        if [greedy(x, tokens)[0] for x in expected] != [greedy(x, tokens)[0] for x in actual]: raise RuntimeError('FP32 decoded parity failed')
    print(f'FP32 parity: max_abs_diff={max_diff:.8g}; decoded transcripts identical')
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        int8 = output / 'custom_stt_int8.onnx'
        # Restrict quantization to MatMul: many ARM builds lack ConvInteger support.
        quantize_dynamic(str(fp32), str(int8), weight_type=QuantType.QInt8, op_types_to_quantize=['MatMul'])
        q = ort.InferenceSession(str(int8), providers=['CPUExecutionProvider'])
        actual = q.run(None, {'features': example.numpy()})[0]
        expected = session.run(None, {'features': example.numpy()})[0]
        print(f'INT8 smoke: max_abs_diff={np.max(np.abs(actual - expected)):.8g}; validate WER/latency on target Pi')
    except Exception as exc:
        print(f'INT8 unavailable or unsupported: {exc}; FP32 retained')

if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', default=str(ROOT / 'artifacts/stt/best_model.pt'))
    p.add_argument('--output', default=str(ROOT / 'artifacts/stt'))
    args = p.parse_args()
    export(Path(args.checkpoint), Path(args.output))
