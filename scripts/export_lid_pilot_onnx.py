"""Export CNN head over log-mel; torch frontend remains required. No STFT in ONNX graph."""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
from torch import nn

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from edge.ai.language_id import TARGET_SAMPLES, build_lang_cnn


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint',type=Path,default=ROOT/'artifacts/lid-fleurs-pilot/language_cnn_pilot.pt')
    p.add_argument('--output',type=Path,default=ROOT/'artifacts/lid-fleurs-pilot/onnx')
    a=p.parse_args()
    if a.output.exists(): raise SystemExit('Output already exists; choose new --output')
    a.output.mkdir(parents=True)
    ckpt=torch.load(a.checkpoint,map_location='cpu',weights_only=False)
    model=build_lang_cnn(ckpt['arch'],len(ckpt['labels'])).eval(); model.load_state_dict(ckpt['state_dict'])
    head=nn.Sequential(model.features,model.classifier).eval()
    torch.manual_seed(42); x=torch.randn(1,1,TARGET_SAMPLES)
    with torch.no_grad(): features=model._to_log_mel(x); expected=head(features).numpy()
    fp=a.output/'cnn_head_fp32.onnx'
    torch.onnx.export(head,features,str(fp),input_names=['log_mel'],output_names=['logits'],
        dynamic_axes={'log_mel':{0:'batch'},'logits':{0:'batch'}},opset_version=17,dynamo=False)
    sess=ort.InferenceSession(str(fp),providers=['CPUExecutionProvider'])
    actual=sess.run(None,{'log_mel':features.numpy()})[0]
    result={'fp32_max_abs_diff':float(np.max(np.abs(actual-expected))),
            'fp32_argmax_equal':bool(actual.argmax()==expected.argmax()),'fp32_bytes':fp.stat().st_size}
    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic
        quant=a.output/'cnn_head_dynamic_int8.onnx'
        quantize_dynamic(str(fp),str(quant),weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gemm'])
        qs=ort.InferenceSession(str(quant),providers=['CPUExecutionProvider'])
        q=qs.run(None,{'log_mel':features.numpy()})[0]
        result.update(int8_max_abs_diff=float(np.max(np.abs(q-expected))),int8_argmax_equal=bool(q.argmax()==expected.argmax()),int8_bytes=quant.stat().st_size)
    except Exception as exc: result['int8_error']=repr(exc)
    (a.output/'export_report.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2))

if __name__=='__main__': main()
