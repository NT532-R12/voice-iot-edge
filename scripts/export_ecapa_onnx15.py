"""Attempt full ECAPA export; separately test feature-input graph and quantization."""
import argparse,json,sys,time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import torch
from onnxruntime.quantization import quantize_dynamic, QuantType
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.train_lid_large import waveform

class Full(torch.nn.Module):
    def __init__(self,model):super().__init__();self.model=model
    def forward(self,x):return self.model.classify_batch(x)[0]

class Features(torch.nn.Module):
    def __init__(self,model):super().__init__();self.mods=model.mods
    def forward(self,x):
        lengths=torch.ones(x.shape[0],device=x.device)
        x=self.mods.mean_var_norm(x,lengths)
        x=self.mods.embedding_model(x,lengths)
        return self.mods.classifier(x).squeeze(1)

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    if a.output.exists():raise SystemExit('use fresh output')
    a.output.mkdir(parents=True);torch.set_num_threads(2);source=(ROOT/'data/lid-teacher-ecapa').resolve()
    model=EncoderClassifier.from_hparams(source=str(source),savedir=str((a.output/'loaded').resolve()),overrides={'pretrained_path':str(source)},local_strategy=LocalStrategy.COPY,run_opts={'device':'cpu'})
    rows=[json.loads(s) for s in (ROOT/'data/lid-fleurs-large/manifests/val.jsonl').read_text(encoding='utf8').splitlines() if s]
    x=torch.from_numpy(np.stack([waveform(r['audio'],4) for r in rows[:2]]));result={}
    try:
        torch.onnx.export(Full(model).eval(),(x[:1],),str(a.output/'full-waveform.onnx'),input_names=['audio'],output_names=['scores'],opset_version=17,dynamo=False)
        result['full_export']='success'
    except Exception as e:result['full_export']='failed';result['full_error']=str(e)[:2000]
    with torch.inference_mode():fbank=model.mods.compute_features(x);expected=Features(model).eval()(fbank).numpy()
    graph=a.output/'ecapa-features-fp32.onnx'
    try:
        torch.onnx.export(Features(model).eval(),(fbank,),str(graph),input_names=['fbank'],output_names=['scores'],opset_version=17,dynamo=False,dynamic_axes={'fbank':{0:'batch',1:'frames'},'scores':{0:'batch'}})
        sess=ort.InferenceSession(str(graph),providers=['CPUExecutionProvider']);actual=sess.run(None,{'fbank':fbank.numpy()})[0]
        result['feature_export']='success';result['feature_parity_max_abs']=float(np.max(np.abs(expected-actual)));result['feature_top1_equal']=bool(np.all(expected.argmax(-1)==actual.argmax(-1)));result['feature_bytes']=graph.stat().st_size
        quant=a.output/'ecapa-features-int8.onnx';quantize_dynamic(str(graph),str(quant),weight_type=QuantType.QInt8,op_types_to_quantize=['MatMul','Gemm'])
        qs=ort.InferenceSession(str(quant),providers=['CPUExecutionProvider']);q=qs.run(None,{'fbank':fbank.numpy()})[0]
        result['quant_export']='success';result['quant_bytes']=quant.stat().st_size;result['quant_max_abs']=float(np.max(np.abs(actual-q)));result['quant_top1_equal']=bool(np.all(actual.argmax(-1)==q.argmax(-1)))
    except Exception as e:result['feature_or_quant_error']=repr(e)
    (a.output/'result.json').write_text(json.dumps(result,indent=2),encoding='utf8');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
