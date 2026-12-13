"""CPU pilot of Fbank+ECAPA ONNX graphs; no actuation. This is not a full ONNX pipeline."""
import argparse,json,sys,time,threading
from pathlib import Path
import numpy as np
import psutil,torch,onnxruntime as ort
from sklearn.metrics import f1_score
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from scripts.train_lid_large import LABELS,waveform
from scripts.evaluate_ecapa_teacher import aggregate

def main():
    p=argparse.ArgumentParser();p.add_argument('--graph',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--manifest',type=Path,default=ROOT/'data/lid-fleurs-large/manifests/val.jsonl');p.add_argument('--limit-per-class',type=int,default=10);p.add_argument('--threads',type=int,default=2);a=p.parse_args()
    from speechbrain.inference.classifiers import EncoderClassifier
    from speechbrain.utils.fetching import LocalStrategy
    a.output.mkdir(parents=True,exist_ok=True);torch.set_num_threads(a.threads)
    rows=[json.loads(s) for s in a.manifest.read_text(encoding='utf8').splitlines() if s];counts={x:0 for x in LABELS};picked=[]
    for r in rows:
        if counts[r['language']]<a.limit_per_class:picked.append(r);counts[r['language']]+=1
    proc=psutil.Process();peak=[proc.memory_info().rss];stop=threading.Event()
    def monitor():
        while not stop.wait(.05):peak[0]=max(peak[0],proc.memory_info().rss)
    threading.Thread(target=monitor,daemon=True).start();started=time.perf_counter()
    source=(ROOT/'data/lid-teacher-ecapa').resolve();m=EncoderClassifier.from_hparams(source=str(source),savedir=str((a.output/'loaded').resolve()),overrides={'pretrained_path':str(source)},local_strategy=LocalStrategy.COPY,run_opts={'device':'cpu'})
    options=ort.SessionOptions();options.intra_op_num_threads=a.threads;session=ort.InferenceSession(str(a.graph),sess_options=options,providers=['CPUExecutionProvider']);load=(time.perf_counter()-started)*1000
    labels=m.hparams.label_encoder.ind2lab;records=[]
    for r in picked:
        start=time.perf_counter();audio=waveform(r['audio'],4)
        with torch.inference_mode():fbank=m.mods.compute_features(torch.from_numpy(audio)[None,:]).numpy()
        z=session.run(None,{'fbank':fbank})[0];probs=aggregate(torch.tensor(z),labels).numpy()[0]
        records.append({'expected':r['language'],'predicted':LABELS[int(probs.argmax())],'elapsed_ms':(time.perf_counter()-start)*1000})
    stop.set();y=[LABELS.index(r['expected']) for r in records];pred=[LABELS.index(r['predicted']) for r in records];times=np.array([r['elapsed_ms'] for r in records])
    result={'n':len(records),'accuracy':float(np.mean(np.array(y)==pred)),'macro_f1':float(f1_score(y,pred,labels=range(4),average='macro',zero_division=0)), 'mean_ms':float(times.mean()),'p50_ms':float(np.percentile(times,50)),'p95_ms':float(np.percentile(times,95)), 'load_both_ms':load,'peak_process_rss_mb':peak[0]/1048576,'graph_bytes':a.graph.stat().st_size,'threads':a.threads,'note':'WAV read, energy VAD, SpeechBrain PyTorch Fbank and ONNX graph; includes first inference; CPU pilot, not ARM64'}
    (a.output/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf8');(a.output/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records),encoding='utf8');print(json.dumps(result,indent=2),flush=True)
if __name__=='__main__':main()
