import json
import wave
import numpy as np
import pytest

from scripts.train_lid_large import LABELS, read_and_validate, waveform


def make_wav(path, value):
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','not compressed'))
        a=np.zeros(16000,dtype='<i2');a[3200:6400]=value;f.writeframes(a.tobytes())


def test_train_and_eval_frontend_same_for_every_duration(tmp_path):
    p=tmp_path/'clip.wav';make_wav(p,10000)
    for duration in (1,2,3,4):
        a=waveform(p,duration);b=waveform(p,duration)
        np.testing.assert_array_equal(a,b)
        assert len(a)==duration*16000
        assert 1500 <= np.flatnonzero(a)[0] <= 1700


def test_official_split_sentence_leakage_rejected(tmp_path):
    for split,remote in [('train','train'),('val','dev'),('test','test')]:
        rows=[]
        for i,label in enumerate(LABELS):
            rows.append({'audio':str(tmp_path/'missing.wav'),'language':label,'source':'google/fleurs',
                         'source_locale':label,'official_split':remote,'original_file':split+label+'.wav',
                         'sentence_id':'same' if label=='en' else split+label})
        (tmp_path/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    with pytest.raises(ValueError,match='sentence ID'):read_and_validate(tmp_path)


def test_commonvoice_local_import_and_group_validation(tmp_path, monkeypatch):
    import csv
    import sys
    from scripts.import_common_voice_lid import main
    specs=[]
    for label in LABELS:
        source=tmp_path/label; (source/'clips').mkdir(parents=True)
        specs.extend(['--locale',f'{label}={source}'])
        for split in ('train','dev','test'):
            name=f'{split}-{label}.wav';make_wav(source/'clips'/name,1000+len(specs)*100+{'train':1,'dev':2,'test':3}[split])
            # Distinct per-label/sample waveform so deduplication does not hide labels.
            with (source/f'{split}.tsv').open('w',encoding='utf8',newline='') as f:
                w=csv.DictWriter(f,fieldnames=['client_id','path','sentence'],delimiter='\t');w.writeheader()
                w.writerow({'client_id':f'{split}-{label}','path':name,'sentence':f'{split} {label}'})
    out=tmp_path/'output'
    monkeypatch.setattr(sys,'argv',['import_common_voice_lid.py',*specs,'--version','test','--output',str(out)])
    main()
    result=read_and_validate(out/'manifests')
    assert all(len(rows)==4 for rows in result.values())
