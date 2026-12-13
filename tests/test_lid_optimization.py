import json
import wave
import numpy as np
import pytest
import torch

from edge.ai.language_id import EdgeLanguageIdentifier, build_lang_cnn
from scripts.validate_lid_manifests import validate
from scripts.train_lid_large import waveform


@pytest.mark.parametrize('arch', ['2d', 'groupnorm', 'dscnn'])
def test_four_class_checkpoints_load_and_reject_unknown_label_errors(tmp_path, arch):
    path=tmp_path/'model.pt'
    labels=['en','ja','vi','unknown']; model=build_lang_cnn(arch,4)
    torch.save({'arch':arch,'labels':labels,'state_dict':model.state_dict()},path)
    loaded=EdgeLanguageIdentifier(str(path))
    assert loaded._model is not None and loaded.labels == tuple(labels)


def test_validator_catches_speaker_overlap(tmp_path):
    labels=['en','ja','vi','unknown']
    for split_no, split in enumerate(['train','val','test']):
        rows=[]
        for i,label in enumerate(labels):
            path=tmp_path/f'{split}-{label}.wav'
            with wave.open(str(path),'wb') as f:
                f.setparams((1,2,16000,0,'NONE','not compressed'))
                f.writeframes(np.full(80,1+split_no*4+i,dtype='<i2').tobytes())
            rows.append({'audio':str(path),'language':label,'source':'demo',
                         'speaker_id':'duplicate' if i==0 else f'{split}-{label}',
                         'sentence_id':f'{split}-{label}'})
        (tmp_path/f'{split}.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    _,errors=validate(tmp_path)
    assert any('speaker overlap' in e for e in errors)


def test_large_vad_keeps_preroll_and_shape(tmp_path):
    path=tmp_path/'audio.wav'
    samples=np.zeros(16000,dtype='<i2');samples[3200:9600]=5000
    with wave.open(str(path),'wb') as f:
        f.setparams((1,2,16000,0,'NONE','not compressed'));f.writeframes(samples.tobytes())
    result=waveform(path,1)
    assert len(result)==16000 and np.flatnonzero(result)[0]>=1500
    assert np.flatnonzero(result)[0]<=1700


def test_new_frontend_checkpoint_cannot_silently_use_legacy_inference(tmp_path):
    path=tmp_path/'model.pt';model=build_lang_cnn('2d',4)
    torch.save({'arch':'2d','labels':['en','ja','vi','unknown'],
                'state_dict':model.state_dict(),'frontend':'energy_vad_100ms_preroll'},path)
    assert EdgeLanguageIdentifier(str(path))._model is None
