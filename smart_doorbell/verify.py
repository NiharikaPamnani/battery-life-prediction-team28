"""Verify board captures against the scene, USB counters, hub state and experiment design."""
import json
from pathlib import Path
from statistics import mean

from score_scene import score


def read(name):
    return json.loads(Path(name).read_text())


def check(run, truth):
    r = run
    s = r['summary']
    assert r['source']=='board' and r['valid'] and not r['problems'] and not r['hub_problems']
    assert r['team']==28 and r['speed']==1 and r['seconds']==truth['seconds']==300
    assert s['why']=='end' and s['audio_samples']==4800000 and s['imu_samples']==15000
    assert s['frames_ok']==30001 and not any(s[k] for k in ('bad_crc','bad_len','missing_frames'))
    assert s['bytes_in']==10170013 and s['bytes_out']==27*s['events']+20*s['actions']
    assert r['laptop']['frames_dropped_from_board']==r['laptop']['resyncs']==0
    for field in ('actions','events'):
        assert [x['seq'] for x in r[field]]==list(range(s[field]))
    for m in ('word','gesture'):
        assert [r['info'][m+'_'+k] for k in ('model','kernel','place')]==['qat8','simd','sram']
    assert len(r['hub_replies'])==s['actions']>0
    dnd=False
    for action, rep in zip(r['actions'], r['hub_replies']):
        a=action['action']
        assert (rep['t'],rep['action'])==(action['t'],a)
        assert rep['reply'] and rep['days_left'] is not None and rep['battery_source']=='A1 server http://127.0.0.1:8001'
        if a=='dnd':
            dnd=not dnd
        assert rep['dnd']==dnd
        assert rep['notified']==(a!='dnd' and not (dnd and a in ('ring','message')))
    return score(r,truth)


def evaluate():
    bench=read('board_check.json')
    assert len(bench['bench'])==18 and all(x['warm'] and x['cold'] and not x['error'] for x in bench['bench'])
    runs,scores={},{}
    standard=None
    for day, suffix in [(1,''),(2,'_day2')]:
        truth=read(f'scene_28{suffix}_truth.json')
        for tag,threshold in [('baseline',.8),('final',.88)]:
            key=f'{day}_{tag}'
            r=read(f'run_28{suffix}_{tag}.json')
            assert r['day']==day and r['tag']==tag and float(r['info']['gest_thr'])==threshold
            config=r['settings'].replace(f'gest_thr={threshold:.3f}', 'gest_thr=*')
            standard=standard or config
            assert config==standard
            if tag=='final':
                assert r['scene']==runs[f'{day}_baseline']['scene']
            scores[key]=check(r,truth)
            runs[key]=r
            print(key, scores[key]['actions']['correct'], 'correct,',len(r['hub_replies']),'replies,',
                  round(mean(x['from_board_ms'] for x in r['hub_replies']),2),'ms')
    return runs,scores


if __name__=='__main__':
    runs,scores=evaluate()
    Path('board_scores.json').write_text(json.dumps(scores,indent=2))
