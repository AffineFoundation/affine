"""Run from the site directory to update the dashboard's offline snapshot."""
import json, subprocess
from pathlib import Path
if __name__ == '__main__':
    payload = subprocess.check_output(['curl','--max-time','30','-fsSL','https://affine.io/public/evals.json'])
    data = json.loads(payload)
    assert data['netuid']==120 and data['schema']=='sn120-liquid-public-evals-1'
    snapshot = {key:data[key] for key in ('generated_at','netuid','schema','weights','counts')}
    for group in ['in_flight','waiting','evals']:
        fields = ('seat','reason','rollouts','z','head_version_id','batch_sha256','uid','phase','status','delta','n','pass_rate','king_pass_rate','finished_at','started_at','prepared_at')
        snapshot[group]=[{k:e[k] for k in fields if k in e} for e in data[group]
            if group!='evals' or (e['status'] in ('win','lost') and e.get('delta') is not None)]
    assert snapshot['evals'] and snapshot['weights']['weights']
    snapshot['key_count'] = len({e['hotkey'] for e in data['evals'] if e['status'] in ('win','lost') and e.get('delta') is not None})
    out = Path(__file__).with_name('network.js')
    temp = out.with_suffix('.tmp')
    temp.write_text('const snapshot='+json.dumps(snapshot,separators=(',',':'),allow_nan=False)+';\n')
    temp.replace(out)
    print(snapshot['generated_at'],len(snapshot['evals']),snapshot['counts'])
