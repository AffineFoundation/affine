
import json
R='/home/operator/sn120-liquid'
c=json.load(open(R+'/epoch/pkg/epoch_config.json'))
j=json.load(open(R+'/headapply/refjob-51f86a13/job.s4000.json'))
j['irt_snapshot_path']=R+'/irt/irt-fc0e94b908e4da813d0053c62c07f2e1b1bd930de4553b2f77e6e58e5099da55.json'
json.dump(j,open(R+'/epoch/refjob-e0001.json','w'))
c.update({
 'capacity': {'target_gpus': 32, 'max_nodes': 4},
 'head_refjob': R+'/epoch/refjob-e0001.json',
 'prepare_cmd': [R+'/epoch/adopt_seat.sh','{uid}','{hotkey}','{batch}','{seat}'],
 'inference_status_cmd': ['cat', R+'/epoch/inference_status.json'],
 'seat_minutes': 200,
 'crown_block': 9721497,
})
c['paths']['site']='/home/operator/subnet120/affine/website/public'
json.dump(c,open(R+'/epoch/epoch_config.json','w'),indent=1)
print(json.dumps({k:c[k] for k in ('crown_bar','participant_cap','head_refjob','king_bank_name','bank_building','capacity','auto_crown','auto_next')}))
