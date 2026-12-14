import sys; sys.path.insert(0,'/home/operator/sn120-liquid/epoch/pkg')
from sn120_epoch import config, publish
c=config.load('/home/operator/sn120-liquid/epoch/epoch_config.json')
rules=publish.rules_markdown(c).replace('## Epochs: one crown per completed epoch','### Epochs: one crown per completed epoch (since 2026-12-14 17:40 UTC)')
block='''**Epochs replace early dropout and threshold crowns (since 2026-12-14 17:40 UTC).** Where the dispatch and SEQ-Balanced text
below describes early stops, sequential looks, cutoffs L(M) or crowning the moment a batch crosses a threshold, this replaces it.
Live epoch state is in `public/evals.json` under `epoch` (cohort, per-batch progress, scores, result); the rules are in `rules.epoch`.

'''+rules+'''
**Epoch 1** opened 2026-12-14 17:40 UTC on head `51f86a13` (king uid 223). Task set: the 4,000-task draw the head's king
bank (K=8) was built on, digest `2c26e1c0345ec526...`; seed commitment `23b1ff73...` (sha256). Cohort: 28 batches (17 batches
interrupted by the 15:21 UTC freeze re-run at no charge, plus 11 newly paid batches). No participant cap, no crown bar.
Batches committed or paid after the 17:40 UTC snapshot go into epoch 2, which opens after epoch 1 closes.
Payout is unchanged: 0.1 each to the 10 most recent kings.

'''
p='/home/operator/sn120-liquid-publish/llms_liquid_section.md'; s=open(p).read()
a='wins. All times are UTC.\n'
assert a in s and 'Epochs replace early dropout' not in s
s=s.replace(a, a+'\n'+block,1); open(p,'w').write(s); print('llms section updated', len(s))