"""uv run --with markdown-it-py --with linkify-it-py python build-guide.py"""
import re,html
from pathlib import Path
from markdown_it import MarkdownIt
md=MarkdownIt('commonmark',{'html':False,'linkify':True}).enable(['table','linkify'])
md.linkify.set({'fuzzy_link':False,'fuzzy_email':False})
source=Path('llms.txt').read_text()
source=re.sub(r'<!-- sn120-[a-z-]*:[^>]*-->','',source)
date=re.search(r'Generated (.{19}) UTC',source).group(1)
parts=re.split(r'^## ',source,flags=re.M)
names=['Live rules','Quickstart','Network and head','Training recipe','Rounds','Queue and fees','Batch format','Judging','Payout','IRT snapshot','Verify objects','Local testing','Parameters','Rule changes','Contract notes']
keys=['live','start','network','training','rounds','fees','batch','judging','payout','irt','objects','local','parameters','changes','notes']
assert len(names)==len(parts) and parts[-1].startswith('Live system now')
parts=[parts[-1],*parts[1:-1],'Contract notes\n'+parts[0][parts[0].index('Generated '):]]
from sync_header import secondary_header, secondary_footer
header=secondary_header()
nav=''.join(f'<a href="#{k}">{n}</a>' for k,n in zip(keys,names))
options=''.join(f'<option value="{k}">{n}</option>' for k,n in zip(keys,names))
content=[]
for part,k,n in zip(parts,keys,names):
 title,body=part.split('\n',1)
 if k=='training':title,body=title.split(' (')[0],title.split(' (')[1][:-1]+'\n\n'+body
 if k=='start':
  # The upstream nine-point list wraps within its numbered markers.
  # Keep the archived round rules separate from today's setup instructions.
  title='Prepare your first batch'
  lead, heading, rest=body.partition('### Live task bodies')
  items=re.split(r'\s+[1-9]\.\s+(?=\*\*)',lead)
  assert len(items)==10 and heading and items[5].startswith('**Read file verdicts')
  body=('Check the [live evaluation rules](#live) and [fee](#fees) before uploading. '
        'A valid submission can start a paid evaluation immediately.\n\n'
        + '\n\n'.join(f'{i}. {items[i].strip()}' for i in range(1,5))
        + '\n\n5. **Check the result.** Find your UID in [the public evaluation feed](https://affine.io/public/evals.json).'
        '\n\n'
        + '### Earlier round rules (historical)\n\n'
        + 'The original quickstart continued with these five steps. Since December 11, one sequential test replaces the separate confirmation round.\n\n'
        + '\n\n'.join(f'{i}. {items[i].strip()}' for i in range(5,10))
        + '\n\n'+heading+rest)
 if k=='live':
  title='Live evaluation rules'
  body=body.replace('the round-based text above','the round-based sections that follow').replace('eval fee above','see Queue and fees')
 text=md.render(body).replace('<table>', '<div class="scrollbox" tabindex="0" role="region" aria-label="Reference table"><table>').replace('</table>','</table></div>').replace('<pre>','<pre tabindex="0">')
 content.append(f'<section id="{k}"><h2>{html.escape(title)}</h2>{text}<a class="back" href="#top">Back to top ↑</a></section>')
Path('developers.html').write_text(f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Developers — Affine</title>
<meta name="description" content="Read the Affine mining contract, inspect live evaluation rules and prepare a training batch."><link rel="icon" href="/favicon.ico" sizes="32x32"><link rel="icon" href="/favicon.svg" type="image/svg+xml"><link rel="icon" href="/favicon.png" type="image/png" sizes="32x32"><link rel="apple-touch-icon" href="/apple-touch-icon.png" sizes="180x180">
<link rel="stylesheet" href="base.css"><link rel="stylesheet" href="site.css"><link rel="stylesheet" href="research.css"><link rel="stylesheet" href="developers.css"></head>
<body class="report guide" id="top"><header>{header}</header><script src="navigation.js"></script><script defer src="inference.js"></script>
<main>
<section class="guide-head">
<div class="page-meta"><span>Affine / Developers</span><span>{date[:16]} UTC</span></div>
<h1>Miner contract</h1>
<p class="lead">Give your agent this URL and ask it how to get started.</p>
<div class="actions"><a id="agent-guide" class="report-link" href="https://affine.io/llms.txt?raw=1">https://affine.io/llms.txt?raw=1</a><button class="btn" data-copy="agent-guide" aria-live="polite">Copy URL</button><a class="btn light" href="#start">Quickstart</a></div>
</section>
<aside aria-label="Developer sections"><div class="label">Contents</div>{nav}</aside>
<div class="reader">
<select aria-label="Jump to section"><option value="" disabled>Jump to section</option>{options}</select>
<p class="notice">Before submitting, check the <a href="https://affine.io/llms.txt?raw=1">latest contract ↗</a> for changes since this snapshot.</p>
{''.join(content)}
</div></main>
{secondary_footer()}
<script src="developers.js"></script></body></html>''')
