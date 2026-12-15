"""Run from website/: uv run --with markdown-it-py --with linkify-it-py python build-guide.py"""
import html
import re
from pathlib import Path

from markdown_it import MarkdownIt
from sync_header import secondary_header, secondary_footer

md = MarkdownIt('commonmark', {'html': False, 'linkify': True}).enable(['table', 'linkify'])
md.linkify.set({'fuzzy_link': False, 'fuzzy_email': False})
source = re.sub(r'<!--.*?-->', '', Path('llms.txt').read_text(), flags=re.S)
date = re.search(r'Generated (.{19}) UTC', source).group(1)
preamble, *parts = re.split(r'^## ', source, flags=re.M)

# Keep existing incoming links useful while rendering only the current guide.
anchors = {
    'The flow in seven steps': 'start',
    '1. Register a hotkey': 'register',
    '2. Train and upload your batch': 'training',
    '3. Pay 30 gamma': 'fees',
    '4. Which batches run': 'live',
    '5. Epochs and the crown': 'epochs',
    '6. Payout': 'payout',
    '7. Live status and results': 'results',
    '8. Test your batch at home': 'local',
    'Source': 'source',
    'Use the model (inference API)': 'inference',
}
nav_labels = {
    'The flow in seven steps': 'Quickstart',
    '1. Register a hotkey': 'Register',
    '2. Train and upload your batch': 'Train and upload',
    '3. Pay 30 gamma': 'Pay',
    '4. Which batches run': 'Live rules',
    '5. Epochs and the crown': 'Epochs',
    '6. Payout': 'Payout',
    '7. Live status and results': 'Live results',
    '8. Test your batch at home': 'Local testing',
    'Source': 'Source',
    'Use the model (inference API)': 'Use the model',
}
content = []
navigation = []
for part in parts:
    title, body = part.split('\n', 1)
    key = anchors[title]
    navigation.append((key, nav_labels[title]))
    text = md.render(body).replace(
        '<table>', '<div class="scrollbox" tabindex="0" role="region" aria-label="Reference table"><table>'
    ).replace('</table>', '</table></div>').replace('<pre>', '<pre tabindex="0">')
    status = '<p class="epoch-status" data-epoch-status role="status" hidden></p>' if key == 'live' else ''
    content.append(f'<section id="{key}"><h2>{html.escape(title)}</h2>{status}{text}<a class="back" href="#top">Back to top ↑</a></section>')

nav = ''.join(f'<a href="#{key}">{label}</a>' for key, label in navigation)
options = ''.join(f'<option value="{key}">{label}</option>' for key, label in navigation)
header = secondary_header()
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
<script src="developers.js"></script><script src="epoch-status.js" defer></script></body></html>''')
