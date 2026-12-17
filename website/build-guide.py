"""Run from website/: uv run --with markdown-it-py --with linkify-it-py python build-guide.py"""
import html
import re
from pathlib import Path

from markdown_it import MarkdownIt
from sync_header import secondary_header

md = MarkdownIt('commonmark', {'html': False, 'linkify': True}).enable(['table', 'linkify'])
md.linkify.set({'fuzzy_link': False, 'fuzzy_email': False})
source = re.sub(r'<!--.*?-->', '', Path('llms.txt').read_text(encoding='utf-8'), flags=re.S)
schema_match = re.search(r'Schema version:\s*`([^`]+)`', source)
meta_badge = schema_match.group(1) if schema_match else 'sn120-v2'
preamble, *parts = re.split(r'^## ', source, flags=re.M)

# Preserve incoming anchors from index.html (#start, #live, #payout, #training, #local).
anchors = {
    'Quickstart': 'start',
    '1. Network, model, and epoch rules': 'live',
    '2. Payout and emission': 'payout',
    '3. Register and activate': 'register',
    '4. Build, check, and upload a batch': 'training',
    '5. Public telemetry endpoints': 'telemetry',
    '6. Privacy policy': 'privacy',
    '7. Reference source': 'local',
}
nav_labels = {
    'Quickstart': 'Quickstart',
    '1. Network, model, and epoch rules': 'Network & epochs',
    '2. Payout and emission': 'Payout',
    '3. Register and activate': 'Register',
    '4. Build, check, and upload a batch': 'Submit a batch',
    '5. Public telemetry endpoints': 'Telemetry',
    '6. Privacy policy': 'Privacy',
    '7. Reference source': 'Source',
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
    content.append(f'<section id="{key}"><h2>{html.escape(title)}</h2>{text}<a class="back" href="#top">Back to top ↑</a></section>')

nav = ''.join(f'<a href="#{key}">{label}</a>' for key, label in navigation)
options = ''.join(f'<option value="{key}">{label}</option>' for key, label in navigation)
header = secondary_header()
footer = '''<footer class="secondary"><div class="columns">
<div><h3>Mining</h3><a href="#start">Quickstart</a><a href="#live">Network &amp; epochs</a><a href="#training">Submit a batch</a><a href="#payout">Payout</a></div>
<div><h3>Telemetry</h3><a href="https://affine.io/public/telemetry/index.json">Discovery root ↗</a><a href="https://affine.io/public/telemetry/epoch_status.json">Epoch status ↗</a><a href="https://affine.io/public/telemetry/kings/latest.json">Latest king ↗</a><a href="#privacy">Privacy policy</a></div>
<div><h3>Resources</h3><a href="https://github.com/AffineFoundation/affine">GitHub ↗</a><a href="https://affine.io/llms.txt?raw=1">llms.txt ↗</a><a href="#local">Reference source</a></div>
</div>
<div class="bottom"><div><a href="mailto:hello@affine.io">Email Affine ↗</a><a href="https://discord.gg/bittensor" title="Bittensor community">Discord</a><a href="https://x.com/affine_io">X (Twitter)</a></div><span>© Affine 2026</span></div>
</footer>'''

Path('developers.html').write_text(f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Developers — Affine</title>
<meta name="description" content="Read the Affine SN120 v2 mining and telemetry contract, inspect live evaluation rules, and prepare a training batch."><link rel="icon" href="/favicon.ico" sizes="32x32"><link rel="icon" href="/favicon.svg" type="image/svg+xml"><link rel="icon" href="/favicon.png" type="image/png" sizes="32x32"><link rel="apple-touch-icon" href="/apple-touch-icon.png" sizes="180x180">
<link rel="stylesheet" href="base.css"><link rel="stylesheet" href="site.css"><link rel="stylesheet" href="research.css"><link rel="stylesheet" href="developers.css"></head>
<body class="report guide" id="top"><header>{header}</header><script src="navigation.js"></script>
<main>
<section class="guide-head">
<div class="page-meta"><span>Affine / Developers</span><span>{html.escape(meta_badge)}</span></div>
<h1>Miner &amp; telemetry contract</h1>
<p class="lead">Give your agent this URL and ask it how to get started.</p>
<div class="actions"><a id="agent-guide" class="report-link" href="https://affine.io/llms.txt?raw=1">https://affine.io/llms.txt?raw=1</a><button class="btn" data-copy="agent-guide" aria-live="polite">Copy URL</button><a class="btn light" href="#start">Quickstart</a></div>
</section>
<aside aria-label="Developer sections"><div class="label">Contents</div>{nav}</aside>
<div class="reader">
<select aria-label="Jump to section"><option value="" disabled>Jump to section</option>{options}</select>
<p class="notice">Before submitting, check the <a href="https://affine.io/llms.txt?raw=1">latest contract ↗</a> for live updates.</p>
{''.join(content)}
</div></main>
{footer}
<script src="developers.js"></script></body></html>''', encoding='utf-8')
