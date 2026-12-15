"""Run from website/: uv run --with markdown-it-py --with linkify-it-py python build-guide.py"""
import html
import re
from pathlib import Path

from markdown_it import MarkdownIt

md = MarkdownIt('commonmark', {'html': False, 'linkify': True}).enable(['table', 'linkify'])
md.linkify.set({'fuzzy_link': False, 'fuzzy_email': False})
source = Path('llms.txt').read_text()
source = re.sub(r'<!-- sn120-[a-z-]*:[^>]*-->', '', source)
source = re.sub(r'<!-- TODO\([^)]*\).*?-->', '', source, flags=re.S)
date = re.search(r'Generated (.{19}) UTC', source).group(1)
parts = re.split(r'^## ', source, flags=re.M)

# Upstream heading prefix -> (site navigation label, stable anchor).
sections = {
    'Live system now': ('Live rules', 'live'),
    'Start here': ('Quickstart', 'start'),
    '1. Network and head': ('Network and head', 'network'),
    '2. The training recipe': ('Training recipe', 'training'),
    '4. Fees and file verdicts': ('Fees and file verdicts', 'fees'),
    '5. Your file': ('Batch format', 'batch'),
    '8. The IRT snapshot': ('IRT snapshot', 'irt'),
    '9. Objects and how to verify them': ('Verify objects', 'objects'),
    '10. Train and score your batch at home': ('Local testing', 'local'),
    '11. Every parameter': ('Parameters', 'parameters'),
    'Rule changelog': ('Rule changes', 'changes'),
    'Use the model': ('Use the model', 'inference'),
}
by_name = {}
headings = [part.split('\n', 1)[0] for part in parts[1:]]
historical_headings = ('10. Train and score your batch at home', '11. Every parameter', 'Rule changelog')
for part in parts[1:]:
    title = part.split('\n', 1)[0]
    matches = [name for name in sections if title.startswith(name)]
    assert len(matches) == 1, f'Unexpected guide heading: {title}'
    by_name[matches[0]] = part
preamble = parts[0]
assert set(by_name) == set(sections), f'Unexpected guide sections: {set(by_name) ^ set(sections)}'
assert 'Live system now: how you are evaluated (epochs' in by_name['Live system now']
parts = [by_name[name] for name in sections]
# The round-era reference sections remain available below the live rules.
assert all(any(title.startswith(historical) for title in headings) for historical in historical_headings)
parts.append('Contract notes\n' + preamble[preamble.index('Generated '):])
names, keys = zip(*(sections[name] for name in sections))
names = [*names, 'Contract notes']
keys = [*keys, 'notes']

from sync_header import secondary_header, secondary_footer
header = secondary_header()
navigation = [*zip(keys, names), ('payout', 'Payout')]
navigation.insert(navigation.index(('notes', 'Contract notes')), navigation.pop())
nav = ''.join(f'<a href="#{k}">{n}</a>' for k, n in navigation)
options = ''.join(f'<option value="{k}">{n}</option>' for k, n in navigation)
content = []
payout = None
for part, key, name in zip(parts, keys, names):
    title, body = part.split('\n', 1)
    status_line = ''
    if key == 'live':
        title = 'Live evaluation rules'
        status_line = '<p class="epoch-status" data-epoch-status role="status" hidden></p>'
        body = body.replace('the round-based text above', 'the round-based sections that follow')
        # Keep the existing rewards link working, using only the live payout rules.
        body, payout = body.split('### 8. Payout', 1)
    if key == 'training':
        title, body = title.split(' (')[0], title.split(' (', 1)[1][:-1] + '\n\n' + body
    if key == 'start':
        # The upstream six-point list wraps within its numbered markers.
        title = 'Prepare your first batch'
        lead, heading, rest = body.partition('### Live task bodies')
        items = re.split(r'\s+[1-6]\.\s+(?=\*\*)', lead)
        assert len(items) == 7 and heading and items[5].startswith('**Read file verdicts and pay the fee.')
        body = ('Check the [live evaluation rules](#live) and [fee](#fees) before uploading.\n\n'
                + '\n\n'.join(f'{i}. {items[i].strip()}' for i in range(1, 7))
                + '\n\n' + heading + rest)
    if key in {'start', 'fees', 'batch', 'irt', 'objects', 'local', 'parameters', 'changes'}:
        body = ('**Historical reference.** This section retains round-era terminology. '
                'The [live epoch rules](#live) decide evaluation, eligibility, crowns and payout.\n\n' + body)
    text = md.render(body).replace(
        '<table>', '<div class="scrollbox" tabindex="0" role="region" aria-label="Reference table"><table>'
    ).replace('</table>', '</table></div>').replace('<pre>', '<pre tabindex="0">')
    content.append(f'<section id="{key}"><h2>{html.escape(title)}</h2>{status_line}{text}<a class="back" href="#top">Back to top ↑</a></section>')
    if key == 'live':
        content.append(f'<section id="payout"><h2>Payout</h2>{md.render(payout)}<a class="back" href="#top">Back to top ↑</a></section>')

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
