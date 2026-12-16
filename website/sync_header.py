"""Use the homepage as the canonical header for every static page."""
from pathlib import Path
root = Path(__file__).resolve().parent
def secondary_header():
    html = (root / 'index.html').read_text()
    header = html.split('<header>',1)[1].split('</header>',1)[0]
    return header.replace('href="#','href="index.html#')

def secondary_footer():
    html = (root / 'index.html').read_text()
    links = html.split('<div class="columns">',1)[1].split('</footer>',1)[0]
    dialog = html.split('<dialog',1)[1].split('</dialog>',1)[0]
    return '<footer class="secondary"><div class="columns">' + links.replace('href="#','href="index.html#') + '</footer>\n<dialog' + dialog + '</dialog>'

if __name__ == '__main__':
    for name in ('developers','research','affine-i-9b','paper'):
        path = root / (name + '.html')
        before, tail = path.read_text().split('<header>',1)
        _, after = tail.split('</header>',1)
        page = before + '<header>' + secondary_header() + '</header>' + after
        before, rest = page.split('<footer',1)
        rest = rest.split('</footer>',1)[1]
        if '<dialog' in rest:
            rest = rest.split('</dialog>',1)[1]
        path.write_text(before + secondary_footer() + rest)
