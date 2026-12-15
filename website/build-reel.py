"""Rebuild the silent homepage reel with ffmpeg after updating study recordings."""
from pathlib import Path
import re
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent


def ffmpeg(*args):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', *args], cwd=ROOT, check=True)


def encode(output, inputs, filters):
    ffmpeg(*inputs, '-filter_complex', filters, '-an', '-c:v', 'libx264',
           '-crf', '19', '-pix_fmt', 'yuv420p', '-g', '60', '-r', '30', output)


def build(tmp):
    # Keep all 660 frames on the original clock but remove the white fades at the cut.
    encode(tmp/'apps.mp4', ['-i', 'affine-demos.mp4'],
           'trim=start_frame=6:end_frame=654,setpts=PTS-STARTPTS,'
           'tpad=start=6:stop=6:start_mode=clone:stop_mode=clone,'
           'pad=1764:556:0:104:color=0xfcfcfc,setsar=1')
    names = ['apps']
    study = (ROOT/'research.html').read_text()
    for name in re.findall(r'<section class="web-example" id="([a-z]+)"', study):
        inputs = []
        filters = ''
        for i, model in enumerate(('king', 'qwen', 'genesis')):
            inputs.extend(['-i', f'page-demos/{name}_{model}.mp4'])
            filters += f'[{i}:v]scale=556:556:out_range=tv,format=yuv420p,setsar=1[v{i}];'
        # Match the three desktop columns and their 48px gutters.
        filters += '[v0][v1][v2]xstack=inputs=3:layout=0_0|604_0|1208_0:fill=0xfcfcfc'
        encode(tmp/f'{name}.mp4', inputs, filters)
        names.append(name)
    if len(names) == 1:
        raise ValueError('No web examples found')
    manifest = tmp/'reel.txt'
    manifest.write_text(''.join(f"file '{name}.mp4'\n" for name in names))
    ffmpeg('-f', 'concat', '-i', manifest, '-c', 'copy', '-movflags', '+faststart',
           tmp/'performance.mp4')
    (tmp/'performance.mp4').replace(ROOT/'performance.mp4')


if __name__ == '__main__':
    with tempfile.TemporaryDirectory(dir=ROOT) as work:
        build(Path(work))
