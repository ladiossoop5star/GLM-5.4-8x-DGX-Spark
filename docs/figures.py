"""Render the documented measurements and the eight-rank logical topology to SVG."""
import argparse
from html import escape
from math import log10
from pathlib import Path
from xml.etree import ElementTree

ROOT = Path(__file__).parent
INK = '#112a41'
MUTED = '#476075'
TEAL = '#007869'
BLUE = '#2858bd'
LINE = '#cbd9e4'


class Figure:
    def __init__(self, height, title, description, bg):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="1120" height="{height}" '
            f'viewBox="0 0 1120 {height}" role="img" aria-labelledby="title desc">',
            f'<title id="title">{escape(title)}</title><desc id="desc">{escape(description)}</desc>',
            '<g font-family="DejaVu Sans, Arial, sans-serif">',
        ]
        self.rect(0, 0, 1120, height, bg, 18)

    def rect(self, x, y, w, h, fill, radius=0):
        self.parts.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" '
                          f'rx="{radius}" fill="{fill}"/>')

    def label(self, x, y, text, size=18, color=INK, weight=400, anchor='start'):
        self.parts.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                          f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(text))}</text>')

    def line(self, x1, y1, x2, y2, color, width=2):
        self.parts.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" '
                          f'stroke-width="{width}" fill="none"/>')

    def dot(self, x, y, color, r=6):
        self.parts.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}"/>')

    def svg(self):
        return '\n'.join(self.parts + ['</g>', '</svg>', ''])


def topology():
    white, gray, dark, a, b, gold = '#f4fbff', '#b1cada', '#0b2032', '#53dfbf', '#80b7ff', '#ffd483'
    f = Figure(580, 'Eight GB10 systems on two RoCEv2 rails',
               'Rank zero serves the API. All eight ranks connect to both rails. '
               'One storage rank exports weights to the other seven. Each rank has private NVMe.', dark)
    f.label(40, 48, 'Eight GB10 nodes   /   two RoCEv2 rails', 29, white, 700)
    f.label(1080, 46, 'TP8    DCP8    PP1', 19, gray, 700, 'end')
    f.rect(40, 78, 306, 74, '#16364b', 12)
    f.label(58, 107, 'OpenAI API', 19, white, 700)
    f.label(58, 134, 'Rank 0  ·  port 9527', 17, gray)
    f.rect(371, 78, 709, 74, '#16364b', 12)
    f.label(392, 107, 'Single-copy weights   /   NFS 4.2', 19, gold, 700)
    f.label(392, 134, 'One storage rank  ·  seven read-only clients  ·  282 shards', 17, white)
    f.line(100, 152, 100, 215, white, 3)
    f.line(726, 152, 726, 182, gold)
    f.line(124, 182, 1034, 182, gold)
    for i in range(8):
        x = 40 + i * 130
        f.line(x + 84, 182, x + 84, 215, gold)
        f.dot(x + 84, 182, gold, 4)
        f.rect(x, 215, 117, 131, '#1c4155' if i == 0 else '#143249', 10)
        f.label(x + 58, 249, f'Rank {i}', 19, white, 700, 'middle')
        f.label(x + 58, 276, 'GB10', 17, gray, 400, 'middle')
        f.rect(x + 11, 292, 95, 36, '#0b2337', 6)
        f.label(x + 58, 316, 'NVMe', 16, white, 700, 'middle')
        f.line(x + 40, 346, x + 40, 389, a, 3)
        f.line(x + 76, 346, x + 76, 428, b, 3)
    for end, color, offset in [(389, a, 40), (428, b, 76)]:
        f.line(40, end, 1080, end, color, 3)
        for i in range(8):
            f.dot(40 + i * 130 + offset, end, color)
    f.label(40, 480, 'Rail A   /   4 peers', 20, a, 700)
    f.label(40, 510, 'Pairs with opposite rank parity', 17, white)
    f.label(580, 480, 'Rail B   /   3 peers', 20, b, 700)
    f.label(580, 510, 'Pairs with the same rank parity', 17, white)
    f.label(40, 556, 'Logical paths for one-shot collectives. NFS may share the first interface.', 16, gray)
    return f.svg()


def rows(prefix, count):
    lines = (ROOT / 'benchmarks.md').read_text().splitlines()
    i = next(n for n, line in enumerate(lines) if line.startswith(prefix))
    return [[field.strip() for field in line.strip('|').split('|')] for line in lines[i+2:i+2+count]]


def performance():
    values = rows('| Input tokens | Cold', 3)
    f = Figure(520, 'Time to first token after an engine restart',
               'Cold input and persistent NVMe replay, in seconds, on the reference 512-token split.', '#f3f7fb')
    f.label(36, 48, 'Time to first token after a restart', 29, INK, 700)
    f.label(36, 83, 'Historical measurements  /  eight GB10s  /  split at 512 tokens  /  zero GPU hits', 17, MUTED)
    f.rect(24, 110, 1072, 334, '#ffffff', 12)
    f.label(48, 153, 'Input tokens', 17, INK, 700)
    f.label(247, 153, 'Seconds   ·   log scale', 17, MUTED)
    f.dot(755, 147, TEAL)
    f.label(770, 153, 'NVMe replay', 17, TEAL, 700)
    f.dot(941, 147, BLUE)
    f.label(956, 153, 'Cold', 17, BLUE, 700)

    def pos(value):
        return round(248 + 634 * log10(value) / log10(200), 2)

    for tick in (1, 2, 5, 10, 20, 50, 100, 200):
        x = pos(tick)
        f.line(x, 178, x, 384, '#dce5ed', 1)
        f.label(x, 416, tick, 16, MUTED, 400, 'middle')
    for index, (tokens, before, _, _, after) in enumerate(values):
        y = 203 + index * 77
        cold, replay = [float(s.split()[0]) for s in (before, after)]
        x1, x2 = pos(replay), pos(cold)
        f.label(48, y+7, tokens, 21, INK, 700)
        f.line(x1, y, x2, y, LINE, 5)
        f.dot(x1, y, TEAL, 8)
        f.dot(x2, y, BLUE, 8)
        f.label(x1-16, y+6, f'{replay:.3f}', 17, TEAL, 700, 'end')
        f.label(x2+16, y+6, f'{cold:.3f}', 17, BLUE, 700)
        f.label(1062, y+6, f'{cold / replay:.1f}×', 19, INK, 700, 'end')
    f.label(36, 486, 'Right column shows cold time divided by replay time. Each replay recomputed 512 tokens.', 17, MUTED)
    return f.svg()


def split():
    values = rows('| Step tokens | Threshold 512', 4)
    f = Figure(448, 'Median response times by prefill split threshold',
               'Three paired prompts per input length with one output token. Times in milliseconds.', '#f3f7fb')
    f.label(36, 48, 'Short prefill steps', 29, INK, 700)
    f.label(36, 83, 'Median wall time in ms  /  three paired prompts per length  /  one output token', 17, MUTED)
    f.rect(24, 108, 1072, 274, '#ffffff', 12)
    f.label(48, 144, 'Step tokens', 17, INK, 700)
    for x, c, text in ((230, BLUE, 'Threshold 512'), (460, TEAL, 'Threshold 256')):
        f.rect(x, 131, 18, 12, c, 2)
        f.label(x+28, 144, text, 17, c, 700)
    f.label(1060, 144, 'Time saved', 17, INK, 700, 'end')
    for i, (size, a, b) in enumerate(values):
        y = 181 + i * 52
        f.label(48, y+9, size, 20, INK, 700)
        for s, color, dy in [(a, BLUE, -13), (b, TEAL, 6)]:
            length = round(650 * float(s), 2)
            f.rect(230, y+dy, length, 14, color, 3)
            f.label(length+241, y+dy+13, f'{1000*float(s):.1f}', 16, color, 700)
        f.label(1060, y+9, f'{1000*(float(a)-float(b)):.0f} ms', 18, INK, 700, 'end')
    f.label(36, 422, 'Applies to the 256–511 token range. A separate mixed-load test showed a small slowdown.', 17, MUTED)
    return f.svg()


def main_table(prefix, count):
    lines = (ROOT.parent / 'README.md').read_text().splitlines()
    start = next(i for i, row in enumerate(lines) if row.startswith(prefix)) + 2
    values = [line.strip('|').split('|') for line in lines[start:start+count]]
    if len(values) != count or lines[start+count].startswith('|'):
        raise ValueError(f'Check the number of rows in {prefix}')
    return [[float(v.strip().rstrip('%').replace(',', '')) for v in row] for row in values]


def decode():
    values = main_table('| Requests | Coding |', 6)
    f = Figure(436, 'Output throughput by concurrency',
               'Five equally weighted tasks. Total speed rises from 26.68 to 106.03 tokens '
               'per second. Average user speed falls from 26.68 to 7.21.', '#f3f7fb')
    f.label(36, 47, 'Decode scaling', 29, INK, 700)
    f.label(36, 81, 'Five workloads  /  256 output tokens per request  /  GPU prefix cache  /  MTP2', 17, MUTED)
    for start, color, title, col, ymax in [(24, BLUE, 'Total output', 6, 120),
                                           (570, TEAL, 'Mean per user', 7, 30)]:
        f.rect(start, 105, 526, 302, '#ffffff', 12)
        f.label(start+22, 142, title, 21, INK, 700)
        f.label(start+502, 142, 'tok/s', 17, MUTED, 400, 'end')
        for step in range(3):
            y = 337 - step*81
            f.line(start+61, y, start+(72 if step == 2 else 506), y, LINE, 1)
            f.label(start+49, y+5, str(step*ymax//2), 15, MUTED, 400, 'end')
        for i, row in enumerate(values):
            x = start + 100 + 73*i
            height = round(162*row[col]/ymax, 2)
            f.rect(x-21, 337-height, 42, height, color, 3)
            f.label(x, 327-height, f'{row[col]:.2f}', 16, color, 700, 'middle')
            f.label(x, 363, str(int(row[0])), 16, INK, 700, 'middle')
        f.label(start+281, 390, 'Concurrent requests', 15, MUTED, 400, 'middle')
    return f.svg()


def context():
    values = main_table('| Input tokens | Cold tok/s |', 9)
    f = Figure(563, 'Cold processing rate and time to first token',
               'One request at a time. Each row compares an uncached input with an '
               'identical prompt replayed from the GPU cache.', '#f3f7fb')
    f.label(36, 47, 'From 4,096 tokens to a near-full context', 28, INK, 700)
    f.label(36, 81, 'Single request  /  zero initial hits  /  one output token on the cold pass', 17, MUTED)
    f.rect(24, 106, 1072, 427, '#ffffff', 12)
    for x, text, color, anchor in [(48, 'Input tokens', INK, 'start'),
                                    (225, 'Cold prefill  ·  tok/s', BLUE, 'start'),
                                    (863, 'Cold TTFT', INK, 'end'),
                                    (1060, 'GPU replay', TEAL, 'end')]:
        f.label(x, 143, text, 17, color, 700, anchor)
    f.line(48, 162, 1060, 162, LINE, 1)
    for i, (length, speed, cold, warm, *_) in enumerate(values):
        y = 193 + i * 39
        f.label(48, y, f'{length:,.0f}', 18, INK, 700)
        width = round(380*speed/800, 2)
        f.rect(225, y-15, 380, 17, '#e5edf8', 3)
        f.rect(225, y-15, width, 17, BLUE, 3)
        f.label(688, y, f'{speed:.2f}', 17, BLUE, 700, 'end')
        f.label(863, y, f'{cold:,.2f} s', 17, INK, 400, 'end')
        f.label(1060, y, f'{warm:.2f} s', 17, TEAL, 700, 'end')
    return f.svg()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='compare checked-in SVGs without writing')
    args = parser.parse_args()
    for name, generate in [('topology', topology), ('restart', performance), ('prefill', split),
                           ('decode', decode), ('context', context)]:
        output = ROOT / 'assets' / f'{name}.svg'
        svg = generate()
        ElementTree.fromstring(svg)
        if args.check:
            if output.read_text() != svg:
                raise SystemExit(f'{output.name} is stale. Run python3 docs/figures.py')
        else:
            output.write_text(svg)
