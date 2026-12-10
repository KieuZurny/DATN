"""Draw Chapter 2 diagrams: Arial, 300 DPI, editable SVG, orthogonal routes.

Run from the project root:
    .venv/Scripts/python.exe docs/thesis/figures/draw_chapter2.py
"""
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parents[3]
os.environ.setdefault('MPLCONFIGDIR', str(ROOT / '.tmp/chapter2_refine/mplcache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Circle, Polygon, Ellipse

OUT = Path(__file__).resolve().parent
INK = '#334155'
BLUE = '#eff6ff'
GREY = '#f8fafc'
BRANCH = {'A': '#2563eb', 'B': '#ea580c', 'C': '#7c3aed'}
font_manager.findfont('Arial', fallback_to_default=False)
plt.rcParams.update({'font.family': 'Arial', 'font.size': 10,
                     'svg.fonttype': 'none', 'savefig.facecolor': '#ffffff'})


class Diagram:
    def __init__(self, number, width, height, inches=(7.2, 5.0)):
        self.number, self.width, self.height = number, width, height
        self.fig, self.ax = plt.subplots(figsize=inches)
        self.fig.subplots_adjust(left=.01, right=.99, top=.99, bottom=.01)
        self.ax.set(xlim=(0, width), ylim=(0, height))
        self.ax.axis('off')
        self.boxes, self.routes, self.texts = [], [], []

    def label(self, x, y, text, size=10, color=INK, **kwargs):
        return self.ax.text(x, y, text, ha='center', va='center', fontsize=size,
                            fontfamily='Arial', color=color, linespacing=1.15, **kwargs)

    def box(self, x, y, w, h, text, fill='white', color=INK, size=10):
        assert len(text.splitlines()) <= 2, text
        self.ax.add_patch(Rectangle((x, y), w, h, facecolor=fill,
                                    edgecolor=color, linewidth=1.1))
        artist = self.label(x+w/2, y+h/2, text, size=size)
        self.boxes.append((x, y, w, h))
        self.texts.append((artist, (x, y, w, h)))

    def diamond(self, x, y, w, h, text):
        self.ax.add_patch(Polygon([(x-w/2, y), (x, y+h/2),
                                  (x+w/2, y), (x, y-h/2)],
                                 facecolor=BLUE, edgecolor=INK, linewidth=1.1))
        self.label(x, y, text, size=10)

    def circle(self, x, y, symbol, r=18):
        self.ax.add_patch(Circle((x, y), r, facecolor='white', edgecolor=INK, linewidth=1.1))
        self.label(x, y, symbol, size=12)

    def wire(self, points, color=INK, arrow=True):
        for a, b in zip(points, points[1:]):
            assert a[0] == b[0] or a[1] == b[1], (a, b)
        self.routes.append(points)
        if len(points) > 2:
            self.ax.plot(*zip(*points[:-1]), color=color, linewidth=1.05, solid_capstyle='butt')
        a, b = points[-2:]
        if arrow:
            self.ax.annotate('', xy=b, xytext=a,
                             arrowprops={'arrowstyle': '-|>', 'lw': 1.05, 'color': color,
                                         'shrinkA': 0, 'shrinkB': 0, 'mutation_scale': 8})
        else:
            self.ax.plot([a[0], b[0]], [a[1], b[1]], color=color, linewidth=1.05)

    def dot(self, x, y):
        self.ax.plot(x, y, '.', color=INK, markersize=3)

    def save(self):
        self.fig.canvas.draw()
        renderer = self.fig.canvas.get_renderer()
        for artist, (x, y, w, h) in self.texts:
            bounds = artist.get_window_extent(renderer)
            lower = self.ax.transData.transform((x+3, y+3))
            upper = self.ax.transData.transform((x+w-3, y+h-3))
            assert bounds.x0 >= lower[0] and bounds.x1 <= upper[0], artist.get_text()
            assert bounds.y0 >= lower[1] and bounds.y1 <= upper[1], artist.get_text()
        for points in self.routes:
            for a, b in zip(points, points[1:]):
                for x, y, w, h in self.boxes:
                    if a[0] == b[0]:
                        crosses = x+.01 < a[0] < x+w-.01 and max(min(a[1], b[1]), y+.01) < min(max(a[1], b[1]), y+h-.01)
                    else:
                        crosses = y+.01 < a[1] < y+h-.01 and max(min(a[0], b[0]), x+.01) < min(max(a[0], b[0]), x+w-.01)
                    assert not crosses, ('Wire crosses box', self.number, a, b, (x, y, w, h))
        for ext in ['png', 'svg']:
            self.fig.savefig(OUT / f'Hinh_2_{self.number}.{ext}', dpi=300,
                             facecolor='#ffffff', bbox_inches=None, pad_inches=0)
        plt.close(self.fig)


def link():
    d = Diagram(1, 1200, 790, (7.2, 5.2))
    d.box(20, 645, 100, 62, 'Bit phát', size=9.5)
    d.box(150, 645, 190, 62, 'Ánh xạ QPSK\n16QAM / 64QAM', size=9)
    d.box(370, 645, 300, 62, 'Preamble + IFFT 64\nChèn CP', BLUE, size=10)
    d.box(705, 645, 220, 62, 'Kênh\nAWGN / Rayleigh', size=10)
    d.wire([(120, 676), (150, 676)])
    d.wire([(340, 676), (370, 676)])
    d.wire([(670, 676), (705, 676)])
    d.circle(1025, 676, '+', 20)
    d.wire([(925, 676), (1005, 676)])
    d.label(1025, 758, 'w[n]', size=11)
    d.wire([(1025, 735), (1025, 696)])
    d.box(470, 500, 260, 64, 'Đồng bộ\nBỏ CP', BLUE)
    d.wire([(1045, 676), (1130, 676), (1130, 532), (730, 532)])
    d.wire([(600, 500), (600, 440)], arrow=False)
    d.wire([(180, 440), (1020, 440)], arrow=False)
    for b, x in [('A', 180), ('B', 600), ('C', 1020)]:
        color = BRANCH[b]
        d.dot(x, 440)
        d.label(x-80, 395, f'Nhánh {b}', size=10, color=color)
        d.box(x-80, 140, 160, 54, 'RMS', color=color)
        d.box(x-80, 50, 160, 54, f'CNN {b}', fill=GREY, color=color)
        d.wire([(x, 140), (x, 104)], color)
        if b == 'A':
            d.wire([(x, 440), (x, 194)], color)
        elif b == 'B':
            d.box(x-80, 230, 160, 54, 'FFT', color=color)
            d.wire([(x, 440), (x, 284)], color)
            d.wire([(x, 230), (x, 194)], color)
        else:
            d.box(x-80, 320, 160, 54, 'FFT', color=color)
            d.box(x-95, 230, 190, 54, 'LS + ZF', color=color)
            d.wire([(x, 440), (x, 374)], color)
            d.wire([(x, 320), (x, 284)], color)
            d.wire([(x, 230), (x, 194)], color)
    d.label(790, 328, 'Preamble\nthu / đã biết', size=9)
    d.wire([(790, 300), (790, 257), (925, 257)])
    d.save()


def frame_tensor():
    d = Diagram(2, 1200, 550, (7.2, 3.6))
    d.label(600, 515, 'G1: NFFT = 64; NCP = 16; Nsym = 2', size=11)
    for x, name, fill in [(90, 'Preamble', '#e2e8f0'), (420, 'Payload 1', 'white'), (750, 'Payload 2', 'white')]:
        d.box(x, 390, 55, 74, 'CP', '#e2e8f0', size=9)
        d.box(x+55, 390, 220, 74, name+'\n64 mẫu', fill, size=11)
    d.wire([(585, 390), (585, 330)], arrow=False)
    d.wire([(915, 390), (915, 330)], arrow=False)
    d.wire([(585, 330), (915, 330)], arrow=False)
    d.dot(750, 330)
    d.wire([(750, 330), (750, 270), (195, 270), (195, 210)])
    d.label(310, 350, 'Phần xám: loại bỏ', size=10)
    d.label(910, 285, 'L = 64 × 2 = 128', size=11)
    d.box(70, 135, 250, 75, 'Chuỗi phức\nz[0…127]', BLUE, size=11)
    d.box(420, 135, 250, 75, 'RMS chung\ncho I và Q', BLUE, size=11)
    d.box(780, 115, 350, 115, 'I[0]  I[1]  …  I[L−1]\nQ[0]  Q[1]  …  Q[L−1]', GREY, size=10)
    d.wire([(320, 172.5), (420, 172.5)])
    d.wire([(670, 172.5), (780, 172.5)])
    d.label(955, 255, 'Tensor (2, L)', size=11)
    d.label(955, 65, 'Một lô: (B, 2, L)', size=11)
    d.save()


def architecture():
    d = Diagram(3, 1440, 900, (8.0, 5.3))
    d.label(200, 865, '(a) Mạng SE-ResCNN1D', size=11)
    names = [('I/Q\n(B, 2, L)', 125), ('6-Ch + Stem\n128', 150),
             ('SE-Res 1\n128', 140), ('SE-Res 2\n192', 140),
             ('SE-Res 3\n256', 140), ('QMP\n1024', 140),
             ('BN + FC\n128', 145), ('Linear\n3', 115), ('Softmax', 145)]
    x = 10
    for i, (label, width) in enumerate(names):
        d.box(x, 755, width, 75, label, BLUE if i in [1, 2, 3, 4] else 'white', size=9.5)
        if i: d.wire([(x-20, 792.5), (x, 792.5)])
        x += width+20
    d.label(720, 705, 'QMP: QuadMomentPool; chiều dài L được gộp thành 4 × 256 thành phần', size=10)
    d.ax.add_patch(Rectangle((10, 45), 1420, 605, fill=False, edgecolor=INK, linewidth=1.0, linestyle=(0, (4, 3))))
    d.label(235, 622, '(b) Một khối SEResBlock1D', size=11)
    d.box(40, 345, 100, 60, 'U', BLUE)
    d.wire([(140, 375), (190, 375)], arrow=False)
    d.wire([(190, 240), (190, 510)], arrow=False)
    for y, label in [(480, 'Conv1d\nk=1'), (345, 'Conv1d\nk=5'), (210, 'Conv1d\nk=3, d=8')]:
        d.box(250, y, 180, 60, label, size=10)
        d.dot(190, y+30)
        d.wire([(190, y+30), (250, y+30)])
        d.wire([(430, y+30), (480, y+30)], arrow=False)
    d.wire([(480, 240), (480, 510)], arrow=False)
    d.box(530, 345, 120, 60, 'Concat', GREY, size=9.5)
    d.wire([(480, 375), (530, 375)])
    d.box(690, 345, 220, 60, 'GN + GELU\nConv1×1 + GN', BLUE, size=9)
    d.wire([(650, 375), (690, 375)])
    d.circle(1140, 375, '×')
    d.wire([(910, 375), (1122, 375)])
    d.dot(940, 375)
    d.wire([(940, 375), (940, 450), (500, 450), (500, 550), (550, 550)])
    for i, name in enumerate(['AvgPool', 'FC', 'GELU', 'FC', 'Sigmoid']):
        x = 550+i*150
        d.box(x, 520, 120, 60, name, GREY, size=9)
        if i: d.wire([(x-30, 550), (x, 550)])
    d.label(920, 610, 'SE', size=11)
    d.wire([(1270, 550), (1300, 550), (1300, 450), (1140, 450), (1140, 393)])
    d.circle(1270, 375, '+')
    d.wire([(1158, 375), (1252, 375)])
    d.box(1315, 345, 100, 60, 'GELU', BLUE, size=9)
    d.wire([(1288, 375), (1315, 375)])
    d.wire([(1415, 375), (1440, 375)])
    d.dot(165, 375)
    d.box(730, 70, 230, 60, 'Identity / Conv1×1', GREY, size=9)
    d.wire([(165, 375), (165, 100), (730, 100)])
    d.wire([(960, 100), (1270, 100), (1270, 357)])
    d.label(480, 140, 'Residual', size=10)
    d.save()


def training():
    d = Diagram(4, 1000, 1250, (6.5, 7.2))
    d.box(320, 1120, 360, 75, 'Khởi tạo / học tiếp\nđúng nhánh', BLUE, size=11)
    d.box(320, 980, 360, 75, 'Sinh lô\nepoch kế tiếp', BLUE, size=11)
    d.box(320, 840, 360, 75, 'AMP + AdamW\nCập nhật trọng số', size=11)
    d.box(320, 700, 360, 75, 'Validation G1/G2/G3\n(min F1, mean F1)', size=11)
    for y1, y2 in [(1120, 1055), (980, 915), (840, 775), (700, 635)]:
        d.wire([(500, y1), (500, y2)])
    d.diamond(500, 570, 330, 130, 'Cặp điểm Val\n> kỷ lục?')
    d.box(735, 530, 220, 80, 'Cập nhật\nbest.pt', GREY, size=11)
    d.wire([(665, 570), (735, 570)])
    d.label(697, 600, 'Có', size=10)
    d.wire([(500, 505), (500, 415)])
    d.label(550, 470, 'Không', size=10)
    d.wire([(845, 530), (845, 450), (500, 450)], arrow=False)
    d.dot(500, 450)
    d.box(320, 340, 360, 75, 'Lưu latest.pt\nCập nhật bộ đếm', size=11)
    d.wire([(500, 340), (500, 285)])
    d.diamond(500, 220, 330, 130, 'Đạt patience /\nhết epoch?')
    d.wire([(335, 220), (120, 220), (120, 1017.5), (320, 1017.5)])
    d.label(260, 250, 'Không', size=10)
    d.ax.add_patch(Ellipse((500, 65), 310, 70, facecolor=GREY, edgecolor=INK, linewidth=1.1))
    d.label(500, 65, 'Kết thúc phiên', size=11)
    d.wire([(500, 155), (500, 100)])
    d.label(540, 125, 'Có', size=10)
    d.save()


def inference():
    d = Diagram(5, 1200, 690, (7.2, 4.1))
    d.box(30, 530, 250, 80, 'Test chuẩn\nG1 / G2 / G3', GREY, size=11)
    d.box(30, 390, 250, 80, 'Test tùy chỉnh\nRAM / .npz', GREY, size=11)
    d.wire([(280, 570), (350, 570)], arrow=False)
    d.wire([(280, 430), (350, 430)], arrow=False)
    d.wire([(350, 430), (350, 570)], arrow=False)
    d.dot(350, 500)
    d.box(465, 450, 250, 100, 'SE-ResCNN1D\nSoftmax / argmax', BLUE, size=10)
    d.wire([(350, 500), (465, 500)])
    d.box(465, 240, 250, 75, 'best.pt\neval()', GREY, size=11)
    d.wire([(590, 315), (590, 450)])
    d.wire([(715, 500), (800, 500)], arrow=False)
    d.dot(800, 500)
    d.box(875, 520, 290, 100, 'Accuracy / Macro-F1\nMa trận nhầm lẫn', size=10)
    d.wire([(800, 500), (800, 570), (875, 570)])
    d.box(875, 310, 290, 100, 'Chọn giải ánh xạ\ntrên nhánh C', BLUE, size=10)
    d.wire([(800, 500), (800, 360), (875, 360)])
    d.box(875, 110, 290, 80, 'BER\nđối chiếu', size=11)
    d.wire([(1020, 310), (1020, 190)])
    d.box(465, 110, 250, 80, 'Bit phát gốc\n(nếu có)', GREY, size=11)
    d.wire([(715, 150), (875, 150)])
    d.save()


if __name__ == '__main__':
    for draw in [link, frame_tensor, architecture, training, inference]:
        draw()
    print(json.dumps({'figures': 5, 'dpi': 300, 'font': 'Arial',
                      'formats': ['PNG', 'SVG'], 'routing': 'orthogonal'}))
