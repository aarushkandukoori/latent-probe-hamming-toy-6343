"""Standard-library PNG fallback for the toy demo figure (synthetic data).

Used only when matplotlib cannot be imported, so the demo still runs end to
end on a bare Python 3. Draws the same two panels in grayscale, 900x600 px,
with a tiny 5x7 bitmap font (text is shown in capitals).
"""
import math
import struct
import zlib

# 5x7 glyphs, one int per row, bit 16 is the leftmost pixel
FONT = {
    "A": (14, 17, 17, 31, 17, 17, 17), "B": (30, 17, 17, 30, 17, 17, 30),
    "C": (14, 17, 16, 16, 16, 17, 14), "D": (28, 18, 17, 17, 17, 18, 28),
    "E": (31, 16, 16, 30, 16, 16, 31), "F": (31, 16, 16, 30, 16, 16, 16),
    "G": (14, 17, 16, 23, 17, 17, 15), "H": (17, 17, 17, 31, 17, 17, 17),
    "I": (14, 4, 4, 4, 4, 4, 14), "J": (7, 2, 2, 2, 2, 18, 12),
    "K": (17, 18, 20, 24, 20, 18, 17), "L": (16, 16, 16, 16, 16, 16, 31),
    "M": (17, 27, 21, 21, 17, 17, 17), "N": (17, 17, 25, 21, 19, 17, 17),
    "O": (14, 17, 17, 17, 17, 17, 14), "P": (30, 17, 17, 30, 16, 16, 16),
    "Q": (14, 17, 17, 17, 21, 18, 13), "R": (30, 17, 17, 30, 20, 18, 17),
    "S": (15, 16, 16, 14, 1, 1, 30), "T": (31, 4, 4, 4, 4, 4, 4),
    "U": (17, 17, 17, 17, 17, 17, 14), "V": (17, 17, 17, 17, 17, 10, 4),
    "W": (17, 17, 17, 21, 21, 21, 10), "X": (17, 17, 10, 4, 10, 17, 17),
    "Y": (17, 17, 10, 4, 4, 4, 4), "Z": (31, 1, 2, 4, 8, 16, 31),
    "0": (14, 17, 19, 21, 25, 17, 14), "1": (4, 12, 4, 4, 4, 4, 14),
    "2": (14, 17, 1, 2, 4, 8, 31), "3": (31, 2, 4, 2, 1, 17, 14),
    "4": (2, 6, 10, 18, 31, 2, 2), "5": (31, 16, 30, 1, 1, 17, 14),
    "6": (6, 8, 16, 30, 17, 17, 14), "7": (31, 1, 2, 4, 8, 8, 8),
    "8": (14, 17, 17, 14, 17, 17, 14), "9": (14, 17, 17, 15, 1, 2, 12),
    " ": (0, 0, 0, 0, 0, 0, 0), ".": (0, 0, 0, 0, 0, 12, 12),
    "-": (0, 0, 0, 31, 0, 0, 0), ",": (0, 0, 0, 0, 12, 4, 8),
    "(": (2, 4, 8, 8, 8, 4, 2), ")": (8, 4, 2, 2, 2, 4, 8),
    "=": (0, 0, 31, 0, 31, 0, 0), ":": (0, 12, 12, 0, 12, 12, 0),
    "/": (1, 1, 2, 4, 8, 16, 16), "+": (0, 4, 4, 31, 4, 4, 0),
}
DEC = {-3: "0.001", -2: "0.01", -1: "0.1", 0: "1", 1: "10", 2: "100"}


class Canvas:
    """8-bit grayscale pixel buffer with lines, boxes and bitmap text."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.px = bytearray([255]) * (w * h)

    def dot(self, x, y, v=0):
        if 0 <= x < self.w and 0 <= y < self.h:
            self.px[y * self.w + x] = v

    def line(self, x0, y0, x1, y1, v=0, thick=1, dash=0):
        steps = int(max(abs(x1 - x0), abs(y1 - y0), 1))
        for t in range(steps + 1):
            if dash and (t // dash) % 2 == 1:
                continue
            x = int(round(x0 + (x1 - x0) * t / steps))
            y = int(round(y0 + (y1 - y0) * t / steps))
            for dx in range(thick):
                for dy in range(thick):
                    self.dot(x + dx, y + dy, v)

    def rect(self, x, y, w, h, v=0):
        for i in range(w):
            for j in range(h):
                self.dot(int(x) + i, int(y) + j, v)

    @staticmethod
    def width(s, scale=1):
        return 6 * scale * len(s)

    def text(self, x, y, s, scale=1, v=0):
        x, y = int(x), int(y)
        for ch in s.upper():
            for r, bits in enumerate(FONT.get(ch, FONT[" "])):
                for c in range(5):
                    if (bits >> (4 - c)) & 1:
                        self.rect(x + c * scale, y + r * scale, scale, scale, v)
            x += 6 * scale

    def save(self, path):
        """Write a minimal valid grayscale PNG."""
        raw = b"".join(b"\x00" + bytes(self.px[y * self.w:(y + 1) * self.w])
                       for y in range(self.h))

        def chunk(tag, data):
            crc = zlib.crc32(tag + data) & 0xFFFFFFFF
            return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

        ihdr = struct.pack(">IIBBBBB", self.w, self.h, 8, 0, 0, 0, 0)
        with open(path, "wb") as f:
            f.write(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
                    + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))


def _panel(cv, box, xs, ys, hlines, title, xlabel, ylabel):
    """One log-x panel with a solid marked series, dashed reference lines and a legend."""
    x0, y0, x1, y1 = box
    lx = [math.log10(x) for x in xs]
    allv = list(ys) + [h["y"] for h in hlines] + [0.0]
    lo, hi = min(allv), max(allv)
    if hi - lo < 1e-12:
        hi = lo + 1.0
    hi += 0.08 * (hi - lo)

    def fx(v):
        return x0 + (v - lx[0]) / (lx[-1] - lx[0]) * (x1 - x0)

    def fy(v):
        return y1 - (v - lo) / (hi - lo) * (y1 - y0)

    for a, b, c, d in ((x0, y0, x1, y0), (x0, y1, x1, y1), (x0, y0, x0, y1), (x1, y0, x1, y1)):
        cv.line(a, b, c, d)
    for e in range(int(math.ceil(lx[0] - 1e-9)), int(math.floor(lx[-1] + 1e-9)) + 1):
        px = int(round(fx(e)))
        cv.line(px, y1, px, y1 + 5)
        lab = DEC.get(e, "1E%d" % e)
        cv.text(px - cv.width(lab) // 2, y1 + 9, lab)
    for j in range(5):
        v = lo + (hi - lo) * j / 4.0
        py = int(round(fy(v)))
        cv.line(x0 - 5, py, x0, py)
        lab = "%.3g" % v
        cv.text(x0 - 8 - cv.width(lab), py - 3, lab)
    for h in hlines:
        py = fy(h["y"])
        cv.line(x0, py, x1, py, v=h["gray"], dash=h["dash"])
    pts = [(fx(a), fy(b)) for a, b in zip(lx, ys)]
    for p, q in zip(pts, pts[1:]):
        cv.line(p[0], p[1], q[0], q[1], thick=2)
    for p in pts:
        cv.rect(p[0] - 2, p[1] - 2, 5, 5)

    cv.text((x0 + x1) // 2 - cv.width(title) // 2, y0 - 35, title)
    cv.text(x0, y0 - 18, ylabel)
    cv.text((x0 + x1) // 2 - cv.width(xlabel) // 2, y1 + 26, xlabel)
    ly = y1 + 50
    cv.line(x0, ly + 3, x0 + 30, ly + 3, thick=2)
    cv.rect(x0 + 13, ly + 1, 5, 5)
    cv.text(x0 + 38, ly, "L2 LATENT STEP")
    for h in hlines:
        ly += 16
        cv.line(x0, ly + 3, x0 + 30, ly + 3, v=h["gray"], dash=h["dash"])
        cv.text(x0 + 38, ly, h["label"])


def draw(path, alphas, flips, incs, sharp, rho):
    """Draw the same two panels as the matplotlib figure and save a PNG."""
    cv = Canvas(900, 600)
    title = "TOY BINARY CLASSIFIER, SYNTHETIC DATA (RHO = %g)" % rho
    cv.text(450 - cv.width(title, 2) // 2, 8, title, scale=2)
    styles = [(4, 80), (9, 60), (2, 110)]  # (dash length, gray level) for k = 1, 2, 3
    hl = [{"y": sharp[k], "dash": styles[(k - 1) % 3][0], "gray": styles[(k - 1) % 3][1],
           "label": "EXACT WORST %d-BIT" % k} for k in range(1, len(sharp))]
    xl = "LATENT WEIGHT SCALE ALPHA (LOG)"
    _panel(cv, (70, 75, 430, 440), alphas, flips, [], "(A) HAMMING DISTANCE REACHED",
           xl, "BITS FLIPPED BY THE L2 STEP (MEAN)")
    _panel(cv, (530, 75, 880, 440), alphas, incs, hl, "(B) LOSS INCREASE FOUND",
           xl, "LOSS INCREASE (MEAN)")
    cv.save(path)
