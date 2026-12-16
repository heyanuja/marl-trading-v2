"""Render the research brief from frozen results and the first shock path (ReportLab 4.4)."""

import argparse
from pathlib import Path
from types import SimpleNamespace

import reportlab
from reportlab.lib.colors import HexColor
from reportlab.lib.utils import simpleSplit
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from .visualize import frozen_study, replay_inputs

W, H = 612, 792
L, R = 46, W - 46
INK, BODY, QUIET, LINE = "#132031", "#2F4051", "#52677B", "#D7E0E4"
DARK, LIME, MINT, WHITE = "#10191F", "#BEF668", "#8DE6CB", "#FFFFFF"
TEAL, VIOLET, RUST, TINT = "#006F5F", "#6551BA", "#B14432", "#EDF5F2"
BOLD, TEXT, MONO = "VeraBold", "Vera", "Courier-Bold"


def signed(x, digits=2):
    scaled = 100 * x
    return f"{scaled:+.{digits}f}" if abs(scaled) >= 0.5 * 10**-digits else f"{0:.{digits}f}"


def interval(ci):
    return f"[{signed(ci[0])}, {signed(ci[1])}]"


class Paper:
    def __init__(self, output):
        fonts = Path(reportlab.__file__).parent / "fonts"
        for name, file in [(TEXT, "Vera.ttf"), (BOLD, "VeraBd.ttf")]:
            pdfmetrics.registerFont(TTFont(name, str(fonts / file)))
        self.c = Canvas(str(output), pagesize=(W, H), pageCompression=1)
        self.c.setAuthor("MARL Trading")
        self.c.setCreator("MARL Trading research report generator")
        self.c.setTitle("When orders wait | MARL Trading v2.1")
        self.c.setSubject("Execution delay and transfer in a seven-agent market")
        self.study = frozen_study()
        self.data = replay_inputs(SimpleNamespace(**self.study["training"]), self.study, 12)
        self.stress = self.study["sensitivity"]["delayed"]
        self.synthetic = self.study["synthetic"]["delayed"]
        self.history = self.study["historical"]["delayed"]

    def box(self, x, y, w, h, color, radius=0):
        self.c.setFillColor(HexColor(color))
        self.c.roundRect(x, H - y - h, w, h, radius, stroke=0, fill=1)

    def line(self, x1, y1, x2, y2, color=LINE, weight=0.65, dash=None):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(weight)
        self.c.setDash(dash or [])
        self.c.line(x1, H - y1, x2, H - y2)
        self.c.setDash([])

    def text(self, x, y, value, size=10, font=TEXT, color=INK, align="left"):
        width = pdfmetrics.stringWidth(str(value), font, size)
        x -= width * {"left": 0, "center": 0.5, "right": 1}[align]
        if x < -1 or x + width > W + 1:
            raise ValueError(f"Text outside page: {value}")
        self.c.setFillColor(HexColor(color))
        self.c.setFont(font, size)
        self.c.drawString(x, H - y, str(value))
        return width

    def para(self, x, y, w, value, size=10.1, lead=15.3, color=BODY, limit=None):
        for row in simpleSplit(value, TEXT, size, w):
            if limit is not None and y > limit:
                raise ValueError(f"Paragraph exceeds {limit} at {y}: {row}")
            self.text(x, y, row, size, TEXT, color)
            y += lead
        return y

    def logo(self, x, y, color):
        points = [
            (0, 16),
            (8, 0),
            (13, 0),
            (15, 9),
            (22, 0),
            (27, 0),
            (24, 16),
            (19, 16),
            (20.5, 8),
            (14, 16),
            (11, 16),
            (9, 8),
            (5, 16),
        ]
        p = self.c.beginPath()
        for i, (a, b) in enumerate(points):
            (p.lineTo if i else p.moveTo)(x + a, H - y - b)
        p.close()
        self.c.setFillColor(HexColor(color))
        self.c.drawPath(p, stroke=0, fill=1)

    def page(self, n, label, title, subtitle):
        self.c.bookmarkPage(f"page-{n}")
        self.c.addOutlineEntry(title, f"page-{n}")
        self.logo(L, 30, TEAL)
        self.text(L + 34, 43, "MARL Trading", 10, BOLD)
        self.text(R, 43, f"V2.1    /    {label.upper()}", 9.2, MONO, TEAL, "right")
        self.line(L, 58, R, 58)
        self.text(L, 104, title, 24.2, BOLD)
        self.para(L, 132, R - L, subtitle, 11, 16.4, QUIET, 166)
        self.footer(n)

    def footer(self, n):
        self.line(L, 738, R, 738)
        self.text(L, 759, "MARL TRADING     /     RESEARCH BRIEF", 8.5, MONO, QUIET)
        self.text(R, 759, f"{n:02d}    /    07", 8.5, MONO, QUIET, "right")

    def heading(self, y, value):
        self.text(L, y, value, 13.2, BOLD)

    def note(self, y, label, value, h=77):
        self.box(L, y, R - L, h, TINT, 6)
        self.box(L, y, 3, h, TEAL)
        self.text(L + 15, y + 21, label, 10, BOLD, TEAL)
        self.para(L + 15, y + 39, R - L - 30, value, 9.5, 14.2, BODY, y + h - 9)

    def cover(self):
        self.c.bookmarkPage("page-1")
        self.c.addOutlineEntry("When orders wait", "page-1")
        self.box(0, 0, W, 446, DARK)
        self.logo(L, 33, LIME)
        self.text(L + 35, 46, "MARL Trading", 11, BOLD, WHITE)
        self.text(R, 46, "V2.1    /    EXPERIMENTAL RESULTS", 9.1, MONO, MINT, "right")
        self.line(L, 66, R, 66, "#344349")
        self.text(L, 131, "When orders wait", 42, BOLD, WHITE)
        self.text(L, 164, "How execution delay changes a seven-agent market", 15, TEXT, "#D1DEDE")
        shock = self.data["tapes"]["shock"][0]["prices"]
        events = self.data["events"]
        t = events["steps"][0]

        def x(k):
            return L + 32 + 373 * k / 96

        def y(v):
            return 385 - (v - 75) * 4.55

        for v in (80, 90, 100, 110):
            self.line(x(0), y(v), x(96), y(v), "#3B474C", 0.55, [2.5, 3])
            self.text(L + 20, y(v) + 3, str(v), 8.7, MONO, "#A8BBC3", "right")
        self.line(x(t), 203, x(t), 386, "#7F959B", 0.9, [3, 3])
        self.text(x(t) + 6, 209, f"STEP {t}", 8.2, MONO, "#C5D2DE")
        for label, prices, col in [
            ("Down", shock, "#FF9D86"),
            ("No jump", events["neutral"][0], "#C1B3FF"),
            ("Up", events["rally"][0], LIME),
        ]:
            index = [sum(row) / len(row) for row in prices]
            self.c.setLineWidth(1.65)
            self.c.setStrokeColor(HexColor(col))
            path = self.c.beginPath()
            path.moveTo(x(t - 1), H - y(index[t - 1]))
            for j in range(t, len(prices)):
                path.lineTo(x(j), H - y(index[j]))
            self.c.drawPath(path, fill=0, stroke=1)
            self.text(x(96) + 9, y(index[-1]) + 3, label, 8.7, BOLD, col)
            self.text(R, y(index[-1]) + 3, f"{index[-1]:.1f}", 9.5, MONO, col, "right")
        for k in range(1, t):
            self.line(x(k - 1), y(sum(shock[k - 1]) / 3), x(k), y(sum(shock[k]) / 3), "#E7EFEF", 1.65)
        self.text(
            L,
            416,
            "Three versions of one simulated shock. Equal-weight price index, path 01, start = 100.",
            9.1,
            TEXT,
            "#C0D1D5",
        )
        self.text(L, 483, "THE MAIN RESULT     /     ONE-STEP DELAY", 9.2, MONO, TEAL)
        self.text(L, 519, "The timing advantage faded on historical data.", 18, BOLD)
        self.para(
            L,
            546,
            R - L,
            "Regime PPO beat the original Growth PPO agent in simulated markets. Its advantage over a fixed rule disappeared when crashes and rallies were equally likely. Buy-and-hold ranked first on historical industry returns.",
            10.8,
            16.2,
            BODY,
            590,
        )
        for j, (data, label) in enumerate(
            [(self.synthetic, "Synthetic paths"), (self.history, "Historical windows")]
        ):
            x0 = L + j * 271
            self.text(x0, 633, signed(data["vs_seat"][0]) + " pp", 25, BOLD, TEAL if not j else INK)
            self.text(x0, 654, label, 11, BOLD)
            self.text(x0, 672, "95% interval  " + interval(data["vs_seat_ci"][0]), 9.4, MONO, QUIET)
        self.para(
            L,
            704,
            R - L,
            "Regime PPO minus Growth PPO in percentage points of net return over 96 steps. Five training seeds, 5,120 synthetic paths and 173 historical windows. All fills are simulated.",
            9.2,
            13.4,
            QUIET,
            727,
        )
        self.footer(1)
        self.c.showPage()

    def market(self):
        self.page(
            2,
            "Market design",
            "A decision has a time and a price",
            "Seven traders send orders at the same quote. Their orders affect execution costs and fills. The next market move comes from an independent price generator.",
        )
        self.heading(192, "Which move does an order earn?")
        self.para(
            L,
            214,
            R - L,
            "A trader decides at time t using past returns, quoted depth and its own account. Immediate fills affect the next move. Delayed orders enter the next auction, so the same signal must predict one step further ahead.",
            10.2,
            15,
            BODY,
            252,
        )
        self.box(L, 267, R - L, 115, "#F1F4F7", 6)
        stages = [("Quote t", "Decide"), ("Quote t + 1", "Next auction"), ("Quote t + 2", "Next close")]
        points = [225, 365, 505]
        for x0, (name, caption) in zip(points, stages, strict=True):
            self.text(x0, 288, name, 9, BOLD, INK, "center")
            self.text(x0, 301, caption, 8.4, TEXT, QUIET, "center")
            self.line(x0, 310, x0, 365, "#C7D1DA", 0.8, [2, 2])
        for j, (name, color) in enumerate([("Immediate", VIOLET), ("One-step delay", TEAL)]):
            y0 = 323 + j * 30
            self.text(L + 14, y0 + 4, name, 9.4, BOLD, color)
            self.line(points[0], y0, points[-1], y0, "#C6D0DA", 1)
            self.line(points[j], y0, points[j + 1], y0, color, 2)
            self.c.setFillColor(HexColor(color))
            self.c.circle(points[j], H - y0, 3.7, fill=1, stroke=0)
            for dy in [-4, 4]:
                self.line(points[j + 1] - 6, y0 + dy, points[j + 1], y0, color, 1.5)
            self.text(points[j] + 70, y0 - 6, "Earn this move", 8.6, BOLD, color, "center")

        self.heading(420, "How the auction clears")
        self.para(
            L,
            443,
            R - L,
            "In this example, three traders place orders and four hold. Two buyers request $2,250 in total. A seller offers $750. That amount crosses at the midpoint. The outside market supplies just $300 more. Buyers split every fill in proportion to their requests.",
            10.2,
            15,
            BODY,
            479,
        )
        data = [
            ("Buyer A", "$1,500", "$500", "$200", "$700", "$0.42"),
            ("Buyer B", "$750", "$250", "$100", "$350", "$0.21"),
            ("Seller", "$750", "$750", "$0", "$750", "$0.15"),
        ]
        self.table(
            499,
            ("Account", "Requested", "Matched", "External", "Filled", "Cost"),
            data,
            (L + 8, 213, 309, 401, 481, R - 9),
            row=25,
        )
        self.para(
            L,
            618,
            R - L,
            "All fills pay 2 basis points. External trades add a 2 basis point half-spread and up to 12 basis points of temporary impact. This example uses a thin book at full utilization. One basis point is 0.01%.",
            9.2,
            13.5,
            QUIET,
            648,
        )
        self.note(
            659,
            "Why this matters",
            "Matching allows both sides to trade without consuming outside depth. In the delayed synthetic mix, enabling it raised Regime PPO's mean return by 0.54 points, including later changes in orders.",
            67,
        )
        self.c.showPage()

    def table(self, y, header, rows, pos, row=24, highlight=None):
        self.box(L, y, R - L, row, "#E9EEF1", 3)
        for i, title in enumerate(header):
            self.text(pos[i], y + row * 0.65, title, 8.8, BOLD, QUIET, "left" if not i else "right")
        for j, values in enumerate(rows):
            top = y + (j + 1) * row
            if j == highlight:
                self.box(L, top, R - L, row, TINT)
            for i, value in enumerate(values):
                font = MONO if i else BOLD if j == highlight else TEXT
                self.text(
                    pos[i],
                    top + row * 0.65,
                    value,
                    9.8 if i else 9.5,
                    font,
                    TEAL if j == highlight else INK,
                    "right" if i else "left",
                )
            self.line(L, top + row, R, top + row)

    def delay(self):
        self.page(
            3,
            "Primary comparison",
            "The largest gap came in reversals",
            "A reversal signal can point the wrong way by the time a delayed order fills. Regime PPO adjusts the forecast for the wait. Growth PPO was trained with immediate execution.",
        )
        self.heading(192, "Regime PPO minus Growth PPO")
        self.text(
            L,
            211,
            "Mean difference in net return, percentage points. Bars show paired 95% intervals.",
            9.3,
            TEXT,
            QUIET,
        )
        sets = [*self.study["scenarios"].values(), self.study["synthetic"], self.study["historical"]]
        labels = [
            "Regime shifts",
            "Trending",
            "Reversals",
            "Flash crash",
            "Pure noise",
            "Equal mix",
            "Historical",
        ]

        def x(v):
            return 206 + v * 27.5

        self.text(480, 240, "Immediate", 8.6, BOLD, VIOLET, "right")
        self.text(R, 240, "Delayed", 8.6, BOLD, TEAL, "right")
        self.line(L, 247, R, 247)
        for k in [-1, 0, 2, 4, 6]:
            self.line(x(k), 248, x(k), 490, "#8799AB" if not k else LINE, 0.85 if not k else 0.55)
            self.text(x(k), 240, k, 9, MONO, QUIET, "center")
        for j, (name, group) in enumerate(zip(labels, sets, strict=True)):
            y = 265 + j * 34.5
            self.text(L, y + 3, name, 9.8, BOLD if j >= 5 else TEXT)
            for i, (key, color) in enumerate([("immediate", VIOLET), ("delayed", TEAL)]):
                value = group[key]["vs_seat"][0]
                lo, hi = group[key]["vs_seat_ci"][0]
                cy = y + (-5 if not i else 5)
                self.line(x(100 * lo), cy, x(100 * hi), cy, color, 1.6)
                for m in [lo, hi]:
                    self.line(x(100 * m), cy - 3, x(100 * m), cy + 3, color, 1)
                self.c.setFillColor(HexColor(color))
                self.c.circle(x(100 * value), H - cy, 2.8, fill=1, stroke=0)
                self.text(480 if not i else R, y + 3, signed(value), 10.4, MONO, color, "right")
            if j == 4:
                self.line(L, y + 17, R, y + 17)
        self.line(L, 490, R, 490)
        self.para(
            L,
            510,
            R - L,
            "Each synthetic row has 1,024 paths, with equal weights in the mix. Historical results use 173 windows. The comparison holds prices, observed liquidity and order timing fixed across traders.",
            9.3,
            13.5,
            QUIET,
            543,
        )
        self.heading(565, "How repeatable was the lead?")
        self.para(
            L,
            586,
            R - L,
            "On delayed synthetic paths the new policy led for all five training seeds, by 1.61 to 2.23 points. Its mean maximum drawdown was 2.68%, against 5.18% for Growth PPO. Immediate execution gave a smaller lead, with one seed favoring the older model.",
            10.2,
            15.1,
            BODY,
            636,
        )
        self.note(
            650,
            "A useful limit to the headline",
            "Growth PPO still won in persistent trends. In pure noise, both active policies lost money after costs on average. Even a large relative gain in a particular scenario can accompany a loss.",
            74,
        )
        self.c.showPage()

    def robust(self):
        self.page(
            4,
            "Exploratory checks",
            "What did learning add?",
            "Separate the forecast from the learned change to the order. Replace only the seventh trader and rerun the same auctions. Other agents can react to their new fills.",
        )
        self.heading(190, "What if the agent did less?")
        self.para(
            L,
            212,
            R - L,
            "The fixed rule keeps the forecast and threshold. The horizon rule adjusts a simpler rolling signal for the wait. Timing hidden gives the trained policy immediate-fill inputs while its orders still wait. The gap compares Regime PPO with each alternative.",
            10.1,
            15,
            BODY,
            256,
        )
        row = self.stress["mix"]["crash"]
        seats = [
            ("regime", "Regime PPO"),
            ("fixed", "Fixed filter"),
            ("adaptive_horizon", "Horizon rule"),
            ("blind", "Timing hidden"),
            ("growth", "Growth PPO"),
        ]
        data = []
        for key, label in seats:
            diff = row.get("vs_" + key)
            data.append(
                (
                    label,
                    signed(row[key]["mean"]) + "%",
                    signed(diff["mean"]) + " pp" if diff else "-",
                    interval(diff["ci"]) if diff else "-",
                )
            )
        self.table(
            268,
            ("Seventh seat or reference", "Net return", "Gap", "95% interval (pp)"),
            data,
            (L + 9, 316, 413, R - 9),
            row=22,
            highlight=0,
        )
        self.para(
            L,
            420,
            R - L,
            "Growth PPO is the original comparator in seat one. All rows use delayed execution and the standard synthetic mix. Hiding timing cost 2.04 points, including the change in forecast horizon.",
            9.3,
            13.5,
            QUIET,
            448,
        )
        self.heading(475, "Change the sign of the surprise")
        self.para(
            L,
            495,
            R - L,
            "The neural correction helped most when the shock was a sell-off. The bars show Regime PPO minus the fixed filter over the full mix. Only the shock assumption changes.",
            10.1,
            15,
            BODY,
            526,
        )
        cases = [
            ("crash", "Down only"),
            ("symmetric", "Both signs equally"),
            ("rally", "Up only"),
            ("neutral", "No price jump"),
            ("no_event_paths", "Remove shock paths"),
        ]
        origin = 401
        self.line(origin, 530, origin, 637, "#81919D", 0.8)
        for i, (k, label) in enumerate(cases):
            gap = 100 * self.stress["mix"][k]["vs_fixed"]["mean"]
            y = 541 + 21 * i
            color = TEAL if gap > 0 else RUST
            self.text(L, y + 3, label, 9.5)
            self.box(min(origin, origin + gap * 115), y - 5, abs(gap * 115), 10, color, 1.5)
            self.text(R, y + 3, f"{gap:+.2f} pp", 10, MONO, color, "right")
        self.note(
            650,
            "The comparison depends on the mix",
            "The standard mix puts 20% weight on crashes. With equal chances of an up or down jump in that slice, the fixed filter led by 0.58 points. The two jump paths share identical pre-event positions.",
            74,
        )
        self.c.showPage()

    def retraining(self):
        self.page(
            5,
            "Matched retraining",
            "Give the alternatives time to learn",
            "Would a simpler policy catch up if it trained from scratch? Each rival started with the same weights and saw the same markets as Regime PPO for 240 updates.",
        )
        data = self.study["retraining"]
        mix = data["delayed"]["balanced"]
        labels = {
            "regime": "Regime PPO",
            "blind": "Timing hidden",
            "rolling": "Rolling forecast",
            "no_baseline": "No inventory baseline",
            "fixed": "Fixed filter",
            "growth": "Growth PPO",
        }
        self.heading(190, "One-step delay, equal chances of a crash or rally")
        self.para(
            L,
            211,
            R - L,
            "The follow-up uses 5,120 fresh synthetic paths and five training seeds. Gaps show Regime PPO minus the alternative in percentage points. The last two rows are the original references.",
            10,
            15,
            BODY,
            242,
        )
        rows = []
        for k, label in labels.items():
            row = mix[k]
            rows.append(
                (
                    label,
                    signed(row["return"]) + "%",
                    f"{row['drawdown']:.2%}",
                    signed(row["gap"]) if k != "regime" else "-",
                    interval(row["gap_ci"]) if k != "regime" else "-",
                )
            )
        self.table(
            249,
            ("Policy", "Return", "Drawdown", "Gap", "95% interval (pp)"),
            rows,
            (L + 8, 261, 349, 412, R - 8),
            row=21,
            highlight=0,
        )
        self.para(
            L,
            416,
            R - L,
            "Timing hidden always uses the one-step forecast. Rolling forecast uses a lag-adjusted persistence estimate and a constant uncertainty threshold. No inventory baseline removes the training adjustment for gains on existing holdings.",
            9.4,
            13.6,
            QUIET,
            456,
        )
        self.heading(486, "Did the result depend on the training seed?")
        self.text(
            L,
            507,
            "Return gap for each fit in percentage points. Positive cells favor Regime PPO.",
            9.5,
            TEXT,
            QUIET,
        )
        self.box(L, 521, R - L, 22, "#E9EEF1", 3)
        self.text(L + 8, 535, "Training change", 8.8, BOLD, QUIET)
        for j, seed in enumerate(data["seeds"]):
            self.text(280 + j * 63, 535, f"Seed {seed}", 8.8, BOLD, QUIET, "center")
        for i, key in enumerate(("blind", "rolling", "no_baseline")):
            y = 543 + 28 * i
            self.text(L + 8, y + 17, labels[key], 9.4)
            for j, gap in enumerate(mix[key]["seed_gaps"]):
                x = 280 + j * 63
                self.box(x - 30, y + 2, 60, 24, TINT if gap > 0 else "#FBEEEA", 2)
                self.text(x, y + 17, signed(gap), 10, MONO, TEAL if gap > 0 else RUST, "center")
            self.line(L, y + 28, R, y + 28)
        self.note(
            650,
            "The fixed filter still earned more",
            "Regime PPO beat the timing-hidden rival on all five seeds. The fixed filter earned 0.61 points more than Regime PPO and took a 7.14% mean maximum drawdown, against 2.63% for Regime PPO.",
            74,
        )
        self.c.showPage()

    def transfer(self):
        self.page(
            6,
            "Historical transfer",
            "A different market, a different winner",
            "We replayed historical industry returns with a one-step delay. Quotes, depth, spreads and fills are simulated. Asset count and price dynamics both change in this test.",
        )
        self.heading(191, "Five U.S. industries, 1960 to 2025")
        self.text(
            L,
            211,
            "Mean net return, maximum drawdown, cash weight and trading costs per 96-session window.",
            9.3,
            TEXT,
            QUIET,
        )
        data = []
        for i in sorted(range(7), key=lambda j: -self.history["return"][j]):
            data.append(
                (
                    self.study["seats"][i],
                    signed(self.history["return"][i]) + "%",
                    f"{self.history['drawdown'][i]:.2%}",
                    f"{self.history['cash'][i]:.1%}",
                    f"{self.history['cost'][i]:.2%}",
                )
            )
        self.table(
            225,
            ("Trader", "Return", "Drawdown", "Cash", "Costs"),
            data,
            (L + 9, 267, 384, 472, R - 9),
            row=22,
            highlight=5,
        )
        self.para(
            L,
            422,
            R - L,
            "The cash-heavy challenger took smaller losses from peak to trough than buy-and-hold. Their return difference was -3.45 percentage points, with a paired 95% interval of [-4.40, -2.53].",
            9.6,
            14,
            QUIET,
            453,
        )
        self.heading(479, "Why did Regime PPO trail buy-and-hold?")
        parts = self.study["attribution"]["historical"]["delayed"]["hold"]
        self.para(
            L,
            499,
            R - L,
            "Decompose the net gap using each post-auction position, valued before the next return. The four contributions below sum to the observed difference on every path.",
            10,
            14.8,
            BODY,
            528,
        )
        rows = [
            ("Average exposure", "Fewer dollars invested in a rising market"),
            ("Exposure timing", "Variation around that average exposure"),
            ("Asset selection", "Which assets the policy held"),
            ("Trading costs", "Fees, spread and temporary impact"),
        ]
        for i, (name, description) in enumerate(rows):
            y = 551 + 23 * i
            value = parts["mean"][i]
            self.line(L, y - 14, R, y - 14)
            self.text(L, y, name, 9.3, BOLD)
            self.text(L + 121, y, description, 9.2, TEXT, QUIET)
            self.text(R, y, signed(value, 3) + " pp", 10, MONO, TEAL if value > 0 else RUST, "right")
        self.note(
            651,
            "How to read this result",
            "The breakdown uses average exposure measured after the run. It explains the accounting without establishing causality. Zero interest on cash and the simulator's assumed trading costs both affect the comparison.",
            77,
        )
        self.c.showPage()

    def method(self):
        self.page(
            7,
            "Reproduction",
            "How to check the result",
            "The repository includes frozen model weights, the development sweep, an executable notebook and the evaluation design recorded before the held-out tests.",
        )
        self.heading(185, "Model and market")
        self.para(
            L,
            205,
            R - L,
            "Regime PPO tracks reversal, weak signal and trend probabilities using a three-state Markov filter. The policy uses proximal policy optimization to adjust the filtered order. A cost-dependent threshold suppresses small commands. A centralized critic can observe peer summaries during training. The deployed actor sees only public information and its own account.",
            9.9,
            14.7,
            BODY,
            267,
        )
        self.para(
            L,
            294,
            R - L,
            "Every account starts with $10,000 split equally among cash and assets. Each order is limited to 15% of account value per asset. The auction disallows shorting and borrowing. Prices are external, so this experiment measures competition for fills and temporary impact. It cannot explain permanent price formation.",
            9.9,
            14.7,
            BODY,
            344,
        )
        self.heading(375, "Selection and uncertainty")
        self.para(
            L,
            395,
            R - L,
            "Eight exploratory designs at two training lengths were scored on development seed 7. The criterion was mean return minus 0.2 times mean maximum drawdown. The selected design trained for 240 updates on each of five seeds, including seed 7. Opponents were frozen.",
            9.9,
            14.7,
            BODY,
            442,
        )
        self.para(
            L,
            460,
            R - L,
            "We averaged paired seed results within each path before 2,000 bootstrap draws. Synthetic draws were stratified by scenario. The 173 nonoverlapping historical windows were resampled in circular blocks of four. Intervals condition on the five fitted populations. All follow-ups are exploratory. Retrained rivals inherited the selected settings.",
            9.9,
            14.7,
            BODY,
            525,
        )
        self.box(L, 536, R - L, 70, DARK, 5)
        self.text(L + 13, 554, "RUN FROM THE PROJECT ROOT", 8.3, MONO, MINT)
        self.text(L + 13, 573, "python challenger.py --history runs/industries.zip", 9.7, MONO, WHITE)
        self.text(L + 13, 591, "python -m pytest -q", 9.7, MONO, WHITE)
        self.para(
            L,
            624,
            R - L,
            "Use the five-industry daily CSV zip from the source below. The repository includes only aggregate historical results. The README gives the data fingerprint and complete commands.",
            9.2,
            13.4,
            QUIET,
            647,
        )
        self.text(L, 665, "Sources and related work", 10.4, BOLD)
        items = [
            (
                "Kenneth R. French Data Library, 5 Industry Portfolios, daily returns (October 2026 vintage)",
                self.study["provenance"]["source"],
            ),
            (
                "Schulman et al. (2017), Proximal Policy Optimization Algorithms",
                "https://arxiv.org/abs/1707.06347",
            ),
            (
                "Agarwal et al. (2021), Deep Reinforcement Learning at the Edge of the Statistical Precipice",
                "https://arxiv.org/abs/2108.13264",
            ),
        ]
        for i, (name, url) in enumerate(items):
            y = 684 + 15 * i
            width = self.text(L, y, name, 9.1, TEXT, TEAL)
            self.c.linkURL(url, (L, H - y - 2, L + width, H - y + 10), relative=0, thickness=0)
        self.c.showPage()

    def save(self):
        for section in (
            self.cover,
            self.market,
            self.delay,
            self.robust,
            self.retraining,
            self.transfer,
            self.method,
        ):
            section()
        self.c.save()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new file for the brief")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    Paper(args.output).save()
