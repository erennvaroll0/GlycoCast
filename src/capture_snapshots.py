"""
capture_snapshots.py
====================

Generates the visual material for the project report that is not produced by
``main.py``:

1. Live screenshots of the Streamlit end-user application (``app.py``). The app is
   started temporarily in headless mode, captured with Playwright (driving the
   locally installed Microsoft Edge) at a 1440 x 900 viewport with a 2x device
   scale factor, and terminated afterwards.

       ui1_forecast_calculator.png       Tab 1 - Glucose Forecast Calculator
       ui2_patient_monitoring_demo.png   Tab 2 - 24-Hour Patient Monitoring Demo

2. Dark-theme IDE and terminal snapshots rendered with Pygments and Pillow
   (Consolas, line numbers, window chrome):

       snap1_dataset_schema.png              Directory tree + raw CSV head
       snap2_feature_engineering_code.png    Harmonization + sliding-window code
       snap3_experiments_code.png            Residual-target training routine
       snap4_terminal_results.png            Execution log + benchmark summary

All images are saved as PNG with 300 DPI metadata in ``outputs/figures/``.

Usage (from the project root)::

    python src/capture_snapshots.py
"""

from __future__ import annotations

import ast
import io
import logging
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw, ImageFont
from pygments import highlight
from pygments.formatters import ImageFormatter
from pygments.lexers import PythonLexer

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FIGURE_DIR = PROJECT_ROOT / "outputs" / "figures"
TABLE_DIR = PROJECT_ROOT / "outputs" / "tables"
DPI = (350, 350)
PORT = 8599
LOGGER = logging.getLogger("glycocast.snapshots")

# Dark IDE palette
BG = (30, 31, 34)
CHROME = (43, 45, 48)
FG = (220, 223, 228)
DIM = (128, 133, 141)
GREEN = (106, 171, 115)
CYAN = (86, 182, 194)
YELLOW = (229, 192, 123)
BLUE = (97, 175, 239)
MAGENTA = (198, 120, 221)
FONT_PATH = Path("C:/Windows/Fonts/consola.ttf")
FONT_BOLD_PATH = Path("C:/Windows/Fonts/consolab.ttf")
FONT_PT = 11.5                               # monospace size when printed at the stored DPI
FONT_SIZE = round(FONT_PT * DPI[0] / 72)     # = 56 px at 350 DPI
SCALE = FONT_SIZE / 26                       # chrome geometry was designed for a 26 px font
LINE_HEIGHT = round(FONT_SIZE * 1.38)


# ---------------------------------------------------------------------------
# 1. Streamlit UI screenshots
# ---------------------------------------------------------------------------
def _wait_for_health(timeout_s: float = 120.0) -> None:
    deadline = time.time() + timeout_s
    url = f"http://localhost:{PORT}/_stcore/health"
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            time.sleep(1.0)
    raise TimeoutError("The Streamlit server did not become healthy in time.")


def _save_png(raw: bytes, path: Path) -> None:
    Image.open(io.BytesIO(raw)).save(path, dpi=DPI)
    LOGGER.info("Saved UI screenshot: %s", path.name)


def capture_ui() -> None:
    from playwright.sync_api import sync_playwright

    cmd = [sys.executable, "-m", "streamlit", "run", "app.py", "--server.headless", "true",
           "--server.port", str(PORT), "--browser.gatherUsageStats", "false"]
    LOGGER.info("Starting the Streamlit application on port %d.", PORT)
    server = subprocess.Popen(cmd, cwd=PROJECT_ROOT, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        _wait_for_health()
        with sync_playwright() as pw:
            browser = pw.chromium.launch(channel="msedge", headless=True)
            page = browser.new_page(viewport={"width": 1440, "height": 900}, device_scale_factor=2)
            page.goto(f"http://localhost:{PORT}", wait_until="networkidle")
            # First load trains the production models (cached afterwards).
            page.get_by_text("In 30 minutes").wait_for(timeout=300_000)
            page.locator(".js-plotly-plot").first.wait_for(timeout=60_000)
            time.sleep(2.5)
            _save_png(page.screenshot(), FIGURE_DIR / "ui1_forecast_calculator.png")

            page.get_by_role("tab", name="24-Hour Patient Monitoring Demo").click()
            page.get_by_text("Average Forecast Error").wait_for(timeout=60_000)
            time.sleep(3.0)
            # Scroll the main pane so that the full chart (including its time axis) is in view.
            page.evaluate("document.querySelector('[data-testid=\"stMain\"]').scrollBy(0, 190)")
            time.sleep(1.0)
            _save_png(page.screenshot(), FIGURE_DIR / "ui2_patient_monitoring_demo.png")
            browser.close()
    finally:
        server.terminate()
        try:
            server.wait(timeout=15)
        except subprocess.TimeoutExpired:
            server.kill()
        LOGGER.info("Streamlit server terminated.")


# ---------------------------------------------------------------------------
# 2. Dark-theme code and terminal snapshots
# ---------------------------------------------------------------------------
def _font(bold: bool = False, size: int = FONT_SIZE) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONT_BOLD_PATH if bold else FONT_PATH), size)


def _window(content: Image.Image, title: str) -> Image.Image:
    """Wrap a rendered panel in IDE-style window chrome with a title bar."""
    s = SCALE
    bar, pad, margin = round(58 * s), round(26 * s), round(20 * s)
    width, height = content.width + 2 * pad, content.height + bar + pad
    canvas = Image.new("RGB", (width + 2 * margin, height + 2 * margin), (255, 255, 255))
    frame = Image.new("RGB", (width, height), BG)
    draw = ImageDraw.Draw(frame)
    draw.rectangle([0, 0, width, bar], fill=CHROME)
    for i, color in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        x0 = round((24 + i * 34) * s)
        draw.ellipse([x0, round(19 * s), x0 + round(20 * s), round(39 * s)], fill=color)
    draw.text((width // 2, bar // 2), title, font=_font(size=round(24 * s)), fill=DIM, anchor="mm")
    frame.paste(content, (pad, bar + round(12 * s)))
    mask = Image.new("L", frame.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, width - 1, height - 1], radius=round(18 * s), fill=255)
    canvas.paste(frame, (margin, margin), mask)
    return canvas


def _render_lines(lines: list[list[tuple[str, tuple[int, int, int]]]]) -> Image.Image:
    """Render coloured text segments line by line (terminal style)."""
    font = _font()
    char_w = font.getlength("M")
    width = int(max(sum(len(t) for t, _ in line) for line in lines) * char_w) + 20
    image = Image.new("RGB", (width, len(lines) * LINE_HEIGHT + 10), BG)
    draw = ImageDraw.Draw(image)
    for row, line in enumerate(lines):
        y = row * LINE_HEIGHT + 4
        x = 0.0
        for text, color in line:
            draw.text((x, y), text, font=font, fill=color)
            x += font.getlength(text)
    return image


def _function_source(path: Path, name: str) -> list[str]:
    """Source lines of a top-level function without its docstring."""
    text = path.read_text(encoding="utf-8")
    lines = text.splitlines()
    for node in ast.parse(text).body:
        if isinstance(node, ast.FunctionDef) and node.name == name:
            body = lines[node.lineno - 1 : node.end_lineno]
            if ast.get_docstring(node) is not None:
                first = node.body[0]
                start, end = first.lineno - node.lineno, first.end_lineno - node.lineno
                body = body[:start] + body[end + 1 :]
            return body
    raise ValueError(f"Function {name} not found in {path.name}")


def _code_image(snippets: list[tuple[str, list[str]]], title: str) -> Image.Image:
    code: list[str] = []
    for header, body in snippets:
        code.append(f"# --- {header} " + "-" * max(0, 72 - len(header)))
        code.extend(body)
        code.append("")
    formatter = ImageFormatter(
        style="github-dark", font_name="Consolas", font_size=FONT_SIZE, line_numbers=True,
        line_number_bg="#1e1f22", line_number_fg="#6e7681", line_number_separator=False,
        line_pad=round(8 * SCALE), image_pad=round(14 * SCALE), line_number_pad=round(14 * SCALE),
    )
    png = highlight("\n".join(code).rstrip() + "\n", PythonLexer(), formatter)
    return _window(Image.open(io.BytesIO(png)).convert("RGB"), title)


def snapshot_dataset_schema() -> None:
    csv_files = sorted((PROJECT_ROOT / "data" / "Preprocessed").glob("*.csv"))
    tree = [
        ("", "GlycoCast/", BLUE),
        ("├── ", "app.py", YELLOW),
        ("├── ", "requirements.txt", FG),
        ("├── ", "README.md", FG),
        ("├── ", "data/", BLUE),
        ("│   └── ", f"Preprocessed/            ({len(csv_files)} patient files, ';'-delimited)", BLUE),
        *[("│       ├── ", p.name, FG) for p in csv_files[:3]],
        ("│       ├── ", "...", DIM),
        ("│       └── ", csv_files[-1].name, FG),
        ("├── ", "src/", BLUE),
        *[("│   ├── ", name, YELLOW) for name in ("data_loader.py", "feature_engineering.py", "experiments.py",
                                                 "visualize.py", "capture_snapshots.py", "build_report.py")],
        ("│   └── ", "main.py", YELLOW),
        ("└── ", "outputs/", BLUE),
        ("    ├── ", "figures/      (fig1-fig7, ui1-ui2, snap1-snap4)", BLUE),
        ("    └── ", "tables/       (10 CSV result tables)", BLUE),
    ]
    prompt = ("PS ~\\GlycoCast> ", GREEN)
    lines: list[list[tuple[str, tuple]]] = [[prompt, ("tree /F   # abridged", FG)]]
    lines += [[(branch, DIM), (name, color)] for branch, name, color in tree]
    lines += [[("", FG)], [prompt, ("Get-Content data\\Preprocessed\\HUPA0001P.csv -TotalCount 12", FG)]]
    with open(csv_files[0], encoding="utf-8") as handle:
        head = [next(handle).rstrip("\n") for _ in range(12)]
    lines.append([(head[0], CYAN)])
    for row in head[1:]:
        fields = row.split(";")
        segs: list[tuple[str, tuple]] = [(fields[0], MAGENTA)]
        for value in fields[1:]:
            short = f"{float(value):.4f}".rstrip("0").rstrip(".") if len(value) > 9 else value
            segs += [(";", DIM), (short, FG)]
        lines.append(segs)
    image = _window(_render_lines(lines), "Windows PowerShell - GlycoCast dataset schema")
    image.save(FIGURE_DIR / "snap1_dataset_schema.png", dpi=DPI)
    LOGGER.info("Saved snapshot: snap1_dataset_schema.png")


def snapshot_feature_code() -> None:
    path = PROJECT_ROOT / "src" / "feature_engineering.py"
    harmonize = _function_source(path, "harmonize_exogenous")
    build = _function_source(path, "build_features")
    cut = next(i for i, line in enumerate(build) if "(5) Cumulative exogenous inputs" in line)
    image = _code_image(
        [("Per-patient exogenous harmonization", harmonize),
         ("Patient-grouped sliding-window features (excerpt)", build[:cut] + ["    ..."])],
        "src/feature_engineering.py",
    )
    image.save(FIGURE_DIR / "snap2_feature_engineering_code.png", dpi=DPI)
    LOGGER.info("Saved snapshot: snap2_feature_engineering_code.png")


def snapshot_experiments_code() -> None:
    path = PROJECT_ROOT / "src" / "experiments.py"
    constraints = _function_source(path, "monotone_constraints")
    train = _function_source(path, "train_and_evaluate")
    end = next(i for i, line in enumerate(train) if "elapsed = time.perf_counter()" in line)
    image = _code_image(
        [("Physiological monotonicity constraints", constraints),
         ("Residual-target training and evaluation routine (excerpt)", train[:end] + ["    ..."])],
        "src/experiments.py",
    )
    image.save(FIGURE_DIR / "snap3_experiments_code.png", dpi=DPI)
    LOGGER.info("Saved snapshot: snap3_experiments_code.png")


def snapshot_terminal() -> None:
    log_lines = (PROJECT_ROOT / "outputs" / "glycocast_run.log").read_text(encoding="utf-8").splitlines()
    keep = [line for line in log_lines if "Saved figure" not in line and "Saved table" not in line]
    prompt = ("PS ~\\GlycoCast> ", GREEN)
    lines: list[list[tuple[str, tuple]]] = [[prompt, ("python src/main.py", FG)]]
    max_chars = 124
    for raw in keep:
        parts = raw.split(" | ", 3)
        if len(parts) < 4:
            lines.append([(raw[:max_chars], FG)])
            continue
        ts, level, module, message = parts
        module = module.strip()
        room = max_chars - len(ts) - len(level) - len(module) - 9
        message = message if len(message) <= room else message[: room - 1] + "…"
        color = YELLOW if message.startswith("Exp ") else FG
        lines.append([(ts, DIM), (" | ", DIM), (level, GREEN), (" | ", DIM), (module, CYAN), (" | ", DIM),
                      (message, color)])
    table = pd.read_csv(TABLE_DIR / "experiment_comparison.csv")
    lines += [[("", FG)], [prompt, ("Import-Csv outputs\\tables\\experiment_comparison.csv | Format-Table", FG)]]
    header = (f"{'Experiment':<14}{'Model':<15}{'MAE@30':>9}{'RMSE@30':>9}{'R2@30':>8}"
              f"{'MAE@60':>9}{'RMSE@60':>9}{'R2@60':>8}")
    lines += [[(header, CYAN)], [("-" * len(header), DIM)]]
    best30 = table["MAE (mg/dL) @ t+30 min"].min()
    best60 = table["MAE (mg/dL) @ t+60 min"].min()
    for _, r in table.iterrows():
        row = (f"{r['Experiment']:<14}{r['Model']:<15}{r['MAE (mg/dL) @ t+30 min']:>9.2f}"
               f"{r['RMSE (mg/dL) @ t+30 min']:>9.2f}{r['R2 @ t+30 min']:>8.3f}{r['MAE (mg/dL) @ t+60 min']:>9.2f}"
               f"{r['RMSE (mg/dL) @ t+60 min']:>9.2f}{r['R2 @ t+60 min']:>8.3f}")
        best = r["MAE (mg/dL) @ t+30 min"] == best30 or r["MAE (mg/dL) @ t+60 min"] == best60
        lines.append([(row, GREEN if best else FG)])
    image = _window(_render_lines(lines), "Windows PowerShell - python src/main.py")
    image.save(FIGURE_DIR / "snap4_terminal_results.png", dpi=DPI)
    LOGGER.info("Saved snapshot: snap4_terminal_results.png")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s", datefmt="%H:%M:%S")
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    snapshot_dataset_schema()
    snapshot_feature_code()
    snapshot_experiments_code()
    snapshot_terminal()
    capture_ui()


if __name__ == "__main__":
    main()
