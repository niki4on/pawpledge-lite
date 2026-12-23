"""python3 tools/make_video.py <outdir> : screenshots of webapp/index.html + caption cards -> pawpledge_demo.mp4, cover.png (needs google-chrome, ffmpeg, Pillow)."""
import subprocess, sys, pathlib, glob
from PIL import Image, ImageDraw, ImageFont
root = pathlib.Path(__file__).resolve().parent.parent; out = pathlib.Path(sys.argv[1]); out.mkdir(parents=True, exist_ok=True)
html = (root / "webapp/index.html").read_text()
def shot(name, js, h=1500, w=1280):
    p = pathlib.Path("/tmp") / f"v_{name}.html"; p.write_text(html.replace("</body>", f"<script>{js}</script></body>"))
    subprocess.run(["google-chrome", "--headless=new", "--no-sandbox", "--disable-gpu", "--hide-scrollbars", f"--window-size={w},{h}", "--virtual-time-budget=2000", f"--screenshot={out}/s_{name}.png", f"file://{p}"], capture_output=True)
shot("home", "0")
shot("check", "document.getElementById('Age').value=40;document.getElementById('Description').value='Friendly dog, good with kids, loves walks.';document.getElementById('f').dispatchEvent(new Event('submit',{cancelable:true}));window.scrollTo(0,420)", 1700)
shot("queue", "document.querySelector('nav button[data-tab=queue]').click()", 1500)
shot("mine", "var F=function(i,v){document.getElementById(i).value=v};F('Name','Biscuit');F('Age',30);F('PhotoAmt',0);document.getElementById('f').dispatchEvent(new Event('submit',{cancelable:true}));window.scrollTo(0,420)", 1900)
shot("mypool", "var F=function(i,v){document.getElementById(i).value=v};F('Name','Biscuit');F('Age',30);F('PhotoAmt',0);document.getElementById('f').dispatchEvent(new Event('submit',{cancelable:true}));document.getElementById('addMine').click();document.querySelector('nav button[data-tab=queue]').click()", 1500)
shot("cost", "document.querySelector('nav button[data-tab=cost]').click()", 1500)
fonts = glob.glob("/usr/share/fonts/**/*.otf", recursive=True)
B = [f for f in fonts if f.endswith("InterDisplay-Bold.otf")][0]; R = [f for f in fonts if f.endswith("Inter-Regular.otf")][0]
f = lambda p, s: ImageFont.truetype(p, s)
W, H = 1280, 720; BG = (31, 41, 55); OR = (224, 98, 42)
def wrap(d, t, ft, w):
    o, l = [], ""
    for x in t.split():
        if d.textlength((l + " " + x).strip(), font=ft) <= w: l = (l + " " + x).strip()
        else: o.append(l); l = x
    return o + [l]
def card(name, title, lines):
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im)
    for i in range(H): d.line([(0, i), (W, i)], fill=(31 + i // 14, 41 + i // 30, 55 + i // 12))
    d.ellipse([70, 64, 120, 114], fill=OR); d.text((140, 62), "PawPledge Lite", font=f(B, 40), fill=(240, 233, 226))
    d.text((70, 160), title, font=f(B, 56), fill="white"); y = 260
    for l in lines:
        for s in wrap(d, l, f(R, 34), 1120): d.text((70, y), s, font=f(R, 34), fill=(232, 236, 244)); y += 48
        y += 14
    d.rectangle([70, 640, 330, 646], fill=OR); im.save(out / name)
def app(name, src, cap, y0=0):
    s = Image.open(out / src).convert("RGB"); s = s.resize((int(s.width * 600 / s.height * 1.0), 600)) if s.height > 600 else s
    s = Image.open(out / src).convert("RGB").crop((0, y0, 1280, y0 + 800)).resize((960, 600))
    im = Image.new("RGB", (W, H), BG); d = ImageDraw.Draw(im); d.text((40, 20), cap, font=f(B, 38), fill="white"); im.paste(s, ((W - 960) // 2, 90)); im.save(out / name)
card("c0.png", "Spotlight the animals that wait longest", ["A near-zero-cost fundraising tool for animal rescuers.", "Kaggle hackathon: PetFinder.my AI Fur Good"])
card("c1.png", "The problem", ["A rescuer's page has room for a few featured animals.", "Rescuers have no time and no budget for paid AI.", "Our answer: a 2.4 KB model that runs in the visitor's browser."])
app("c2.png", "s_home.png", "A static site: no server, no tracking")
app("c3.png", "s_check.png", "1. Enter a profile, get the chance it waits 31+ days")
app("c4.png", "s_queue.png", "2. The model fills the spotlight slots")
card("c5.png", "Measured on real data", ["14,993 animals, 5-fold CV grouped by rescuer.", "AUC 0.671 (age-only rule 0.604, boosting 0.685).", "Gain over age-only: +0.067, 95% CI [0.054, 0.081].", "Spotlight test, 5 slots of 40: 0.75 vs 0.59 age-only vs 0.50 random."])
app("c3b.png", "s_mine.png", "4. Add your own animal; no photo shows a warning", 900)
app("c4b.png", "s_mypool.png", "5. Your animal joins the ranked spotlight queue", 560)
card("c5b.png", "Where the model is weak (measured)", ["Inside age and health groups AUC stays 0.61 to 0.70.", "Weakest: 0-2 months old, AUC 0.614.", "No photo (341 animals): 72% waited 31+ days, model predicted 51%.", "So the app warns that the estimate is too low for animals with no photo."])
app("c6.png", "s_cost.png", "3. Cost and honesty tab")
card("c7.png", "What is simulated, what is not", ["Measured: model quality on PetFinder.my historical data.", "Simulated: checkout, pledge amounts, conversion rates, bot traffic.", "Simulated funds per 1,000 users: EUR 80 / 161 / 303 (p10 / median / p90).", "Photo tips: no signal on held-out data (R2 0.0006), so not shown."])
card("c8.png", "Cost per 1,000 users per month", ["Hosting EUR 0 (static). Server CPU EUR 0. API EUR 0.", "Data transfer 0.24 GB, EUR 0.02 even without a free tier.", "Bot guard (simulated): 97.9% bots blocked, 0.2% humans blocked."])
card("c9.png", "Try it", ["niki4on.github.io/pawpledge-lite", "github.com/niki4on/pawpledge-lite", "MIT code. Limit: adoption delay is a proxy for need; no real donation data exists."])
im = Image.open(out / "c0.png"); d = ImageDraw.Draw(im); im.save(out / "cover.png")
seq = [("c0", 6), ("c1", 8), ("c2", 8), ("c3", 12), ("c3b", 12), ("c4", 10), ("c4b", 10), ("c5", 14), ("c5b", 14), ("c6", 10), ("c7", 14), ("c8", 10), ("c9", 8)]
(out / "list.txt").write_text("".join(f"file '{n}.png'\nduration {t}\n" for n, t in seq) + "file 'c9.png'\n")
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(out / "list.txt"), "-vf", "fps=25,format=yuv420p", "-c:v", "libx264", "-crf", "24", str(out / "pawpledge_demo_v3.mp4")])
