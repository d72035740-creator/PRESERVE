"""Render the recorded physical demo as an offline judge walkthrough."""

import argparse
import base64
import json
from collections import Counter
from html import escape
from pathlib import Path

STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#10191c;color:#142529;font:16px system-ui,sans-serif}
main{max-width:1500px;margin:0 auto;padding:38px 48px;background:#efefE5;min-height:100vh}
header{border-top:5px solid #173c41;padding:22px 0 20px;display:flex;
justify-content:space-between;gap:24px;align-items:end}
h1{font-size:clamp(40px,5.2vw,76px);letter-spacing:-.075em;line-height:.98;margin:0 0 10px}
h2{font-size:22px;letter-spacing:-.03em;margin:0 0 8px}
p{margin:0;line-height:1.45}
.subtitle,small{color:#435755}
.badge{border:1px solid #ae8b42;border-radius:3px;background:#f6e7bc;padding:9px 13px;
font-weight:650;white-space:nowrap}
.metrics{display:grid;grid-template-columns:repeat(4,1fr);border-block:1px solid #b1bbb1;
margin-bottom:24px}
.metrics div{padding:15px 12px 15px 0}.metrics strong{display:block;font-size:25px}
.metrics span{color:#435755;font-size:14px}
.columns{display:grid;grid-template-columns:1fr 1.08fr;gap:25px;align-items:start}
article{background:#fbfbf2;border:1px solid #b1bbb1;padding:16px}
img{width:100%;height:auto;display:block;margin:10px 0 8px}
.maps{display:grid;grid-template-columns:1fr 1fr;gap:13px;margin:12px 0}
.map{position:relative;padding:1px}.floor{width:100%;display:grid;gap:1px;background:#f9fbf5}
.cell{aspect-ratio:1}.free{background:#85ac9b}.occupied{background:#233b40}
.unknown{background:#d9d8c9}.legend span{display:inline-block;margin-right:13px}
i{display:inline-block;width:10px;height:10px;margin-right:4px}
.timeline{border-top:1px solid #b1bbb1;padding-top:12px;margin-top:12px}
.timeline p+p{margin-top:6px}
footer{margin-top:18px;padding-top:10px;border-top:1px solid #b1bbb1}
a{color:#245959}
@media(max-width:780px){main{padding:20px}.columns{grid-template-columns:1fr}
header{align-items:start;flex-direction:column}.metrics{grid-template-columns:1fr 1fr}}
"""


def _map(grid: dict) -> str:
    rows = grid["cells"]
    cells = "".join(
        f'<span class="cell {state.lower()}"></span>' for row in reversed(rows) for state in row
    )
    return (
        f'<div class="floor" style="grid-template-columns:repeat({grid["width_cells"]},1fr)" '
        f'role="img" aria-label="Planar occupancy grid">{cells}</div>'
    )


def render(trace: Path, image: Path, output: Path) -> None:
    data = json.loads(trace.read_bytes())
    decision = data["decision"]
    steps = {event["step"]: event for event in data["trace"] if event["event"] == "completed"}
    observed = steps["capture-1"]["response"]
    repaired = steps[decision["repair_step"]]["response"]
    verified = steps[decision["verification_step"]]["response"]
    result = verified["report"]["results"][0]
    clearance = result["verification"]["minimum_clearance_m"] * 1000
    stages = [steps[f"view-{index}:fusion"]["response"]["world"] for index in (1, 2)]
    started = {
        e["activity"]["activity_id"]: e["start_s"]
        for e in repaired["outcome"]["plan"]["candidate"]["activities"]
    }
    first_count, final_count = [
        Counter(state for row in stage["occupancy"]["cells"] for state in row) for stage in stages
    ]
    audit = escape(repaired["optimality"].replace("_", " ").lower())
    model = observed["model"]
    latency = model["inference_s"]
    visuals = base64.b64encode(image.read_bytes()).decode("ascii")
    maps = [_map(stage["occupancy"]) for stage in stages]
    output.write_text(
        f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PRESERVE | Physical access replay</title><style>{STYLE}</style></head><body><main>
<header><div><h1>PRESERVE</h1><p class="subtitle">Kaya AI Grand Challenge · Track 02
&nbsp; / &nbsp; Physical access replay</p></div><div class="badge">Human decision pending</div>
</header>
<section class="metrics" aria-label="Run outcomes">
<div><strong>Obstructed</strong><span>Future baseline access</span></div>
<div><strong>2 stereo views</strong><span>Measured floor evidence</span></div>
<div><strong>{repaired["objective"]["weighted_total"]} units</strong>
<span>Repair objective</span></div>
<div><strong>{clearance:.2f} mm</strong><span>Modeled swept clearance lower bound</span></div>
</section>
<div class="columns">
<article><h2>Physical observation</h2>
<p>Archived calibrated stereo imagery of a static garage scene.</p>
<img src="data:image/png;base64,{visuals}"
 alt="Calibrated Middlebury garage scene with a motorcycle">
<small>Middlebury 2014 Motorcycle · first acquired view · Depth Anything V2 Small ran locally in
{latency:.2f} s. Relative inverse depth remained advisory.</small></article>
<article><h2>Conservative floor evidence</h2>
<p>The second view resolved the missing support at the start of the scale-payload route.</p>
<div class="maps"><div><strong>Revision {stages[0]["version"]}</strong>{maps[0]}
<small>{first_count["FREE"]} observed free cells</small></div>
<div><strong>Revision {stages[1]["version"]}</strong>{maps[1]}
<small>{final_count["FREE"]} observed free cells</small></div></div>
<p class="legend"><span><i class="free"></i>Free</span>
<span><i class="occupied"></i>Occupied</span><span><i class="unknown"></i>Unknown</span></p>
<div class="timeline"><h2>Advisory schedule repair</h2>
<p>Move barrier installation from 0 s to {started["barrier"]} s.
Keep delivery at {started["delivery"]} s.</p>
<p>Separate replay verified the candidate. Optimizer status is {audit}.</p>
</div></article></div>
<footer><small>Synthetic schedule and scale payload over physical stereo depth. Clearance is
scoped to the planar model. Local MCP stdio execution.
<a href="https://vision.middlebury.edu/stereo/data/scenes2014/">Source imagery</a></small></footer>
</main></body></html>""",
        encoding="utf-8",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    parser.add_argument("first_view_png", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    render(args.trace, args.first_view_png, args.output)


if __name__ == "__main__":
    main()
