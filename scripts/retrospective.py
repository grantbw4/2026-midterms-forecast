"""Score the original Election Day artifacts without regenerating forecast draws."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import ndtr

root = Path(__file__).resolve().parents[1]
site = root / "website"
returns = pd.read_csv(root/"data/results_2026.csv")
frames = []
for chamber, filename, key, count, wins in [
    ("house","forecast","districts",435,260), ("senate","senate_forecast","races",35,22)]:
    data = json.loads((site/f"{filename}.json").read_text())
    races = pd.DataFrame(data[key])
    actual = returns[returns.chamber == chamber]
    frame = races.merge(actual, on="id", validate="one_to_one")
    assert len(frame) == len(actual) == count and frame.dem.sum() == wins
    frame["lo"], frame["hi"] = zip(*frame.credible_interval_90)
    frame["error"] = frame.posterior_margin - frame.margin
    frame["lean"] = frame.pvi * (2 if chamber=="house" else 1)
    frame["swing"] = frame.lean + data["summary"]["election_day_national_margin"]
    frames.append(frame)

house, senate = frames
rows = []
def score(name, frame, probability):
    p = probability.clip(.00005,.99995)
    loss = -np.mean(frame.dem*np.log(p)+(1-frame.dem)*np.log1p(-p))
    rows.append([name,len(frame),round(((probability-frame.dem)**2).mean(),4),round(loss,4)])

for label,frame in zip(["House","Senate"],frames):
    score(label,frame,frame.prob_dem)
    for subset,mask in [("20–80%",frame.prob_dem.between(.2,.8)),
                        ("Race average",frame.polls_used>0),("No race average",frame.polls_used==0)]:
        score(label+" · "+subset,frame[mask],frame.prob_dem[mask])
for column in ["lean","swing"]:
    score("House · "+column,house,ndtr(house[column]/8))
metrics = pd.DataFrame(rows,columns=["Model / sample","Races","Brier","Log loss"])
print(metrics)
all_races = pd.concat(frames)
all_races[["chamber","id","dem","prob_dem","margin","posterior_margin","lo","hi","error","polls_used"]].to_csv(site/"scores.csv",index=False)
close = all_races.dropna(subset=["margin"]).copy()
worst = close.assign(size=close.error.abs()).nlargest(5,"size")
print(worst[["id","posterior_margin","margin","data_quality"]])
bins = pd.cut(all_races.prob_dem, np.linspace(0,1,6),include_lowest=True,labels=["0–20%","20–40%","40–60%","60–80%","80–100%"])
cal = all_races.groupby(bins,observed=True).agg(Races=("id","size"),Forecast=("prob_dem","mean"),Observed=("dem","mean")).reset_index()
cal.columns=["Probability","Races","Forecast","Observed"]
def table(df):
    return '<div class="table-wrapper">'+df.round(3).to_html(index=False,border=0,classes="district-table")+'</div>'
def coverage(frame):
    eligible = frame.dropna(subset=["margin"])
    return f"{len(eligible)} races, mean absolute error {eligible.error.abs().mean():.1f} points, 90% interval coverage {eligible.margin.between(eligible.lo,eligible.hi).mean():.1%}"
unpolled = house[house.polls_used==0].dropna(subset=["margin"])
adjusted = unpolled.error + .9581621816641426*unpolled.pvi
history = pd.read_csv(site/"timeline.csv")
dates = pd.to_datetime(history.date)
x = 30+620*(dates-dates.min()).dt.days/(dates.max()-dates.min()).days
def points(col):
    return list(zip(x, 220-(history[col]-160)*.95))
def line(pairs):
    return " ".join(f"{a:.1f},{b:.1f}" for a,b in pairs)
chart = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 700 260" role="img" aria-label="House seat median and 90 percent range over time, compared with 260 seats"><rect width="700" height="260" fill="#151a24"/>
<polygon points="{line(points('ci_90_low')+points('ci_90_high')[::-1])}" fill="#223b65"/>
<polyline points="{line(points('median_dem_seats'))}" stroke="#60a5fa" stroke-width="4" fill="none"/>
<path d="M30 125H650" stroke="#fbbf24" stroke-width="2" stroke-dasharray="7 4"/>
<g font-family="sans-serif" font-size="17" fill="#e4ebf5"><text x="30" y="24">Democratic House seats · 90% forecast interval</text><text x="30" y="245">Aug 12</text><text x="588" y="245">Nov 3</text><text x="657" y="130">260</text></g></svg>"""
(site/"house-history.svg").write_text(chart)
html = f"""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>How did my midterms forecast do?</title>
<link rel="stylesheet" href="css/style.css?v=archive-1">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500;600&display=swap">
<style>
  .review {{max-width: 900px; padding-block: 40px;}}
  .review p, .review figure, .review .table-wrapper {{margin-bottom: 20px;}}
  .review h2 {{margin-top: 32px;}}
  .review img {{display: block; width: 100%; height: auto; border-radius: var(--radius-lg);}}
  .review figcaption {{color: var(--color-text-muted); margin-top: 8px;}}
  .review summary {{cursor: pointer; margin-bottom: 16px;}}
  .review th {{cursor: default; white-space: nowrap;}}
</style>
<header class="header"><div class="container header-content">
<a class="logo" href="./">Grant's Election Forecast</a>
<a href="./">Election Day archive</a>
</div></header>
<main class="container section review">
<p class="eyebrow">Post-election retrospective</p>
<h1>How did my midterms forecast do?</h1>
<p class="section-desc">Grant Brady Williams · December 28, 2026</p>
<p class="lead">My model favored Democrats in both chambers. It came up six seats short in the House and four in the Senate. The Senate result landed right at the upper edge of my 90% interval.</p>
{table(pd.DataFrame([["House","91.6%",254,"212–327",260],["Senate","76.4%",52,"48–56",56]],columns=["Chamber","D control","Median","90% range","Result"]))}
<p>I froze the forecast at 12:16 a.m. Pacific on Election Day. The Senate count includes two independents who caucus with Democrats. Two correct chamber calls tell me very little about probability calibration, so I scored all 470 races.</p>
<figure><img src="house-history.svg" alt="House forecast over time"><figcaption>The blue line tracks the median across saved forecasts. The dashed line marks the result. Lines connect saved dates across gaps.</figcaption></figure>
<h2>How much did the model add?</h2>
<p>My House forecast beat both simple benchmarks on both measures. Lower scores are better. I scored each Democratic win as one and each loss as zero. The two benchmarks use district lean alone and lean plus the forecast national swing. The middle-probability races give a tougher test than safe seats.</p>
{table(metrics)}
<p>House · {coverage(house)}.<br>Senate · {coverage(senate)}.</p>
<h2>Where I missed most</h2>
<p>These are the five largest absolute two-party margin errors. Positive margins favor Democrats. Compare the race-average column to see where the model relied on fundamentals alone.</p>
{table(worst[["id","posterior_margin","margin","polls_used"]].rename(columns=dict(id="Race",posterior_margin="Forecast",margin="Result",polls_used="Race average")))}
<p>All five lacked a race polling average. Missouri’s 5th stands out. The archived input says R+9, while the results table lists D+12. That discrepancy calls for a district map check before blaming voter movement. In IL-04 and IL-07 the model treated both seats as open. In MD-04 and NY-13 the Democratic candidates each took over 87% of the reported vote. Compressing strong partisan leans made those margins especially hard to capture.</p>
<h2>Why was the House range so wide?</h2>
<p>The model draws national and regional shocks shared across districts. A single swing can move dozens of races together. I also found a scale mismatch. Historical FiveThirtyEight lean uses margins, while <a href="https://www.cookpolitical.com/cook-pvi">Cook PVI</a> uses vote shares. A five-point share difference implies a ten-point two-party margin difference. Using the raw number pulls districts toward the middle.</p>
<p>In {len(unpolled)} unpolled House races with comparable returns, doubling the lean input while holding the fitted coefficient and other inputs fixed changes mean absolute error from {unpolled.error.abs().mean():.2f} to {adjusted.abs().mean():.2f} points. This is a retrospective sensitivity check. The providers also weight elections differently.</p>
<details><summary>Calibration, scoring rules and sources</summary>{table(cal)}
<p>Each row compares average forecast probability with the fraction won. Races share shocks, so these bins describe one election. For log loss I bound probabilities at half a simulation in 10,000. Both House benchmarks use twice Cook PVI and an eight-point normal error scale. Swing adds 7.1 points. The historical House validation conditions on the realized national margin.</p>
<p>I compiled rounded returns from the <a href="https://en.wikipedia.org/wiki/2026_United_States_House_of_Representatives_elections">House</a> and <a href="https://en.wikipedia.org/wiki/2026_United_States_Senate_elections">Senate</a> tables on December 28, including Louisiana runoffs. I cross-checked totals against Ballotpedia’s <a href="https://ballotpedia.org/Election_results,_2026:_U.S._House">House</a> and <a href="https://ballotpedia.org/Election_results,_2026:_U.S._Senate">Senate</a> results. Winner scores cover every seat. Margin metrics use one identifiable Democrat and Republican with reported percentages and exclude independent-led alternatives. <a href="scores.csv">Download race scores</a>.</p></details></main></html>"""
(site/"review.html").write_text(html)
