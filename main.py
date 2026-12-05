# Undervisited Radar: rank eligible Roblox games likely to reach 100k visits in 30 days.
import json
import math
import os
WGT = [-5.992254, 0.138155, 0.058254, -0.131631, -0.324556, 0.480227, 0.449931, 0.161426, 0.106955, 0.248863, 0.081424, 0.098280, 0.008465, 0.893841, 0.292619, 0.159700, -0.186302, 0.327377, 0.005491, -0.029367, 0.252315, -0.555415, 0.119117, 0.270020, 0.386594, 0.128887, 0.089670, 0.882055, 0.054079, 0.520411, -0.060440, 0.064056, -0.377149]
MU = [0.000000, 4.712229, -3.333556, 1.235262, 1.791476, 0.528246, 0.662628, 0.579785, 1.049344, 2.557692, 3.651685, 0.852258, -0.345190, 0.159856, 0.071776, -0.010355, 0.652408, 0.456839, 0.105175, 2.892986, 8.060291, 5.338058, 0.632645, 0.857266, 0.191263, 4.624823, 0.236733, 0.807312, 0.556214, 4.646013, 0.165161, 0.701106, 0.758222]
SD = [1.000000, 1.546112, 1.578959, 2.043192, 4.147386, 1.174118, 0.265569, 0.362476, 0.596939, 0.557381, 1.480906, 0.287697, 2.445878, 1.001754, 0.142640, 0.188429, 0.460026, 0.105661, 0.371606, 2.011333, 1.314990, 12.984745, 0.232298, 0.257262, 0.619791, 1.502240, 0.680024, 0.394410, 3.224639, 1.489179, 0.371326, 1.715362, 2.572841]
RANK_W = [1.0 / math.log2(i + 1) for i in range(1, 11)]
CUM_W = [0.0]
for _w in RANK_W:
    CUM_W.append(CUM_W[-1] + _w)
KIND_RANGE = {"quiet": (2, 4), "normal": (4, 8), "viral": (11, 18)}

def median(xs):
    s = sorted(xs)
    m = len(s)
    if m == 0:
        return 0.0
    if m % 2:
        return s[m // 2]
    return 0.5 * (s[m // 2 - 1] + s[m // 2])

def ols_slope(ys):
    n = len(ys)
    if n < 2:
        return 0.0
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    sxx = sum((i - mx) ** 2 for i in range(n))
    if not sxx:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / sxx

def needed_growth(level, visits):
    target = 100000.0 - visits
    if level <= 0:
        return 3.0
    lo, hi = 0.5, 3.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        s = 0.0
        p = mid
        for _t in range(30):
            s += level * p
            p *= mid
        if s < target:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2.0

def week_features(games):
    est = [g for g in games
           if float(g.get("visits", 0)) >= 25000 and len(g.get("daily_visits") or []) >= 8]
    drift = 0.0
    med_est = 0.0
    if est:
        n = len(est[0]["daily_visits"])
        half = n // 2
        f = sum(sum(g["daily_visits"][:half]) for g in est)
        s = sum(sum(g["daily_visits"][half:]) for g in est)
        drift = math.log((s + 1.0) / (f + 1.0))
        slopes = [ols_slope([math.log1p(float(x)) for x in g["daily_visits"]])
                  for g in est if sum(g["daily_visits"]) >= 500]
        med_est = median(slopes) * 10.0 if slopes else 0.0
    elig_slopes = []
    grow = 0
    for g in games:
        if float(g.get("visits", 0)) >= 25000:
            continue
        dv = g.get("daily_visits") or []
        if len(dv) >= 8 and sum(dv) >= 300:
            s = ols_slope([math.log1p(float(x)) for x in dv])
            elig_slopes.append(s)
            if s > 0.08:
                grow += 1
    med_elig = median(elig_slopes) * 10.0 if elig_slopes else 0.0
    share = grow / max(1, len(elig_slopes))
    return (drift, med_est, med_elig, share)

def week_kind(week):
    med_est, med_elig = week[1], week[2]
    if med_est <= -0.15:
        return "none"
    if med_elig >= 1.1:
        return "viral"
    if med_elig >= 0.65:
        return "normal"
    return "quiet"

def game_features(g, week):
    dv = [float(x) for x in (g.get("daily_visits") or [0])]
    n = len(dv)
    vis = float(g.get("visits", 0))
    last3 = sum(dv[-3:]) / len(dv[-3:])
    last1 = dv[-1]
    peak = max(dv) if dv else 0.0
    peak_idx = dv.index(peak) if dv else 0
    ys = [math.log1p(x) for x in dv]
    slope = ols_slope(ys)
    slope_r = ols_slope(ys[-7:])
    nz = sum(1 for x in dv if x > 0)
    favr = float(g.get("favorites", 0)) / max(1.0, vis)
    sess = float(g.get("avg_session_min", 0) or 0)
    days = float(g.get("days_since_release", 1) or 1)
    need = max(1.0, (100000.0 - vis) / 30.0)
    prev = dv[:-3] if n > 3 else dv
    base_mean = sum(prev) / len(prev) if prev else 0.0
    spike = math.log((last3 + 10.0) / (base_mean + 10.0))
    gneed = needed_growth(max(last3, 0.7 * last1, 1.0), vis)
    margin = slope - math.log(gneed)
    tail = [y for y, x in zip(ys, dv) if x > 0]
    slope_tail = ols_slope(tail) if len(tail) >= 2 else 0.0
    last3min = min(dv[-3:]) / (max(dv[-3:]) + 1.0)
    if n >= 7:
        sus = sum(1 for x in dv[-7:] if x >= 0.5 * last3) / 7.0
    else:
        sus = sum(1 for x in dv if x >= 0.5 * last3) / max(1, n)
    est = 1.0 if nz >= 10 else 0.0
    jump = 0.0
    if est and n >= 5:
        earlier = dv[:-2]
        pos = [x for x in earlier if x > 0]
        med = median(pos) if pos else 0.0
        jump = math.log((max(dv[-2:]) + 10.0) / (med + 10.0))
    wts = [0.79 ** (n - 1 - i) for i in range(n)]
    ewma = sum(d * w for d, w in zip(dv, wts)) / sum(wts)
    young = 1.0 if days <= 7 else 0.0
    return [
        1.0,
        math.log1p(last3),
        math.log1p(last3) - math.log(need),
        slope * 10.0,
        slope_r * 10.0,
        spike,
        last1 / (peak + 1.0),
        peak_idx / max(1, n - 1),
        favr * 20.0,
        math.log1p(sess),
        math.log1p(days),
        nz / n,
        margin * 10.0,
        slope_tail * 10.0,
        week[0], week[1], week[2], week[3],
        week[0] * slope * 10.0,
        favr * 20.0 * math.log1p(sess),
        math.log1p(vis),
        spike * slope_r * 10.0,
        last3min,
        sus,
        spike * (nz / n),
        math.log1p(sum(dv[-7:]) / len(dv[-7:])),
        jump,
        est,
        (slope_r - slope) * 10.0,
        math.log1p(ewma),
        young,
        slope * 10.0 * young,
        jump * slope_r * 10.0,
    ]

def breakout_prob(x):
    z = 0.0
    for j in range(len(WGT)):
        z += WGT[j] * (x[j] - MU[j]) / SD[j]
    if z < -30.0:
        return 0.0
    if z > 30.0:
        return 1.0
    return 1.0 / (1.0 + math.exp(-z))

def choose_k(probs, kind, n_elig):
    if kind == "none" or not probs:
        return 0
    dist = [0.0] * 13
    dist[0] = 1.0
    for q in probs:
        nd = [d * (1.0 - q) for d in dist]
        for t in range(12):
            nd[t + 1] += dist[t] * q
        nd[12] += dist[12] * q
        dist = nd
    if n_elig >= 20 and kind in KIND_RANGE:
        lo, hi = KIND_RANGE[kind]
        hi = min(hi, n_elig)
        lo = min(lo, hi)
        prior = [0.0] * 13
        for t in range(lo, min(hi, 12) + 1):
            prior[t] = 1.0
        if hi > 12:
            prior[12] += hi - 12
        tot = sum(prior)
        if tot:
            dist = [0.5 * d + 0.5 * p / tot for d, p in zip(dist, prior)]
    srt = sorted(probs, reverse=True)
    best_k, best_e = 0, dist[0]
    for k in range(1, min(10, len(srt)) + 1):
        num = sum(srt[i] * RANK_W[i] for i in range(k))
        e = 0.0
        for t in range(13):
            m = max(k, min(t, 10))
            e += dist[t] * num / CUM_W[m]
        if e > best_e:
            best_e, best_k = e, k
    return best_k

def rank_snapshot(snap):
    games = snap.get("games") or []
    week = week_features(games)
    kind = week_kind(week)
    scored = []
    for g in games:
        if float(g.get("visits", 0)) >= 25000:
            continue
        gid = g.get("id")
        if not isinstance(gid, str):
            continue
        scored.append((gid, breakout_prob(game_features(g, week))))
    scored.sort(key=lambda kv: (-kv[1], kv[0]))
    if len(scored) <= 3:
        if scored:
            top = next(g for g in games if g.get("id") == scored[0][0])
            dv = [float(x) for x in (top.get("daily_visits") or [0])]
            slope = ols_slope([math.log1p(x) for x in dv])
            if slope > 0.03 and sum(dv[-3:]) > 0:
                return [scored[0][0]]
        return []
    k = choose_k([p for _gid, p in scored], kind, len(scored))
    return [gid for gid, _p in scored[:k]]

def main():
    in_dir = os.environ.get("INPUT_DIR", "/input")
    out_dir = os.environ.get("OUTPUT_DIR", "/output")
    try:
        names = sorted(os.listdir(in_dir))
    except OSError:
        return
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        if not name.endswith(".in"):
            continue
        with open(os.path.join(in_dir, name), "r", encoding="utf-8") as fh:
            snap = json.load(fh)
        picks = rank_snapshot(snap)
        out_path = os.path.join(out_dir, name[:-3] + ".out")
        with open(out_path, "w", encoding="utf-8") as fh:
            fh.write(json.dumps({"ranked": picks}) + "\n")

if __name__ == "__main__":
    main()
