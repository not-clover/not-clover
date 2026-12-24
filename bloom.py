"""Draws assets/lotus.svg: a 3D lotus rendered to ASCII. Needs numpy. Run: python3 bloom.py"""
import numpy as np, os
from xml.sax.saxutils import escape

# ---- things worth tweaking ----
RISE, BLOOM = 2.6, 9.4        # seconds: bud rising from the water, then opening
FRAMES = 60                   # drawings across RISE + BLOOM
SWAY = 4.6                    # seconds from one side to the other
BG = '#081c1e'
# -------------------------------
W, H = 1000, 500; CW, CH = 4.4, 7.6; C, R = int(W/CW), int(H/CH); SX, SY = 3, 5
CX, WATER, BASE = 500, 392, 270; WR = round(WATER/CH)
RAMP = np.array(list(".:-=+*#%@")); ELEV = np.radians(27); S = 1.52
# petals, length, half width, open angle, curl, opening delay, azimuth offset
RINGS = [(5, 74, 24, 30, 46, .32, .5), (6, 120, 36, 40, 44, .24, .5), (7, 160, 43, 60, 40, .13, .5), (8, 178, 45, 86, 26, 0, .5)]
def ease(x): x = np.clip(x, 0, 1); return x*x*(3-2*x)
rgb = lambda h: np.array([int(h[i:i+2], 16) for i in (1, 3, 5)])/255
CREAM, BLUSH, PINK, ROSE, GOLD = map(rgb, ('#fff3c4', '#ffe3e6', '#ff9dbd', '#ee4f8b', '#ffc63d'))
mix = lambda a, b, t: a+(b-a)*np.clip(t, 0, 1)[..., None]

def scene(t):
    P, N, K = [], [], []
    s = np.linspace(0, 1, 230)[:, None]; u = np.linspace(-1, 1, 130)[None, :]
    prof = s**.80*(1-s)**.60; prof = prof/prof.max()
    for ri, (n, L, w, th, curl, delay, off) in enumerate(RINGS):
        o = ease((t-delay*.8)/(1-delay*.5))
        for i in range(n):
            j = np.sin(i*7.3+ri*2.1)
            az = 2*np.pi*(i+off)/n+j*.06
            a = np.radians(-5+(th+j*4+5)*o); c = np.radians(108+(curl-108)*o)
            phi = a+c*(.52-s); l = L*S*(.80+.20*o)*(1+.05*j)*(1-.22*o*(ri == 3)*max(0, np.cos(az))); ds = l/len(s)
            r = 5*S+np.cumsum(np.sin(phi), 0)*ds; z = np.cumsum(np.cos(phi), 0)*ds
            ww = w*S*(.84+.16*o)*prof
            cup = ww*(.62-.22*o)*u*u                       # edges fold up around the heart
            r2 = r-np.cos(phi)*cup; z2 = z+np.sin(phi)*cup; T = ww*u*(1-.10*u*u)
            X = r2*np.sin(az)+T*np.cos(az); Y = r2*np.cos(az)-T*np.sin(az); Z = z2+0*u
            p = np.stack([X, Y, Z], -1)
            nn = np.cross(np.gradient(p, axis=0), np.gradient(p, axis=1)); nn /= np.linalg.norm(nn, axis=-1, keepdims=True)+1e-9
            e = np.abs(u)
            col = mix(CREAM, BLUSH, (s-.14)/.34+0*u)
            col = mix(col, PINK, (s-.42)/.42+.30*e**3)
            col = mix(col, ROSE, (s-.80)/.25+.55*np.clip((e-.80)/.2, 0, 1)*(s > .3))
            col = col*(1-.10*(np.sin(u*17) > .72)*(s > .15))[..., None]*(.93+.07*np.sin(i*2.6+ri))
            P.append(p.reshape(-1, 3)); N.append(nn.reshape(-1, 3)); K.append(col.reshape(-1, 3))
    g = ease((t-.45)/.5)                                    # golden heart
    if g > 0:
        rng = np.random.default_rng(2)
        for i in range(70):
            a = rng.uniform(0, 6.28); q = np.linspace(0, 1, 40); rr = (15+20*q*g)*S*rng.uniform(.8, 1.1); z = (18+34*q*g)*S
            for d in (-1.2, 0, 1.2):
                p = np.stack([rr*np.sin(a)+d, rr*np.cos(a), z], -1); P.append(p); N.append(np.tile([0, .3, .95], (40, 1))); K.append(np.tile(GOLD, (40, 1))*(.8+.2*(q > .75))[:, None])
        a, q = np.meshgrid(np.linspace(0, 6.28, 160), np.linspace(0, 1, 40)); rr = 19*S*q
        p = np.stack([rr*np.sin(a), rr*np.cos(a), 0*q+40*S*(.6+.4*g)], -1).reshape(-1, 3)
        P.append(p); N.append(np.tile([0, 0, 1.], (len(p), 1))); K.append(np.tile(rgb('#e8d86a'), (len(p), 1)))
    return map(np.concatenate, (P, N, K))

def blur(a, n):
    for ax in (0, 1):
        k = np.ones(2*n+1)/(2*n+1); a = np.apply_along_axis(lambda v: np.convolve(np.pad(v, n, mode='edge'), k, 'valid'), ax, a)
    return a

def render(t, rise):
    P, N, K = scene(t); ce, se = np.cos(ELEV), np.sin(ELEV)
    x = CX+P[:, 0]; y = BASE+rise-P[:, 2]*ce+P[:, 1]*se; d = P[:, 1]*ce+P[:, 2]*se
    view = np.array([0, ce, se]); f = N@view; N = N*np.sign(f)[:, None]
    li = np.array([-.50, .42, .76]); li /= np.linalg.norm(li)
    dif = np.clip(N@li, 0, 1); fill = np.clip(N@np.array([.35, .85, .25]), 0, 1); lum = .46+.62*dif**1.2+.28*fill
    hh, ww = R*SY, C*SX; i = (y/CH*SY).astype(int); j = (x/CW*SX).astype(int)
    ok = (i >= 0)&(i < hh)&(j >= 0)&(j < ww); o = np.nonzero(ok)[0]; o = o[np.argsort(d[o], kind='stable')]
    Lm = np.zeros((hh, ww)); Z = np.full((hh, ww), -999.); Q = np.zeros((hh, ww, 3))
    Lm[i[o], j[o]] = lum[o]; Z[i[o], j[o]] = d[o]; Q[i[o], j[o]] = K[o]
    m = Z > -900
    near = np.where(m, Z, -120)
    occ = np.zeros_like(Z)                                   # shadow a petal casts on the one behind it
    for dy, dx in ((3, 0), (6, 0), (9, 0), (-3, 0), (0, 3), (0, -3), (0, 5), (0, -5), (4, 3), (4, -3)):
        occ += np.clip((np.roll(near, (-dy, -dx), (0, 1))-near-5)/18, 0, 1)
    Lm = np.where(m, Lm*(1-.78*np.clip(occ/3.6, 0, 1)), 0)
    f4 = lambda a: a.reshape(R, SY, C, SX, *a.shape[2:]).swapaxes(1, 2).reshape(R, C, SY*SX, *a.shape[2:])
    M = f4(m); cov = M.mean(2); n = np.maximum(M.sum(2), 1)
    return cov, f4(Lm).sum(2)/n, f4(Q*m[..., None]).sum(2)/n[..., None]

def palette(samples, k):
    rng = np.random.default_rng(1); c = samples[rng.choice(len(samples), k, False)]
    for _ in range(25):
        l = ((samples[:, None]-c[None])**2).sum(-1).argmin(1)
        c = np.array([samples[l == q].mean(0) if (l == q).any() else c[q] for q in range(k)])
    return c
def tint(l, q):
    b = np.clip(.16+.92*l, 0, 1.08)[..., None]               # deep shade leans to plum, not grey
    return np.clip(q*b+np.array([.20, .02, .16])*(1-b), 0, 1)

def rows(ch, k, cls=None, op=0):
    out = []
    for r in range(R):
        cs = np.nonzero(ch[r] != ' ')[0]
        if not len(cs): continue
        a, b = cs[0], cs[-1]+1; line = ''; cur = None; buf = ''
        for c in range(a, b):
            kk = cur if ch[r, c] == ' ' else k[r, c]
            if kk != cur:
                if buf: line += f'<tspan class="{cur}">{escape(buf)}</tspan>'
                buf = ''; cur = kk
            buf += ch[r, c]
        line += f'<tspan class="{cur}">{escape(buf)}</tspan>'
        t = f'<text x="{a*CW:g}" y="{r*CH+6.3:.1f}" textLength="{(b-a)*CW:g}">{line}</text>'
        out.append(f'<g class="w{(r-WR)%8}">{t}</g>' if cls else t)
    return ''.join(out)
def smooth(k):                                               # drop one-character colour specks
    l, r = np.roll(k, 1, 1), np.roll(k, -1, 1); return np.where((l == r)&(k != l)&(l >= 0), l, k)

def flower(cell, pal, rise, byrow=False):
    cov, lum, q = cell; on = cov > .3
    k = ((tint(lum, q)[:, :, None]-pal)**2).sum(-1).argmin(-1); k = smooth(np.where(on, k, -1))
    v = np.clip((lum-.12)/.82, 0, .999)*np.clip(cov*1.3, .3, 1)
    ch = np.where(on, RAMP[np.clip((v*8+1).astype(int), 0, 8)], ' ')
    names = np.array([f'p{i}' for i in range(len(pal))]+['p0'], dtype=object)[k]
    up = ch.copy(); up[WR+1:] = ' '
    rf = np.full((R, C), ' '); rk = np.full((R, C), 'p0', dtype=object)
    for d in range(R-WR-1):
        src = WR-2-int(d*2.7)
        if src < 0: break
        keep = (np.arange(C)*3+d*5) % 11 < 9-d*.35
        rf[WR+1+d] = np.where(keep, ch[src], ' '); rk[WR+1+d] = names[src]
    cellsvg = ''
    for q in range(len(pal)):
        d = ''
        for r in range(WR+1):
            e = np.flatnonzero(np.diff(np.r_[0, (k[r] == q)&(up[r] != ' '), 0]))
            for a, b in zip(e[::2], e[1::2]): d += f'M{a*CW:.4g} {r*CH:.4g}h{(b-a)*CW:.4g}'
        if d: cellsvg += f'<path class="q{q}" d="{d}"/>'
    top = BASE+rise-8
    st = ''.join(f'<text x="{CX-6.6:g}" y="{r*CH+6.3:.1f}" textLength="13.2"><tspan class="l1">|</tspan><tspan class="l2">#</tspan><tspan class="l1">|</tspan></text>' for r in range(int(top/CH)+1, WR+1))
    if not byrow: return st+cellsvg+rows(up, names), rows(rf, rk, True)
    lean = lambda r: 26*(max(0, WATER-r*CH)/300)**1.15+5      # the top travels furthest, like a real stem
    one = ''
    for r in range(WR+1):
        line = np.full((R, C), ' '); line[r] = up[r]; d = ''
        for q in range(len(pal)):
            e = np.flatnonzero(np.diff(np.r_[0, (k[r] == q)&(up[r] != ' '), 0]))
            if len(e): d += f'<path class="q{q}" d="'+''.join(f'M{a*CW:.4g} {r*CH:.4g}h{(b-a)*CW:.4g}' for a, b in zip(e[::2], e[1::2]))+'"/>'
        stalk = f'<text x="{CX-6.6:g}" y="{r*CH+6.3:.1f}" textLength="13.2"><tspan class="l1">|</tspan><tspan class="l2">#</tspan><tspan class="l1">|</tspan></text>' if r > int(top/CH) else ''
        if d or stalk: one += f'<g class="sw" style="--a:{lean(r):.1f}px">{stalk}{d}{rows(line, names)}</g>'
    ref = ''
    for d in range(R-WR-1):
        r = WR+1+d; line = np.full((R, C), ' '); line[r] = rf[r]; ref += f'<g class="sw" style="--a:{lean(WR-2-int(d*2.7)):.1f}px">{rows(line, rk, True)}</g>'
    return one, ref

X, Y = np.meshgrid(np.arange(C)*CW+2.2, np.arange(R)*CH+3.8)
PADS = ((178, 420, 104, 20, .4), (838, 416, 98, 19, 2.7), (690, 470, 82, 16, -.5), (330, 474, 70, 13, 2.8), (52, 470, 58, 13, .2), (948, 466, 56, 12, 2.9))
def pad(p):
    x0, y0, rx, ry, n = p; dx, dy = (X-x0)/rx, (Y-y0)/ry; q = np.hypot(dx, dy); th = np.arctan2(dy, dx)
    on = (q < 1)&~((abs((th-n+np.pi) % (2*np.pi)-np.pi) < .2)&(q > .12)); ray = abs((th*9/np.pi) % 2-1) < .2
    ch = np.where(on, np.where(q > .8, '#', np.where(ray, '=', '%')), ' ')
    return on, rows(ch, np.where(q > .8, 'l2', np.where(ray, 'l1', 'l0')).astype(object))
def water(ph, block):
    """Rings spreading out from the stem, with small wind waves on top."""
    dx, dy = X-CX, (Y-WATER-14)*4.6; r = np.hypot(dx, dy); depth = np.clip((Y-WATER)/(H-WATER), 0, 1)
    ring = np.cos(r/17-ph)*np.exp(-r/330); wind = .42*np.sin(X/23+Y*1.9+ph)*np.sin(X/61-Y*.7)
    v = ring+wind; ch = np.full((R, C), ' '); k = np.full((R, C), 'r0', dtype=object)
    on = (np.arange(R)[:, None] > WR)&~block
    ch[(v > .20)&on] = '-'; ch[(v > .38)&on] = '~'; ch[(v > .60)&on] = '='
    k[v > .38] = 'r1'; k[v > .60] = 'r2'
    return rows(ch, k)

if __name__ == '__main__':
    fps = (RISE+BLOOM)/FRAMES; cells = []; rises = []
    for i in range(FRAMES+1):
        sec = i*fps; rises.append(300*(1-ease(sec/RISE))); cells.append(render(np.clip((sec-RISE*.8)/(BLOOM+RISE*.2), 0, 1), rises[-1]))
    sm = np.concatenate([tint(l, q)[c > .3] for c, l, q in cells[::8]+[cells[-1]]*3]); pal = np.vstack([palette(sm[::3], 12), rgb('#ffc63d'), rgb('#b8791f'), rgb('#ffeeb8')])
    names = [flower(c, pal, r) for c, r in zip(cells, rises)]; names[-1] = flower(cells[-1], pal, 0, True)
    pads = [pad(p) for p in PADS]; block = np.any([p[0] for p in pads], 0)
    NW = 14; WT = 3.4; T = FRAMES*fps
    css = "text{font:700 7.3px ui-monospace,SFMono-Regular,Menlo,Consolas,'DejaVu Sans Mono',monospace;white-space:pre}"
    css += ''.join('.p%d{fill:#%02x%02x%02x}' % (i, *(np.clip(c*1.08+.04, 0, 1)*255).astype(int)) for i, c in enumerate(pal))
    css += f'path{{fill:none;stroke-width:{CH+.3:g};transform:translateY({CH/2:g}px)}}'+''.join('.q%d{stroke:#%02x%02x%02x}' % (i, *(np.clip(c*np.array([.60, .47, .53]), 0, 1)*255).astype(int)) for i, c in enumerate(pal))
    css += ".l0{fill:#1f5a45}.l1{fill:#3c8a66}.l2{fill:#6dbb8b}.r0{fill:#1d4a4c}.r1{fill:#2f6e6e}.r2{fill:#5fa3a0}"
    css += f".ref{{opacity:.55}}"
    a = ''
    a += "@keyframes s0{to{transform:translateX(var(--a))}}@keyframes s1{from{transform:translateX(var(--a))}to{transform:translateX(calc(var(--a)*-1))}}"
    a += f".sw{{animation:s0 {SWAY*.7:.2f}s ease-in-out {T:.2f}s forwards,s1 {SWAY}s ease-in-out {T+SWAY*.7:.2f}s infinite alternate}}"
    a += "@keyframes o{from{transform:translateX(-5px)}to{transform:translateX(5px)}}"+''.join(f".w{i}{{animation:o 1.7s ease-in-out {-i*.43:.2f}s infinite alternate}}" for i in range(8))
    a += "@keyframes b{to{transform:translateY(2.5px)}}"+''.join(f".b{i}{{animation:b {2.3+i*.23:.2f}s ease-in-out {-i*.9:.1f}s infinite alternate}}" for i in range(len(PADS)))
    css += '@media(prefers-reduced-motion:reduce){.i,.w{display:none!important}.end,.w.v0{display:inline!important}}'
    css += "@media(prefers-reduced-motion:no-preference){"+a+"}"
    fr = lambda q: ''.join(f'<g class="i" display="none"><set attributeName="display" to="inline" begin="{i*fps:.3f}s" dur="{fps:.3f}s"/>{n[q]}</g>' for i, n in enumerate(names[:-1]))+f'<g class="end"><set attributeName="display" to="none" begin="0s" dur="{T:.3f}s"/>{names[-1][q]}</g>'
    body = f'<defs><radialGradient id="g" cx=".5" cy=".46" r=".5"><stop offset="0" stop-color="#1c4a48"/><stop offset="1" stop-color="{BG}"/></radialGradient><clipPath id="c"><rect width="{W}" height="{H}" rx="10"/></clipPath></defs><g clip-path="url(#c)"><rect width="{W}" height="{H}" fill="url(#g)"/>'
    body += ''.join(f'<g class="w v{i}" display="{"none" if i else "inline"}"><animate attributeName="display" values="{";".join("inline" if q == i else "none" for q in range(NW))}" calcMode="discrete" dur="{WT}s" repeatCount="indefinite"/>{water(2*np.pi*i/NW, block)}</g>' for i in range(NW))
    body += f'<g class="ref">{fr(1)}</g>'+''.join(f'<g class="b{i}">{p[1]}</g>' for i, p in enumerate(pads))
    body += f'{fr(0)}</g>'
    os.makedirs('assets', exist_ok=True)
    svg = f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {W} {H}" role="img" aria-label="An ASCII lotus rises from a pond, blooms and sways."><style>{css}</style>{body}</svg>'
    open('assets/lotus.svg', 'w').write(svg); print(len(svg)//1024, 'KB', svg.count('<tspan'), 'spans')
