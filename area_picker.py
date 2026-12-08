"""
area_picker.py - draw rectangles (click and drag) on the thermal image
instead of clicking single points.

  Maximum area   -> hottest value inside the rectangle
  Minimum area A -> hottest value inside the rectangle (IR Reporter rule)
  Minimum area B -> optional second reference, the higher one is used

Moving pointer: a small custom picture widget (plain HTML/JS, written to a
temp folder at start-up) shows a crosshair that follows the mouse, the
temperature under it, and while dragging a live box with the hottest pixel
inside it. If it cannot load, tick "Simple selection mode" to use the
standard click widget instead.

Enhanced view (display only): redraws the picture from the temperature map
with an adjustable range so wires and clamps are easier to tell apart.
It never changes the readings.

Requires:  streamlit-image-coordinates >= 0.2.0   (click_and_drag support)
           e.g. in requirements.txt:  streamlit-image-coordinates>=0.2.0

Usage in Appcure.py (same return value as render_point_picker):

    from area_picker import render_area_picker
    result = render_area_picker(image, file_key=file_key)
"""

import base64
import os
import tempfile

import cv2
import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from streamlit_image_coordinates import streamlit_image_coordinates

from thermal_core import analyze_thermal_image, analyze_with_manual_bar

DISPLAY_WIDTH = 700
MAX_PERCENTILE = 100    # absolute hottest pixel in the box (matches OEM)
MIN_BOX = 8             # a plain click becomes a box of +/- this many px
MIN_VALID_PIXELS = 10   # fewer valid pixels in the box -> ask to redraw
EDGE_MARGIN = 1.0       # deg C from the colour-scale limits


_CANVAS_HTML = r"""<!doctype html>
<html><head><meta charset="utf-8">
<style>
html,body{margin:0;padding:0;background:transparent;overflow:hidden}
canvas{display:block;touch-action:none;cursor:crosshair}
</style></head>
<body><canvas id="c"></canvas>
<script>
(function(){
var cv=document.getElementById("c"), ctx=cv.getContext("2d");
var args=null, img=new Image(), imgReady=false, imgSrc="", tempsSrc=null;
var W=0,H=0,dpr=window.devicePixelRatio||1;
var temps=null, tw=0, th=0;
var hover=null, dragStart=null, dragNow=null, seq=0, raf=0;

function send(type,data){
  window.parent.postMessage(Object.assign({isStreamlitMessage:true,type:type},data),"*");
}
function decodeTemps(b64){
  var bin=atob(b64), n=bin.length, u=new Uint8Array(n);
  for(var i=0;i<n;i++) u[i]=bin.charCodeAt(i);
  return new Int16Array(u.buffer);
}
function pos(e){
  var r=cv.getBoundingClientRect();
  return {x:(e.clientX-r.left)*W/r.width, y:(e.clientY-r.top)*H/r.height};
}
function tempAt(x,y){
  if(!temps) return null;
  var ix=Math.floor(x*tw/W), iy=Math.floor(y*th/H);
  if(ix<0||iy<0||ix>=tw||iy>=th) return null;
  var v=temps[iy*tw+ix];
  return v===-32768?null:v/10;
}
function hottest(x1,y1,x2,y2){
  if(!temps) return null;
  var a=Math.max(0,Math.floor(Math.min(x1,x2)*tw/W)), b=Math.min(tw-1,Math.floor(Math.max(x1,x2)*tw/W));
  var c=Math.max(0,Math.floor(Math.min(y1,y2)*th/H)), d=Math.min(th-1,Math.floor(Math.max(y1,y2)*th/H));
  var best=-32768,bx=-1,by=-1;
  for(var yy=c;yy<=d;yy++){
    var row=yy*tw;
    for(var xx=a;xx<=b;xx++){
      var v=temps[row+xx];
      if(v>best){best=v;bx=xx;by=yy;}
    }
  }
  if(bx<0||best===-32768) return null;
  return {t:best/10, x:(bx+0.5)*W/tw, y:(by+0.5)*H/th};
}
function label(text,x,y,col){
  ctx.font="bold 13px sans-serif";
  var w=ctx.measureText(text).width+10, h=20;
  var lx=Math.min(Math.max(2,x+16),W-w-2), ly=Math.min(Math.max(h+2,y-14),H-4);
  ctx.fillStyle="rgba(0,0,0,0.78)"; ctx.fillRect(lx,ly-h+4,w,h);
  ctx.fillStyle=col; ctx.fillText(text,lx+5,ly-1);
}
function ring(x,y,col){
  ctx.lineWidth=4; ctx.strokeStyle="#000"; ctx.beginPath(); ctx.arc(x,y,10,0,6.2832); ctx.stroke();
  ctx.lineWidth=2; ctx.strokeStyle="#fff"; ctx.beginPath(); ctx.arc(x,y,10,0,6.2832); ctx.stroke();
  ctx.lineWidth=2; ctx.strokeStyle=col;
  ctx.beginPath(); ctx.moveTo(x-7,y); ctx.lineTo(x+7,y); ctx.moveTo(x,y-7); ctx.lineTo(x,y+7); ctx.stroke();
}
function draw(){
  raf=0;
  ctx.setTransform(dpr,0,0,dpr,0,0);
  ctx.clearRect(0,0,W,H);
  if(imgReady) ctx.drawImage(img,0,0,W,H);
  if(!args) return;
  var col=args.color||"#ff2828", lab=args.label||"";
  if(dragStart&&dragNow){
    var x=Math.min(dragStart.x,dragNow.x), y=Math.min(dragStart.y,dragNow.y);
    var w=Math.abs(dragNow.x-dragStart.x), h=Math.abs(dragNow.y-dragStart.y);
    // dim everything outside the selection so the chosen area stands out
    ctx.fillStyle="rgba(0,0,0,0.45)";
    ctx.fillRect(0,0,W,y); ctx.fillRect(0,y+h,W,H-y-h);
    ctx.fillRect(0,y,x,h); ctx.fillRect(x+w,y,W-x-w,h);
    // tint inside + thick solid border (black edge, colour line)
    ctx.globalAlpha=0.22; ctx.fillStyle=col; ctx.fillRect(x,y,w,h); ctx.globalAlpha=1;
    ctx.lineWidth=6; ctx.strokeStyle="#000"; ctx.strokeRect(x,y,w,h);
    ctx.lineWidth=3; ctx.strokeStyle=col; ctx.strokeRect(x,y,w,h);
    // corner handles
    var cs=[[x,y],[x+w,y],[x,y+h],[x+w,y+h]];
    for(var i=0;i<4;i++){
      ctx.fillStyle="#000"; ctx.fillRect(cs[i][0]-6,cs[i][1]-6,12,12);
      ctx.fillStyle="#fff"; ctx.fillRect(cs[i][0]-4,cs[i][1]-4,8,8);
    }
    // start point marker
    ring(dragStart.x,dragStart.y,col);
    var hs=hottest(dragStart.x,dragStart.y,dragNow.x,dragNow.y);
    var ow=temps?Math.round(w*tw/W):Math.round(w), oh=temps?Math.round(h*th/H):Math.round(h);
    var txt=lab+" box "+ow+"x"+oh+" px";
    if(hs){ ring(hs.x,hs.y,col); txt+="  hottest "+hs.t.toFixed(1)+" \u00b0C"; }
    label(txt,x+w,y,col);
  } else if(hover){
    ctx.lineWidth=3; ctx.strokeStyle="rgba(0,0,0,0.55)";
    ctx.beginPath(); ctx.moveTo(0,hover.y); ctx.lineTo(W,hover.y); ctx.moveTo(hover.x,0); ctx.lineTo(hover.x,H); ctx.stroke();
    ctx.lineWidth=1; ctx.strokeStyle=col;
    ctx.beginPath(); ctx.moveTo(0,hover.y); ctx.lineTo(W,hover.y); ctx.moveTo(hover.x,0); ctx.lineTo(hover.x,H); ctx.stroke();
    ring(hover.x,hover.y,col);
    var t=tempAt(hover.x,hover.y);
    label(lab+(t===null?"":"  "+t.toFixed(1)+" \u00b0C"),hover.x,hover.y,col);
  }
}
function schedule(){ if(!raf) raf=requestAnimationFrame(draw); }

cv.addEventListener("pointerdown",function(e){
  cv.setPointerCapture(e.pointerId);
  dragStart=pos(e); dragNow=dragStart; hover=dragStart; schedule();
});
cv.addEventListener("pointermove",function(e){
  hover=pos(e); if(dragStart) dragNow=hover; schedule();
});
cv.addEventListener("pointerup",function(e){
  if(!dragStart) return;
  var p=pos(e), s=dragStart;
  dragStart=null; dragNow=null; hover=p;
  seq+=1;
  send("streamlit:setComponentValue",{dataType:"json",value:{
    x1:Math.round(s.x*10)/10, y1:Math.round(s.y*10)/10,
    x2:Math.round(p.x*10)/10, y2:Math.round(p.y*10)/10,
    width:W, height:H, t:Date.now()+"-"+seq}});
  schedule();
});
cv.addEventListener("pointercancel",function(){ dragStart=null; dragNow=null; schedule(); });
cv.addEventListener("pointerleave",function(){ if(!dragStart){ hover=null; schedule(); } });

function onRender(a){
  args=a; W=a.w; H=a.h;
  cv.width=Math.round(W*dpr); cv.height=Math.round(H*dpr);
  cv.style.width=W+"px"; cv.style.height=H+"px";
  if(a.temps!==tempsSrc){
    tempsSrc=a.temps; temps=a.temps?decodeTemps(a.temps):null; tw=a.tw||0; th=a.th||0;
  }
  if(a.img!==imgSrc){
    imgSrc=a.img; imgReady=false;
    img.onload=function(){imgReady=true; draw();};
    img.src=a.img;
  } else { draw(); }
  send("streamlit:setFrameHeight",{height:H+2});
}
window.addEventListener("message",function(e){
  if(e.data&&e.data.type==="streamlit:render") onRender(e.data.args||{});
});
send("streamlit:componentReady",{apiVersion:1});
})();
</script></body></html>
"""


def _make_canvas_component():
    """Write the widget to a temp folder and register it (None on failure)."""
    try:
        folder = os.path.join(tempfile.gettempdir(), "area_canvas_fe_v1")
        os.makedirs(folder, exist_ok=True)
        target = os.path.join(folder, "index.html")
        current = None
        if os.path.exists(target):
            with open(target, encoding="utf-8") as fh:
                current = fh.read()
        if current != _CANVAS_HTML:
            with open(target, "w", encoding="utf-8") as fh:
                fh.write(_CANVAS_HTML)
        return components.declare_component("area_canvas", path=folder)
    except Exception:
        return None


_CANVAS = _make_canvas_component()


def _jpeg_data_url(rgb):
    """RGB array -> data URL for the widget."""
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR),
        [int(cv2.IMWRITE_JPEG_QUALITY), 93],
    )
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def _temps_payload(tmap):
    """Temperature map -> (base64 int16 x10, width, height) for the widget."""
    if tmap is None:
        return "", 0, 0
    q = np.where(np.isnan(tmap), -32768,
                 np.clip(np.round(tmap * 10), -32767, 32767)).astype("<i2")
    return base64.b64encode(q.tobytes()).decode(), q.shape[1], q.shape[0]


def area_temperature(tmap, box, mode="max"):
    """Temperature inside box=(x1, y1, x2, y2) in tmap pixel coordinates.

    mode="max":    MAX_PERCENTILE of the valid pixels (hottest in the area)
    mode="median": median of the valid pixels
    Returns None when the box holds too few palette-matched pixels
    (for example it only covers text).
    """
    h, w = tmap.shape[:2]
    x1, y1, x2, y2 = box
    x1, x2 = sorted((max(0, int(x1)), min(w, int(x2))))
    y1, y2 = sorted((max(0, int(y1)), min(h, int(y2))))
    win = tmap[y1:y2, x1:x2]
    v = win[~np.isnan(win)]
    if v.size < MIN_VALID_PIXELS:
        return None
    if mode == "max":
        return float(np.percentile(v, MAX_PERCENTILE))
    return float(np.median(v))


def area_hotspot(tmap, box):
    """(x, y, temperature) of the hottest pixel inside box, or None."""
    h, w = tmap.shape[:2]
    x1, y1, x2, y2 = box
    x1, x2 = sorted((max(0, int(x1)), min(w, int(x2))))
    y1, y2 = sorted((max(0, int(y1)), min(h, int(y2))))
    win = tmap[y1:y2, x1:x2]
    if win.size == 0 or np.isnan(win).all():
        return None
    iy, ix = np.unravel_index(np.nanargmax(win), win.shape)
    return x1 + int(ix), y1 + int(iy), float(win[iy, ix])


def _draw_pointer(img, x, y, colour, text):
    """Visible pointer: ring + cross at (x, y) with the temperature."""
    H, W = img.shape[:2]
    cv2.circle(img, (x, y), 10, (0, 0, 0), 4)
    cv2.circle(img, (x, y), 10, (255, 255, 255), 2)
    cv2.drawMarker(img, (x, y), colour, cv2.MARKER_CROSS, 14, 2)
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
    tx = min(max(2, x + 14), W - tw - 2)
    ty = min(max(th + 2, y - 12), H - 4)
    cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (0, 0, 0), 4)
    cv2.putText(img, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                colour, 2)


def enhanced_view(rgb, tmap, lo, hi):
    """Display only: recolour the picture from the temperature map.

    Pixels that have a temperature are recoloured with the chosen range.
    With the colour method, text, the colour bar and camera markers (NaN
    in tmap) keep their original pixels. With embedded radiometric data
    every pixel has a temperature, so the whole picture is redrawn
    cleanly. The readings are NOT taken from this picture.
    """
    norm = np.clip((tmap - lo) / (hi - lo), 0, 1)
    u8 = (np.nan_to_num(norm) * 255).astype(np.uint8)
    col = cv2.cvtColor(
        cv2.applyColorMap(u8, cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB
    )
    out = rgb.copy()
    valid = ~np.isnan(tmap)
    out[valid] = col[valid]
    return out


def _empty():
    return {"max": None, "minA": None, "minB": None,
            "barTop": None, "barBot": None, "last": None}


def _to_box(click, W, H):
    """Convert a component result (display pixels) to an original-pixel box."""
    s = W / click["width"]
    if "x1" in click:
        x1, y1, x2, y2 = (click["x1"], click["y1"],
                          click["x2"], click["y2"])
    else:  # plain click from an older component version
        x1 = x2 = click["x"]
        y1 = y2 = click["y"]
    x1, x2 = sorted((x1 * s, x2 * s))
    y1, y2 = sorted((y1 * s, y2 * s))
    if (x2 - x1) < 4 and (y2 - y1) < 4:  # click, not a drag
        x1, x2 = x1 - MIN_BOX, x2 + MIN_BOX
        y1, y2 = y1 - MIN_BOX, y2 + MIN_BOX
    return (max(0, int(x1)), max(0, int(y1)),
            min(W, int(x2)), min(H, int(y2)))


def render_area_picker(pil_image, file_key, raw_bytes=None):
    ss = st.session_state
    k = f"ap_{file_key}"
    ss.setdefault(k, _empty())
    pts = ss[k]

    # Temperature map is computed once per image
    if f"{k}_res" not in ss:
        with st.spinner("Reading colour scale..."):
            ss[f"{k}_res"] = analyze_thermal_image(pil_image, raw_bytes)
    res = ss[f"{k}_res"]
    tmap = res.get("_tmap")

    manual = tmap is None
    override = False
    if manual:
        st.warning(
            "The colour bar was not detected automatically. Enter the "
            "scale limits shown on the image, then click the middle of "
            "the colour bar at its TOP end and BOTTOM end."
        )
        m1, m2 = st.columns(2)
        txt_max = m1.text_input("Scale top (max) °C", key=f"{k}_smax")
        txt_min = m2.text_input("Scale bottom (min) °C", key=f"{k}_smin")
        try:
            sc_max, sc_min = float(txt_max), float(txt_min)
        except ValueError:
            sc_max = sc_min = None
    else:
        for w_ in res["warnings"]:
            st.warning(w_)
        st.caption(
            f"Scale read: {res['min']} to {res['max']} °C "
            f"({res['source']})"
        )
        # With real embedded temperatures there is no colour scale to fix
        override = (
            False if res.get("raw") else st.checkbox(
                "Enter the colour-scale limits manually "
                "(if the read scale is wrong)",
                key=f"{k}_override",
            )
        )
        if override:
            o1, o2 = st.columns(2)
            ov_max = o1.number_input(
                "Scale top (max) °C", value=float(res["max"]),
                step=0.1, format="%.1f", key=f"{k}_ov_max",
            )
            ov_min = o2.number_input(
                "Scale bottom (min) °C", value=float(res["min"]),
                step=0.1, format="%.1f", key=f"{k}_ov_min",
            )
            if ov_max <= ov_min:
                st.error("Scale top must be higher than scale bottom.")
                override = False
            else:
                # Colour -> temperature is linear between the scale limits,
                # so move the detected map onto the typed limits.
                span = float(res["max"]) - float(res["min"])
                if span > 0:
                    tmap = (
                        ov_min
                        + (tmap - float(res["min"]))
                        * ((ov_max - ov_min) / span)
                    )

    target = st.radio(
        "Draw on the image (click and drag) to set:",
        ["Maximum area", "Minimum area A", "Minimum area B (optional)"]
        + (["Scale bar TOP", "Scale bar BOTTOM"] if manual else []),
        horizontal=True,
        key=f"{k}_target",
    )
    key_of = {
        "Maximum area": "max",
        "Minimum area A": "minA",
        "Minimum area B (optional)": "minB",
        "Scale bar TOP": "barTop",
        "Scale bar BOTTOM": "barBot",
    }[target]

    rgb = np.array(pil_image.convert("RGB"))
    H, W = rgb.shape[:2]
    scale = DISPLAY_WIDTH / W
    view = rgb
    if tmap is not None and np.isfinite(tmap).any():
        if st.checkbox(
            "Enhanced view (display only, readings unchanged)",
            key=f"{k}_enh",
        ):
            t0, t1 = float(np.nanmin(tmap)), float(np.nanmax(tmap))
            if t1 > t0:
                lo, hi = st.slider(
                    "Display range °C", t0, t1, (t0, t1),
                    step=0.1, key=f"{k}_rng",
                )
                if hi > lo:
                    view = enhanced_view(rgb, tmap, lo, hi)
    disp = cv2.resize(view, (DISPLAY_WIDTH, int(H * scale)))
    colours = {"max": (255, 40, 40), "minA": (40, 160, 255),
               "minB": (40, 255, 160),
               "barTop": (255, 220, 0), "barBot": (255, 220, 0)}
    labels = {"max": "MAX", "minA": "MIN A", "minB": "MIN B",
              "barTop": "BAR TOP", "barBot": "BAR BOTTOM"}

    for name, p in pts.items():
        if name == "last" or p is None:
            continue
        if name in ("barTop", "barBot"):  # still single points
            cx, cy = int(p[0] * scale), int(p[1] * scale)
            cv2.drawMarker(disp, (cx, cy), colours[name],
                           cv2.MARKER_CROSS, 22, 2)
            cv2.putText(disp, labels[name], (cx + 10, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colours[name], 2)
        else:
            x1, y1, x2, y2 = [int(v * scale) for v in p]
            cv2.rectangle(disp, (x1, y1), (x2, y2), colours[name], 2)
            cv2.putText(disp, labels[name], (x1 + 4, max(14, y1 - 6)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, colours[name], 2)

    # Pointer on the hottest pixel read inside each box, with its value
    if tmap is not None:
        shown = False
        for name in ("max", "minA", "minB"):
            box = pts.get(name)
            if box is None:
                continue
            hs = area_hotspot(tmap, box)
            if hs is None:
                continue
            hx, hy, hv = hs
            _draw_pointer(disp, int(hx * scale), int(hy * scale),
                          colours[name], f"{hv:.1f}")
            shown = True
        if shown:
            st.caption("The ring marks the hottest pixel read inside each "
                       "box, with its temperature.")

    gen = ss.setdefault(f"{k}_gen", 0)  # new key after "Clear areas"
    use_basic = st.checkbox(
        "Simple selection mode (use this if the picture does not load)",
        key=f"{k}_basic",
    )
    if _CANVAS is None or use_basic:
        click = streamlit_image_coordinates(
            disp, key=f"{k}_img{gen}", click_and_drag=True
        )
    else:
        t_b64, t_w, t_h = _temps_payload(tmap)
        click = _CANVAS(
            img=_jpeg_data_url(disp), w=int(disp.shape[1]),
            h=int(disp.shape[0]), label=labels[key_of],
            color="#%02x%02x%02x" % colours[key_of],
            temps=t_b64, tw=t_w, th=t_h,
            key=f"{k}_cv{gen}", default=None,
        )

    # Process a NEW selection only (the component repeats the last value)
    if click and click != pts["last"]:
        pts["last"] = click
        if key_of in ("barTop", "barBot"):
            s = W / click["width"]
            cx = click.get("x1", click.get("x"))
            cy = click.get("y1", click.get("y"))
            pts[key_of] = (int(cx * s), int(cy * s))
        else:
            pts[key_of] = _to_box(click, W, H)
        st.rerun()

    col1, col2 = st.columns(2)
    if col2.button("Clear areas", key=f"{k}_clear"):
        ss[k] = _empty()
        ss[f"{k}_gen"] = ss.get(f"{k}_gen", 0) + 1
        st.rerun()

    if manual:
        if sc_max is None or pts["barTop"] is None or pts["barBot"] is None:
            st.info("Enter scale limits and click the bar TOP and BOTTOM.")
            return None
        ck = (pts["barTop"], pts["barBot"], sc_max, sc_min)
        if ss.get(f"{k}_mkey") != ck:
            ss[f"{k}_mkey"] = ck
            ss[f"{k}_mres"] = analyze_with_manual_bar(
                pil_image, pts["barTop"], pts["barBot"], sc_max, sc_min
            )
        mres = ss.get(f"{k}_mres")
        if not mres:
            st.error("Bar points or scale limits are not valid.")
            return None
        tmap = mres["_tmap"]
        scale_lo, scale_hi = sc_min, sc_max
    elif override:
        scale_lo, scale_hi = ov_min, ov_max
    else:
        scale_lo, scale_hi = res["min"], res["max"]

    if pts["max"] is None or pts["minA"] is None:
        st.info("Draw a Maximum area and at least Minimum area A.")
        return None

    # Every area uses the HOTTEST value inside it (IR Reporter rule).
    t_max = area_temperature(tmap, pts["max"], "max")
    t_a = area_temperature(tmap, pts["minA"], "max")
    t_b = (area_temperature(tmap, pts["minB"], "max")
           if pts["minB"] else None)

    if t_max is None or t_a is None or (pts["minB"] and t_b is None):
        st.error(
            "A selected area is mostly text or does not match the colour "
            "scale. Draw it again over the image."
        )
        return None

    t_min = max(v for v in (t_a, t_b) if v is not None)  # higher of A / B
    delta = round(t_max - t_min, 1)

    c1, c2, c3 = st.columns(3)
    c1.metric("Maximum °C", f"{t_max:.1f}")
    c2.metric("Minimum °C", f"{t_min:.1f}")
    c3.metric("Difference °C", f"{delta:.1f}")
    if t_b is not None:
        st.caption(f"Min A = {t_a:.1f} °C, Min B = {t_b:.1f} °C "
                   "(the higher one is used)")

    # Warnings shown while the user is still adjusting the areas
    if t_min < -5 or delta > 40:
        st.warning(
            "The Minimum looks like cold background. Draw Minimum area A "
            "over a healthy wire."
        )
    if (not res.get("raw")
            and scale_lo is not None and scale_hi is not None
            and (t_max >= scale_hi - EDGE_MARGIN
                 or t_min <= scale_lo + EDGE_MARGIN)):
        st.warning(
            f"A reading is at the edge of the colour scale "
            f"({scale_lo} to {scale_hi} °C) and is not reliable. "
            "Verify in IR Reporter."
        )

    return {"max": round(t_max, 1), "min": round(t_min, 1), "delta": delta,
            "scale_min": scale_lo, "scale_max": scale_hi,
            "raw": bool(res.get("raw")),
            "source": ("User-selected areas (embedded radiometric data)"
                       if res.get("raw")
                       else "User-selected areas (manual colour scale)"
                       if (not manual and override)
                       else "User-selected areas (colour-scale mapped)")}
