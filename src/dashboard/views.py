"""Draw the photo and the bird's-eye view. Colours and numbers mean the same in both."""
from pathlib import Path

import numpy as np
import plotly.graph_objects as go
from PIL import Image, ImageDraw, ImageEnhance, ImageFont

from src.dashboard.data import MAX_RANGE, corners, pixels_in, to_car_frame

PANEL, TEXT, SOFT, GRID = "#131a22", "#eef2f6", "#9aa8b6", "#26313d"
STATUS = {
    "found": {"label": "Found", "colour": "#00c2a0", "dash": "solid"},
    "missed": {"label": "Missed", "colour": "#ff6b6b", "dash": "dot"},
    "false": {"label": "False alarm", "colour": "#f2b01e", "dash": "dash"},
}
LIDAR, RADAR, WEDGE = "#5f7488", "#b49bff", "rgba(51,140,237,0.13)"
FONT = Path(__file__).parent / "static" / "Figtree.ttf"

# Corner numbers from the devkit: 0-3 front face, 4-7 back face.
EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]


def font(size):
    chosen = ImageFont.truetype(str(FONT), size)
    chosen.set_variation_by_axes([700])
    return chosen


def draw_dashed(draw, start, end, colour, width):
    start, end = np.array(start), np.array(end)
    pieces = max(int(np.linalg.norm(end - start) // 9), 1)
    for i in range(0, pieces, 2):
        a = start + (end - start) * i / pieces
        b = start + (end - start) * min(i + 1, pieces) / pieces
        draw.line([tuple(a), tuple(b)], fill=colour, width=width)


def photo_view(nusc, sample, camera, objects, chosen, camera_works):
    """The photo with a numbered 3D box around every object."""
    image = Image.open(nusc.get_sample_data_path(sample["data"][camera])).convert("RGB")
    if not camera_works:
        image = ImageEnhance.Brightness(image.convert("L").convert("RGB")).enhance(0.45)
    draw = ImageDraw.Draw(image)

    for item in reversed(objects):  # nearest last, so it is on top
        pixels = pixels_in(nusc, sample, camera, item["box"])
        if pixels is None:
            continue
        colour, is_chosen = STATUS[item["status"]]["colour"], item["number"] == chosen
        points = [tuple(p) for p in pixels.T]
        for a, b in EDGES:
            if item["status"] == "found":
                draw.line([points[a], points[b]], fill=colour, width=6 if is_chosen else 3)
            else:
                draw_dashed(draw, points[a], points[b], colour, 6 if is_chosen else 3)

        near = np.ptp(pixels[0]) > 60 or is_chosen  # name only what is big enough to read
        text = f"{item['number']} {item['name']}" if near else str(item["number"])
        size = font(26 if near else 20)
        x, y = pixels[0].min(), max(pixels[1].min() - size.size - 12, 0)
        left, top, right, bottom = draw.textbbox((x + 6, y + 3), text, font=size)
        draw.rounded_rectangle([left - 6, top - 4, right + 6, bottom + 4], 5,
                               fill="white" if is_chosen else colour)
        draw.text((x + 6, y + 3), text, font=size, fill="#0c1117")
    return image


def close_up(nusc, sample, camera, box):
    """Cut the object out of the photo, with some space around it."""
    pixels = pixels_in(nusc, sample, camera, box)
    image = Image.open(nusc.get_sample_data_path(sample["data"][camera])).convert("RGB")
    (left, top), (right, bottom) = pixels.min(axis=1), pixels.max(axis=1)
    middle_x, middle_y = (left + right) / 2, (top + bottom) / 2
    half = max(right - left, (bottom - top) * 1.4, 90) * 0.7
    crop = image.crop((int(middle_x - half), int(middle_y - half * 0.7),
                       int(middle_x + half), int(middle_y + half * 0.7)))
    return crop.resize((560, 392), Image.LANCZOS)


def screen(points):
    """Car frame (forward, left) to screen (right, up), so our car always drives up."""
    return -points[:, 1], points[:, 0]


def outline(objects, pose):
    """Join the outlines of many boxes into one line with gaps."""
    x, y = [], []
    for item in objects:
        across, ahead = screen(to_car_frame(corners(item["box"])[:2, [2, 3, 7, 6, 2]].T, pose))
        x += [*across, None]
        y += [*ahead, None]
    return x, y


def birds_eye_view(pose, objects, chosen, lidar, radar_xy, wedge, cameras, reach, arrows):
    """A map seen from straight above. Objects in the photo carry the same number as there."""
    fig = go.Figure()
    shape = {"type": "circle", "xref": "x", "yref": "y", "layer": "below", "line": {"color": GRID, "width": 1}}
    for ring in range(10, MAX_RANGE + 1, 10):
        fig.add_shape(**shape, x0=-ring, x1=ring, y0=-ring, y1=ring)
        if ring < reach:
            fig.add_annotation(x=ring * 0.71, y=-ring * 0.71, text=f"{ring} m", showarrow=False,
                               font={"size": 11, "color": SOFT}, bgcolor=PANEL)

    x, y = screen(wedge)
    fig.add_scatter(x=x, y=y, mode="lines", fill="toself", fillcolor=WEDGE, hoverinfo="skip",
                    line={"color": "#338ced", "width": 1}, showlegend=False)
    if lidar is not None:
        x, y = screen(lidar)
        fig.add_scattergl(x=x, y=y, mode="markers", hoverinfo="skip", showlegend=False,
                          marker={"size": 2.5, "color": LIDAR})
    if radar_xy is not None:
        x, y = screen(to_car_frame(radar_xy, pose))
        fig.add_scattergl(x=x, y=y, mode="markers", hoverinfo="skip", showlegend=False,
                          marker={"size": 5, "color": RADAR, "symbol": "diamond", "opacity": 0.75})

    for status, look in STATUS.items():
        x, y = outline([o for o in objects if o["status"] == status], pose)
        red, green, blue = (int(look["colour"][i:i + 2], 16) for i in (1, 3, 5))
        fig.add_scatter(x=x, y=y, mode="lines", fill="toself", hoverinfo="skip", showlegend=False,
                        fillcolor=f"rgba({red},{green},{blue},0.3)",
                        line={"color": look["colour"], "width": 2, "dash": look["dash"]})

        small = [o for o in objects if o["status"] == status and max(o["box"]["size"][:2]) < 2.6]
        if small:  # people, cones and bikes would be too tiny to see as outlines
            x, y = screen(np.array([o["place"] for o in small]))
            fig.add_scatter(x=x, y=y, mode="markers", hoverinfo="skip", showlegend=False,
                            marker={"size": 9, "color": look["colour"], "line": {"color": PANEL, "width": 1},
                                    "symbol": {"found": "circle", "missed": "x", "false": "triangle-up"}[status]})

    if arrows:
        for item in objects:
            if item["speed"] > 2 and item["status"] != "missed":
                centre = np.array(item["box"]["translation"][:2])
                ends = to_car_frame(np.array([centre, centre + item["box"]["velocity"][:2]]), pose)
                (x0, x1), (y0, y1) = screen(ends)
                fig.add_annotation(x=x1, y=y1, ax=x0, ay=y0, xref="x", yref="y", axref="x", ayref="y",
                                   text="", showarrow=True, arrowhead=2, arrowwidth=2, arrowcolor=TEXT)

    if objects:
        # Nearly invisible discs on top: they carry the hover text and can be clicked.
        x, y = screen(np.array([o["place"] for o in objects]))
        still = {"marker": {"opacity": 0.02}}
        fig.add_scatter(
            x=x, y=y, mode="markers+text", showlegend=False, name="objects",
            marker={"size": 26, "color": "white", "opacity": 0.02}, selected=still, unselected=still,
            customdata=[[o["number"], *o["box"]["translation"][:2], cameras[o["number"]]] for o in objects],
            text=[f"<b>{o['number']}</b>" if o["in_photo"] or o["number"] == chosen else ""
                  for o in objects],
            textfont={"size": 13, "color": TEXT}, textposition="middle right",
            hovertemplate=[f"<b>{o['number']} {o['name']}</b><br>{STATUS[o['status']]['label']}"
                           f"<br>{o['distance']:.0f} m away<br>Click for a close-up<extra></extra>"
                           for o in objects])
        for item in objects:
            if item["number"] == chosen:
                x, y = screen(np.array([item["place"]]))
                fig.add_shape(type="circle", x0=x[0] - 4, x1=x[0] + 4, y0=y[0] - 4, y1=y[0] + 4,
                              line={"color": "white", "width": 3})

    # Our own car, about 4.1 m long and 1.7 m wide, with an arrow for its front.
    fig.add_shape(type="rect", x0=-0.9, x1=0.9, y0=-1.0, y1=3.1, fillcolor="#338ced", line={"width": 0})
    fig.add_annotation(x=0, y=-1.5, text="<b>OUR CAR</b>", showarrow=False, yanchor="top",
                       font={"size": 11, "color": TEXT}, bgcolor="rgba(12,17,23,0.7)")
    edge = reach * 1.06  # just outside the map
    for text, x, y, turn in (("▲ AHEAD", 0, edge, 0), ("▼ BEHIND", 0, -edge, 0),
                             ("LEFT", -edge, 0, -90), ("RIGHT", edge, 0, 90)):
        fig.add_annotation(x=x, y=y, text=f"<b>{text}</b>", showarrow=False, textangle=turn,
                           font={"size": 12, "color": SOFT}, bgcolor=PANEL)

    axis = {"range": [-reach * 1.1, reach * 1.1], "visible": False, "constrain": "domain"}
    fig.update_xaxes(**axis)
    fig.update_yaxes(**axis, scaleanchor="x")
    fig.update_layout(height=560, margin={"l": 0, "r": 0, "t": 0, "b": 0}, paper_bgcolor=PANEL,
                      plot_bgcolor=PANEL, dragmode="pan", clickmode="event+select",
                      hoverlabel={"font": {"size": 14}}, uirevision=str(reach))
    return fig
