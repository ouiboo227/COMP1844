import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

line_coords = {
    "Bakerloo": [
        ("Lambeth North", 51.49866347, -0.111744302),
        ("Waterloo", 51.50305591, -0.113913441),
        ("Embankment", 51.50697942, -0.122572458),
        ("Charing Cross", 51.50815171, -0.126391751),
        ("Piccadilly Circus", 51.50985619, -0.134935758),
        ("Oxford Circus", 51.51556529, -0.141888776),
    ],
    "Central": [
        ("Queensway", 51.51031204, -0.187180337),
        ("Lancaster Gate", 51.51174768, -0.175089753),
        ("Marble Arch", 51.51350824, -0.158279773),
        ("Bond Street", 51.51453479, -0.149371128),
        ("Oxford Circus", 51.51556529, -0.141888776),
        ("Tottenham Court Road", 51.5161239, -0.130638353),
    ],
    "Piccadilly": [
        ("Hyde Park Corner", 51.5029096, -0.15278512),
        ("Green Park", 51.50657737, -0.142083928),
        ("Piccadilly Circus", 51.50985619, -0.134935758),
        ("Leicester Square", 51.51169814, -0.128179332),
        ("Covent Garden", 51.51306252, -0.124383968),
        ("Holborn", 51.5176204, -0.119957251),
    ],
    "Victoria": [
        ("Pimlico", 51.48915783, -0.133902216),
        ("Victoria", 51.49678552, -0.143718708),
        ("Green Park", 51.50657737, -0.142083928),
        ("Oxford Circus", 51.51556529, -0.141888776),
        ("Warren Street", 51.52433468, -0.138253719),
        ("Euston", 51.52810525, -0.132944486),
    ],
}

angles = {
    "Piccadilly": [45, 0, 0, 45, 45],
    "Central":    [45, 45, 0, 0, 0],
    "Victoria":   [90, 90, 45, 45, 45],
    "Bakerloo":   [90, 90, 100, 135, 135],
}
colors = {
    "Piccadilly": "royalblue",
    "Central": "crimson",
    "Victoria": "deepskyblue",
    "Bakerloo": "saddlebrown",
}

def haversine_km(lat1, lon1, lat2, lon2):
    R = 6371.0
    lat1, lon1, lat2, lon2 = np.radians([lat1, lon1, lat2, lon2])
    dlat, dlon = lat2 - lat1, lon2 - lon1
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    return 2 * R * np.arcsin(np.sqrt(a))

raw_lengths_km = {}
all_km = []
for line, seq in line_coords.items():
    segs = []
    for i in range(len(seq) - 1):
        _, la1, lo1 = seq[i]
        _, la2, lo2 = seq[i + 1]
        d = haversine_km(la1, lo1, la2, lo2)
        segs.append(d); all_km.append(d)
    raw_lengths_km[line] = np.array(segs, dtype=float)

BASE = 1000.0
median_km = float(np.median(all_km))
km_to_units = BASE / median_km if median_km > 0 else 1.0

scaled_lengths = {
    line: (raw_lengths_km[line] * km_to_units)
    for line in line_coords.keys()
}

def add_line(G, name, stations, angles_deg, lengths_units, color, km_values, anchor=None):
    n = len(stations)
    assert len(angles_deg) == n-1 and len(lengths_units) == n-1 and len(km_values) == n-1
    pos = [None] * n

    def forward_from(i0):
        for i in range(i0, n - 1):
            a = np.radians(angles_deg[i]); L = float(lengths_units[i])
            x, y = pos[i]
            pos[i + 1] = (x + np.cos(a) * L, y + np.sin(a) * L)

    def backward_from(i0):
        for i in range(i0 - 1, -1, -1):
            a = np.radians(angles_deg[i] + 180.0); L = float(lengths_units[i])
            x, y = pos[i + 1]
            pos[i] = (x + np.cos(a) * L, y + np.sin(a) * L)

    if anchor is None:
        pos[0] = (0.0, 0.0); forward_from(0)
    else:
        anch_name, anch_xy = anchor
        k = stations.index(anch_name)
        pos[k] = anch_xy; forward_from(k); backward_from(k)

    # add nodes & edges
    for s, xy in zip(stations, pos):
        if s not in G:
            G.add_node(s, pos=xy)
    for i in range(n - 1):
        u, v = stations[i], stations[i + 1]
        G.add_edge(u, v, line=name, color=color,
                   length_units=float(lengths_units[i]), km=float(km_values[i]))
    return {s: xy for s, xy in zip(stations, pos)}
G = nx.Graph()
pic_st = [s for (s, *_ ) in line_coords["Piccadilly"]]
pic_pos = add_line(
    G, "Piccadilly", pic_st, angles["Piccadilly"],
    scaled_lengths["Piccadilly"], colors["Piccadilly"],
    km_values=raw_lengths_km["Piccadilly"]
)
green_park_xy = pic_pos["Green Park"]
vic_st = [s for (s, *_ ) in line_coords["Victoria"]]
vic_pos = add_line(
    G, "Victoria", vic_st, angles["Victoria"],
    scaled_lengths["Victoria"], colors["Victoria"],
    km_values=raw_lengths_km["Victoria"],
    anchor=("Green Park", green_park_xy)
)
oxford_xy = vic_pos["Oxford Circus"]
cen_st = [s for (s, *_ ) in line_coords["Central"]]
cen_pos = add_line(
    G, "Central", cen_st, angles["Central"],
    scaled_lengths["Central"], colors["Central"],
    km_values=raw_lengths_km["Central"],
    anchor=("Oxford Circus", oxford_xy)
)
bak_st = [s for (s, *_ ) in line_coords["Bakerloo"]]
_ = add_line(
    G, "Bakerloo", bak_st, angles["Bakerloo"],
    scaled_lengths["Bakerloo"], colors["Bakerloo"],
    km_values=raw_lengths_km["Bakerloo"],
    anchor=("Oxford Circus", oxford_xy)
)
pos = nx.get_node_attributes(G, "pos")
edge_colors = [d["color"] for *_, d in G.edges(data=True)]

plt.figure(figsize=(18, 16))
nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=5.0)
nx.draw_networkx_nodes(G, pos, node_color="white", edgecolors="black", node_size=500)

for station, (x, y) in pos.items():
    plt.annotate(
        station, 
        xy=(x, y),
        xytext=(0, 20),
        textcoords='offset points',
        fontsize=11,
        ha='center',
        va='bottom',
        bbox=dict(
            facecolor='white',
            edgecolor='none',
            alpha=0.7,
            pad=0.8
        )
    )
for (u, v, d) in G.edges(data=True):
    x1, y1 = pos[u]
    x2, y2 = pos[v]
    mid_x = (x1 + x2) / 2
    mid_y = (y1 + y2) / 2
    dx = x2 - x1
    dy = y2 - y1
    angle = np.degrees(np.arctan2(dy, dx))
    rotation = angle if -90 <= angle <= 90 else angle + 180
    plt.text(
        mid_x, 
        mid_y,
        f"{d['km']:.2f}km",
        rotation=rotation,
        fontsize=10,
        ha='center',
        va='center',
        bbox=dict(
            facecolor='white',
            edgecolor='none',
            alpha=0.9,
            pad=0.8
        )
    )
plt.gca().set_aspect("equal", adjustable="box")
plt.axis("off")
plt.tight_layout()
from matplotlib.lines import Line2D
order = ["Piccadilly", "Central", "Victoria", "Bakerloo"]
handles = [Line2D([0], [0], lw=4, color=colors[name]) for name in order]
leg = plt.legend(
    handles, order,
    title="Key",
    loc="lower right",
    bbox_to_anchor=(0.98, 0.02),
    frameon=True, fancybox=False, edgecolor="black"
)
leg.get_frame().set_alpha(1.0)
plt.show()

edges_km = np.array([d["km"] for *_, d in G.edges(data=True)], dtype=float)

total_length_km = float(edges_km.sum())
average_distance_km = float(edges_km.mean())
std_distance_km = float(edges_km.std(ddof=0))

print(f"Total network length: {total_length_km:.2f} km")
print(f"Average inter-station distance: {average_distance_km:.2f} km")
print(f"Standard deviation: {std_distance_km:.2f} km")