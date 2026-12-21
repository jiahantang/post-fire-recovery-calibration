from common import *
import geopandas as gpd
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.cm import ScalarMappable

b = gpd.read_file("paper/context.geojson")
fig, axes = canvas(w=10, h=4.9, m=2)
bounds = np.arange(2003.5, 2022.5)
cmap = ListedColormap(plt.cm.viridis(np.linspace(0.07, 0.92, 18)))
norm = BoundaryNorm(bounds, 18)
for i, (z, name) in enumerate(regions.items()):
    a = axes[i]
    d = pd.read_parquet(
        base / ("cohort_sw_L6_theta0.90.parquet" if i == 0 else "cohort_R4_cap.parquet")
    )
    q = b[b.iso_3166_2.str.startswith(["CN", "AU"][i])]
    q.plot(ax=a, color="#f1f4f4", edgecolor="#516370", linewidth=0.75)
    d = d.sample(frac=1, random_state=42)
    a.scatter(
        d.longitude,
        d.latitude,
        c=d.t0 // 100,
        cmap=cmap,
        norm=norm,
        s=3.7 if not i else 1.9,
        alpha=0.63,
        linewidths=0,
    )
    q.boundary.plot(ax=a, color="#50646e", lw=0.45)
    title(a, i, name + f"  ·  {len(d):,} pixels")
    a.set_xlabel("Longitude (°E)")
    a.set_ylabel("Latitude (°N)" if i == 0 else "Latitude (°S)")
    a.yaxis.set_major_formatter(lambda x, pos: f"{abs(x):g}")
    a.set_aspect(1 / np.cos(np.radians(q.total_bounds[[1, 3]].mean())))
    a.xaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
    a.yaxis.set_major_locator(plt.MaxNLocator(5, integer=True))
    for row in q.itertuples():
        x, y = {
            "Sichuan": (102.7, 32.1),
            "Yunnan": (101, 24.7),
            "New South Wales": (144.2, -31.4),
            "Victoria": (143, -36.8),
        }[row.name]
        a.text(
            x,
            y,
            row.name,
            ha="center",
            fontsize=8.5,
            bbox=dict(fc="white", alpha=0.82, ec="none", pad=1.4),
        )
bar = fig.colorbar(
    ScalarMappable(norm=norm, cmap=cmap),
    ax=axes,
    orientation="horizontal",
    shrink=0.75,
    aspect=46,
    pad=0.05,
    ticks=[2004, 2007, 2010, 2013, 2016, 2019, 2021],
)

bar.set_label("Fire year  ·  overlapping points show sampling density")
save(fig, 1)
